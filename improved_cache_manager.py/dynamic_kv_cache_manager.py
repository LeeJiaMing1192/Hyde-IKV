import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from typing import Optional, Tuple, Callable, List, Dict, Any, Union
import warnings
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt

class AccuracyAwareKVCacheManager:
    def __init__(
        self,
        model: nn.Module,
        decay_type: str = "cosine",
        window_size: int = 2048,
        decay_factor: float = 0.95,
        importance_power: float = 0.3,
        min_decay: float = 0.6,
        compression_ratio: float = 0.4,
        accuracy_threshold: float = 0.95,
        enable_compression: bool = True,
        head_importance_learning: bool = True
    ):
        """
        Accuracy-Preserving KV Cache Manager for Transformer models (7B-70B parameters).
        Optimized for easy integration with LLM inference pipelines.
        """
        self.model = model
        self.window_size = window_size
        self.original_window_size = window_size
        self.decay_factor = decay_factor
        self.importance_power = importance_power
        self.min_decay = min_decay
        self.compression_ratio = compression_ratio
        self.accuracy_threshold = accuracy_threshold
        self.enable_compression = enable_compression
        self.head_importance_learning = head_importance_learning
        
        # State management
        self.prev_attention = None
        self.smoothed_attention = None
        self.all_attention_weights = []
        self.current_step = 0
        self.accuracy_history = []
        self.previous_accuracy = 1.0
        self.head_importance_weights = None
        self.adaptation_history = []
        
        # Statistics tracking
        self.stats = {
            'compression_ratios': [],
            'window_sizes': [],
            'accuracy_values': [],
            'memory_savings': []
        }
        
        # Get functions
        self.decay_fn = self._get_decay_fn(decay_type)
        
        # Install hooks
        self.hooks = []
        self.install_hooks()
        
        print(f"Initialized AccuracyAwareKVCacheManager for ~{self._estimate_model_size()} parameter model")
    
    def _estimate_model_size(self) -> str:
        """Estimate model size for optimization tuning"""
        param_count = sum(p.numel() for p in self.model.parameters())
        if param_count > 60e9:
            return "70B+"
        elif param_count > 25e9:
            return "30B-70B"
        elif param_count > 10e9:
            return "13B-30B"
        elif param_count > 5e9:
            return "7B-13B"
        else:
            return "1B-7B"
    
    def _get_decay_fn(self, decay_type: str) -> Callable:
        """Get the decay function based on type"""
        if decay_type == "linear":
            return self.linear_decay
        elif decay_type == "exponential":
            return self.exponential_decay
        elif decay_type == "cosine":
            return self.cosine_decay
        else:
            warnings.warn(f"Unknown decay type {decay_type}, using cosine")
            return self.cosine_decay
    
    def linear_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        """Linear decay based on position"""
        decay_start = max(0, current_step - self.window_size)
        relative_positions = positions - decay_start
        decay_factors = torch.clamp(1.0 - relative_positions / (self.window_size * 1.5), 
                                  self.min_decay, 1.0)
        return decay_factors
    
    def exponential_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        """Exponential decay based on position"""
        decay_start = max(0, current_step - self.window_size)
        relative_positions = positions - decay_start
        decay_factors = self.decay_factor ** (relative_positions / 10.0)
        decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
        return decay_factors
    
    def cosine_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        """Cosine decay based on position"""
        decay_start = max(0, current_step - self.window_size)
        relative_positions = positions - decay_start
        decay_factors = 0.6 + 0.4 * torch.cos(np.pi * relative_positions / (self.window_size * 2.0))
        decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
        return decay_factors
    
    def enhanced_attention_importance(self, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Enhanced attention importance with temporal smoothing"""
        if self.prev_attention is None:
            batch_size, num_heads, seq_len = keys.shape[0], keys.shape[1], keys.shape[2]
            return torch.ones(batch_size, num_heads, seq_len, device=keys.device)
        
        if self.smoothed_attention is None:
            self.smoothed_attention = self.prev_attention.detach().clone()
        else:
            alpha = 0.7
            self.smoothed_attention = alpha * self.smoothed_attention + (1 - alpha) * self.prev_attention
        
        if self.head_importance_weights is None:
            num_heads = keys.shape[1]
            self.head_importance_weights = torch.ones(num_heads, device=keys.device) / num_heads
        
        importance = self.smoothed_attention * self.head_importance_weights.view(1, -1, 1)
        temperature = 0.4
        importance = torch.softmax(importance / temperature, dim=-1)
        
        return importance
    
    def accuracy_aware_decay(self, positions: torch.Tensor, current_step: int, 
                           importance: torch.Tensor) -> torch.Tensor:
        """Decay function that prioritizes accuracy preservation"""
        base_decay = self.decay_fn(positions, current_step)
        importance_modulator = importance ** self.importance_power
        final_decay = base_decay + (1 - base_decay) * importance_modulator
        return torch.clamp(final_decay, self.min_decay, 1.0)
    
    def accuracy_preserving_compress(self, keys: torch.Tensor, values: torch.Tensor,
                                   importance: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compression that never compromises high-importance tokens"""
        batch_size, num_heads, seq_len, head_dim = keys.shape
        
        if seq_len <= self.window_size:
            return keys, values
        
        # Adaptive preservation ratio
        preserve_ratio = 0.25
        if len(self.accuracy_history) > 10 and np.mean(self.accuracy_history[-10:]) < self.accuracy_threshold:
            preserve_ratio = 0.3
        
        top_k = max(1, int(seq_len * preserve_ratio))
        important_indices = importance.topk(top_k, dim=-1).indices
        
        # Preserve important tokens
        important_mask = torch.zeros_like(importance, dtype=torch.bool)
        important_mask.scatter_(-1, important_indices, True)
        
        preserved_keys = torch.zeros(batch_size, num_heads, top_k, head_dim, device=keys.device)
        preserved_values = torch.zeros_like(preserved_keys)
        
        for b in range(batch_size):
            for h in range(num_heads):
                preserved_keys[b, h] = keys[b, h, important_indices[b, h]]
                preserved_values[b, h] = values[b, h, important_indices[b, h]]
        
        # Compress remaining tokens
        compressible_mask = ~important_mask
        compressible_keys = keys[compressible_mask].reshape(batch_size, num_heads, -1, head_dim)
        compressible_values = values[compressible_mask].reshape(batch_size, num_heads, -1, head_dim)
        
        if compressible_keys.shape[2] > 1:
            current_compression_ratio = self.compression_ratio
            if len(self.accuracy_history) > 5:
                recent_acc = np.mean(self.accuracy_history[-5:])
                if recent_acc < self.accuracy_threshold:
                    current_compression_ratio *= 0.8
            
            compressed_size = max(1, int(compressible_keys.shape[2] * current_compression_ratio))
            
            # Efficient strided pooling
            compressible_keys = compressible_keys.reshape(batch_size * num_heads, -1, head_dim)
            compressible_values = compressible_values.reshape(batch_size * num_heads, -1, head_dim)
            
            compressed_keys = torch.zeros(batch_size * num_heads, compressed_size, head_dim, 
                                        device=keys.device)
            compressed_values = torch.zeros_like(compressed_keys)
            
            for i in range(batch_size * num_heads):
                if compressible_keys[i].shape[0] > 0:
                    stride = max(1, compressible_keys[i].shape[0] // compressed_size)
                    for j in range(compressed_size):
                        start = j * stride
                        end = min(start + stride, compressible_keys[i].shape[0])
                        if end > start:
                            compressed_keys[i, j] = compressible_keys[i, start:end].mean(dim=0)
                            compressed_values[i, j] = compressible_values[i, start:end].mean(dim=0)
            
            compressible_keys = compressed_keys.reshape(batch_size, num_heads, compressed_size, head_dim)
            compressible_values = compressed_values.reshape(batch_size, num_heads, compressed_size, head_dim)
        
        # Recombine
        final_keys = torch.cat([preserved_keys, compressible_keys], dim=2)
        final_values = torch.cat([preserved_values, compressible_values], dim=2)
        
        # Track statistics
        compression_ratio = seq_len / final_keys.shape[2] if final_keys.shape[2] > 0 else 1.0
        self.stats['compression_ratios'].append(compression_ratio)
        self.stats['memory_savings'].append(1.0 - (final_keys.numel() + final_values.numel()) / 
                                          (keys.numel() + values.numel()))
        
        return final_keys, final_values
    
    def store_attention(self, module, input, output):
        """Hook function to store attention weights"""
        if isinstance(output, tuple) and len(output) == 2:
            self.prev_attention = output[1].detach()
            self.all_attention_weights.append(output[1].detach())
    
    def apply_kv_decay(self, module, input, output):
        """Hook function to apply decay to KV cache"""
        if not hasattr(module, 'past_key_value') or module.past_key_value is None:
            return output
        
        current_step = module.past_key_value[0].shape[2] if module.past_key_value[0] is not None else 0
        self.current_step = current_step
        
        decayed_kv = []
        for i, (k, v) in enumerate(module.past_key_value):
            if k is not None and v is not None:
                decayed_k, decayed_v = self.decay_kv_cache(k, v, current_step)
                decayed_kv.append((decayed_k, decayed_v))
            else:
                decayed_kv.append((k, v))
        
        module.past_key_value = tuple(decayed_kv)
        return output
    
    def decay_kv_cache(self, keys: torch.Tensor, values: torch.Tensor, 
                      current_step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Main KV cache decay and compression method"""
        if self.enable_compression and keys.shape[2] > self.window_size:
            importance = self.enhanced_attention_importance(keys, values)
            keys, values = self.accuracy_preserving_compress(keys, values, importance)
        
        batch_size, num_heads, seq_len, head_dim = keys.shape
        positions = torch.arange(seq_len, device=keys.device).expand(batch_size, num_heads, seq_len)
        
        importance = self.enhanced_attention_importance(keys, values)
        decay_factors = self.accuracy_aware_decay(positions, current_step, importance)
        
        decayed_keys = keys * decay_factors.unsqueeze(-1)
        decayed_values = values * decay_factors.unsqueeze(-1)
        
        return decayed_keys, decayed_values
    
    def update_based_on_accuracy(self, current_accuracy: float):
        """Update strategy based on accuracy feedback"""
        self.accuracy_history.append(current_accuracy)
        self.stats['accuracy_values'].append(current_accuracy)
        self.stats['window_sizes'].append(self.window_size)
        
        if len(self.accuracy_history) >= 5:
            recent_trend = np.mean(self.accuracy_history[-5:])
            previous_trend = np.mean(self.accuracy_history[-10:-5]) if len(self.accuracy_history) >= 10 else recent_trend
            
            adaptation = {
                'step': len(self.accuracy_history),
                'accuracy': current_accuracy,
                'recent_trend': recent_trend,
                'previous_window': self.window_size,
                'previous_min_decay': self.min_decay,
                'action': 'maintain'
            }
            
            if recent_trend < self.accuracy_threshold - 0.03:
                self.min_decay = max(0.4, self.min_decay * 1.15)
                self.window_size = min(int(self.window_size * 1.2), 4096)
                adaptation['action'] = 'conservative'
                
            elif recent_trend < self.accuracy_threshold:
                self.min_decay = max(0.5, self.min_decay * 1.08)
                self.window_size = min(int(self.window_size * 1.1), 4096)
                adaptation['action'] = 'mild_conservative'
                
            elif recent_trend > self.accuracy_threshold + 0.02 and previous_trend > self.accuracy_threshold:
                self.min_decay = min(0.8, self.min_decay * 0.95)
                self.window_size = max(512, int(self.window_size * 0.95))
                adaptation['action'] = 'aggressive'
            
            self.adaptation_history.append(adaptation)
        
        self.previous_accuracy = current_accuracy
    
    def install_hooks(self):
        """Install hooks on all attention layers"""
        for name, module in self.model.named_modules():
            if hasattr(module, 'past_key_value'):
                hook = module.register_forward_pre_hook(self.apply_kv_decay)
                self.hooks.append(hook)
                attn_hook = module.register_forward_hook(self.store_attention)
                self.hooks.append(attn_hook)
    
    def remove_hooks(self):
        """Remove all installed hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics"""
        return {
            'current_window_size': self.window_size,
            'current_min_decay': self.min_decay,
            'avg_compression_ratio': np.mean(self.stats['compression_ratios']) if self.stats['compression_ratios'] else 1.0,
            'avg_memory_saving': np.mean(self.stats['memory_savings']) if self.stats['memory_savings'] else 0.0,
            'recent_accuracy': np.mean(self.accuracy_history[-5:]) if len(self.accuracy_history) >= 5 else 1.0,
            'adaptation_count': len(self.adaptation_history)
        }
    
    def plot_stats(self):
        """Plot statistics for analysis"""
        if len(self.accuracy_history) < 2:
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        
        ax1.plot(self.accuracy_history)
        ax1.axhline(y=self.accuracy_threshold, color='r', linestyle='--', alpha=0.7)
        ax1.set_title('Accuracy Over Time')
        
        ax2.plot(self.stats['window_sizes'])
        ax2.set_title('Window Size Adaptation')
        
        if self.stats['memory_savings']:
            ax3.plot(self.stats['memory_savings'])
            ax3.set_title('Memory Savings')
        
        if self.stats['compression_ratios']:
            ax4.plot(self.stats['compression_ratios'])
            ax4.set_title('Compression Ratios')
        
        plt.tight_layout()
        plt.show()
    
    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            'compression_ratios': [],
            'window_sizes': [],
            'accuracy_values': [],
            'memory_savings': []
        }
        self.accuracy_history = []
        self.adaptation_history = []
    
    def __del__(self):
        """Cleanup"""
        self.remove_hooks()


# Simplified LLM Inference Wrapper
class LLMInferenceWrapper:
    def __init__(self, model_name: str, **kv_manager_kwargs):
        """
        Easy-to-use wrapper for LLM inference with KV cache management.
        
        Args:
            model_name: HuggingFace model name
            **kv_manager_kwargs: Arguments for AccuracyAwareKVCacheManager
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Initialize KV cache manager
        self.kv_manager = AccuracyAwareKVCacheManager(self.model, **kv_manager_kwargs)
        
    def generate(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        accuracy_callback: Optional[Callable] = None,
        update_interval: int = 5
    ) -> str:
        """
        Generate text with automatic KV cache management.
        
        Args:
            prompt: Input text prompt
            max_length: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            accuracy_callback: Function to compute accuracy (returns float 0-1)
            update_interval: How often to update KV manager based on accuracy
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        generated_tokens = []
        
        for i in range(max_length):
            with torch.no_grad():
                outputs = self.model(**inputs, use_cache=True)
            
            # Sample next token
            logits = outputs.logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            
            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                probs[indices_to_remove] = 0
            
            next_token = torch.multinomial(probs, num_samples=1)
            generated_tokens.append(next_token.item())
            
            # Update inputs for next iteration
            inputs = {'input_ids': next_token}
            
            # Update KV manager based on accuracy
            if accuracy_callback and i % update_interval == 0:
                current_text = self.tokenizer.decode(generated_tokens)
                accuracy = accuracy_callback(prompt, current_text)
                self.kv_manager.update_based_on_accuracy(accuracy)
            
            # Print progress
            if i % 20 == 0:
                stats = self.kv_manager.get_stats()
                print(f"Step {i}: Window={stats['current_window_size']}, "
                      f"MemorySave={stats['avg_memory_saving']:.3f}")
        
        return self.tokenizer.decode(generated_tokens)
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get memory statistics"""
        return self.kv_manager.get_stats()
    
    def plot_statistics(self):
        """Plot inference statistics"""
        self.kv_manager.plot_stats()


# Example usage with simplified interface
def main():
    # Initialize the wrapper
    llm = LLMInferenceWrapper(
        model_name="google/gemma-3-1B-it",
        decay_type="cosine",
        window_size=2048,
        min_decay=0.6,
        compression_ratio=0.4,
        accuracy_threshold=0.95
    )
    
    # Define a simple accuracy callback (replace with your actual accuracy metric)
    def accuracy_callback(prompt: str, generated_text: str) -> float:
        """Example accuracy metric - replace with your actual evaluation"""
        # This is a placeholder - in practice, you might use:
        # - Perplexity-based metrics
        # - Semantic similarity
        # - Task-specific evaluation
        # - Human feedback scores
        
        # Simple heuristic: accuracy decreases slightly over time
        length_penalty = min(0.95, 1.0 - (len(generated_text) * 0.001))
        return 0.96 * length_penalty
    
    # Generate text
    prompt = "Explain the concept of quantum computing in simple terms:"
    result = llm.generate(
        prompt=prompt,
        max_length=100,
        temperature=0.7,
        top_p=0.9,
        accuracy_callback=accuracy_callback,
        update_interval=5
    )
    
    print("\nGenerated text:")
    print(result)
    
    print("\nMemory statistics:")
    stats = llm.get_memory_stats()
    for k, v in stats.items():
        print(f"{k}: {v}")
    
    # Plot statistics
    llm.plot_statistics()

# Even simpler usage for quick testing
def quick_example():
    """Minimal example for quick testing"""
    llm = LLMInferenceWrapper("google/gemma-3-1B-it")
    
    result = llm.generate(
        "The future of AI is",
        max_length=50,
        temperature=0.7
    )
    
    print(result)
    print(f"Memory savings: {llm.get_memory_stats()['avg_memory_saving']:.2%}")

if __name__ == "__main__":
    # Choose which example to run
    main()  # Full example with accuracy monitoring
    # quick_example()  # Minimal example