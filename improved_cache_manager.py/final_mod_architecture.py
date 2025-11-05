import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GemmaConfig
import numpy as np
from typing import Optional, Tuple, Callable, List, Dict, Any
import warnings
import json
from pathlib import Path

class IntegratedAccuracyAwareAttention(nn.Module):
    def __init__(
        self,
        original_attention,
        decay_type: str = "cosine",
        window_size: int = 2048,
        decay_factor: float = 0.95,
        importance_power: float = 0.3,
        min_decay: float = 0.6,
        compression_ratio: float = 0.4,
        accuracy_threshold: float = 0.95,
        enable_compression: bool = True
    ):
        super().__init__()
        
        # Store the original attention module directly
        self.original_attention = original_attention
        
        # Manually copy all necessary attributes and methods
        self._copy_attributes(original_attention)
        
        # KV Cache Management parameters
        self.window_size = window_size
        self.original_window_size = window_size
        self.decay_factor = decay_factor
        self.importance_power = importance_power
        self.min_decay = min_decay
        self.compression_ratio = compression_ratio
        self.accuracy_threshold = accuracy_threshold
        self.enable_compression = enable_compression
        
        # State management
        self.prev_attention = None
        self.smoothed_attention = None
        self.current_step = 0
        self.accuracy_history = []
        self.previous_accuracy = 1.0
        
        # Get decay function
        self.decay_fn = self._get_decay_fn(decay_type)
        
        # Statistics tracking
        self.stats = {
            'compression_ratios': [],
            'window_sizes': [],
            'accuracy_values': [],
            'memory_savings': []
        }
    
    def _copy_attributes(self, original_attention):
        """Copy all necessary attributes from the original attention module"""
        # Copy tensor attributes (weights, biases)
        for name, param in original_attention.named_parameters():
            if hasattr(self, name):
                continue
            self.register_parameter(name, nn.Parameter(param.data.clone()))
        
        # Copy buffer attributes
        for name, buf in original_attention.named_buffers():
            if hasattr(self, name):
                continue
            self.register_buffer(name, buf.clone())
        
        # Copy other attributes that might be needed
        for name in dir(original_attention):
            if not name.startswith('_') and name not in ['forward', 'training']:
                attr = getattr(original_attention, name)
                if not callable(attr) and not hasattr(self, name):
                    setattr(self, name, attr)
    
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
        
        temperature = 0.4
        importance = torch.softmax(self.smoothed_attention / temperature, dim=-1)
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
        
        preserve_ratio = 0.25
        if len(self.accuracy_history) > 10 and np.mean(self.accuracy_history[-10:]) < self.accuracy_threshold:
            preserve_ratio = 0.3
        
        top_k = max(1, int(seq_len * preserve_ratio))
        important_indices = importance.topk(top_k, dim=-1).indices
        
        important_mask = torch.zeros_like(importance, dtype=torch.bool)
        important_mask.scatter_(-1, important_indices, True)
        
        preserved_keys = torch.zeros(batch_size, num_heads, top_k, head_dim, device=keys.device)
        preserved_values = torch.zeros_like(preserved_keys)
        
        for b in range(batch_size):
            for h in range(num_heads):
                preserved_keys[b, h] = keys[b, h, important_indices[b, h]]
                preserved_values[b, h] = values[b, h, important_indices[b, h]]
        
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
        
        final_keys = torch.cat([preserved_keys, compressible_keys], dim=2)
        final_values = torch.cat([preserved_values, compressible_values], dim=2)
        
        compression_ratio = seq_len / final_keys.shape[2] if final_keys.shape[2] > 0 else 1.0
        self.stats['compression_ratios'].append(compression_ratio)
        self.stats['memory_savings'].append(1.0 - (final_keys.numel() + final_values.numel()) / 
                                          (keys.numel() + values.numel()))
        
        return final_keys, final_values
    
    def manage_kv_cache(self, keys: torch.Tensor, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Main KV cache management method"""
        if self.enable_compression and keys.shape[2] > self.window_size:
            importance = self.enhanced_attention_importance(keys, values)
            keys, values = self.accuracy_preserving_compress(keys, values, importance)
        
        batch_size, num_heads, seq_len, head_dim = keys.shape
        positions = torch.arange(seq_len, device=keys.device).expand(batch_size, num_heads, seq_len)
        
        importance = self.enhanced_attention_importance(keys, values)
        decay_factors = self.accuracy_aware_decay(positions, self.current_step, importance)
        
        decayed_keys = keys * decay_factors.unsqueeze(-1)
        decayed_values = values * decay_factors.unsqueeze(-1)
        
        return decayed_keys, decayed_values
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None, past_key_value: Optional[Tuple[torch.Tensor]] = None,
                output_attentions: bool = False, use_cache: bool = False, **kwargs):
        """Modified forward pass with integrated KV cache management"""
        
        # Call the original forward method using the stored original_attention
        result = self.original_attention.forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs
        )
        
        if len(result) == 3:  # (attn_output, attn_weights, past_key_value)
            attn_output, attn_weights, past_key_value = result
            self.prev_attention = attn_weights.detach() if attn_weights is not None else None
            
            if past_key_value is not None and use_cache:
                self.current_step = past_key_value[0].shape[2] if past_key_value[0] is not None else 0
                managed_k, managed_v = self.manage_kv_cache(past_key_value[0], past_key_value[1])
                past_key_value = (managed_k, managed_v)
            
            return attn_output, attn_weights, past_key_value
        else:
            return result
    
    def update_based_on_accuracy(self, current_accuracy: float):
        """Update strategy based on accuracy feedback"""
        self.accuracy_history.append(current_accuracy)
        self.stats['accuracy_values'].append(current_accuracy)
        self.stats['window_sizes'].append(self.window_size)
        
        if len(self.accuracy_history) >= 5:
            recent_trend = np.mean(self.accuracy_history[-5:])
            previous_trend = np.mean(self.accuracy_history[-10:-5]) if len(self.accuracy_history) >= 10 else recent_trend
            
            if recent_trend < self.accuracy_threshold - 0.03:
                self.min_decay = max(0.4, self.min_decay * 1.15)
                self.window_size = min(int(self.window_size * 1.2), 4096)
            elif recent_trend < self.accuracy_threshold:
                self.min_decay = max(0.5, self.min_decay * 1.08)
                self.window_size = min(int(self.window_size * 1.1), 4096)
            elif recent_trend > self.accuracy_threshold + 0.02 and previous_trend > self.accuracy_threshold:
                self.min_decay = min(0.8, self.min_decay * 0.95)
                self.window_size = max(512, int(self.window_size * 0.95))
        
        self.previous_accuracy = current_accuracy
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics"""
        return {
            'current_window_size': self.window_size,
            'current_min_decay': self.min_decay,
            'avg_compression_ratio': np.mean(self.stats['compression_ratios']) if self.stats['compression_ratios'] else 1.0,
            'avg_memory_saving': np.mean(self.stats['memory_savings']) if self.stats['memory_savings'] else 0.0,
            'recent_accuracy': np.mean(self.accuracy_history[-5:]) if len(self.accuracy_history) >= 5 else 1.0,
        }


class IntegratedGemmaModel:
    def __init__(self, model_name: str, **kv_manager_kwargs):
        self.model_name = model_name
        self.kv_manager_kwargs = kv_manager_kwargs
        self.model = None
        self.tokenizer = None
        self.attention_layers = []
    
    def load_model(self):
        """Load the model and apply modifications"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Replace attention layers
        for layer in self.model.model.layers:
            if hasattr(layer, 'self_attn'):
                original_attention = layer.self_attn
                integrated_attention = IntegratedAccuracyAwareAttention(
                    original_attention,
                    **self.kv_manager_kwargs
                )
                layer.self_attn = integrated_attention
                self.attention_layers.append(integrated_attention)
    
    def save_model(self, save_path: str):
        """Save the integrated model"""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        torch.save(self.model.state_dict(), save_path / "pytorch_model.bin")
        
        # Save configuration
        config = {
            'model_name': self.model_name,
            'kv_manager_kwargs': self.kv_manager_kwargs,
        }
        
        with open(save_path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        
        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)
        
        print(f"Model saved to {save_path}")
    
    @classmethod
    def from_pretrained(cls, model_path: str):
        """Load a saved integrated model"""
        model_path = Path(model_path)
        
        # Load configuration
        with open(model_path / "config.json", "r") as f:
            config = json.load(f)
        
        # Create model instance
        instance = cls(config['model_name'], **config['kv_manager_kwargs'])
        instance.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load base model
        instance.model = AutoModelForCausalLM.from_pretrained(
            config['model_name'],
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Apply modifications
        for layer in instance.model.model.layers:
            if hasattr(layer, 'self_attn'):
                original_attention = layer.self_attn
                integrated_attention = IntegratedAccuracyAwareAttention(
                    original_attention,
                    **config['kv_manager_kwargs']
                )
                layer.self_attn = integrated_attention
                instance.attention_layers.append(integrated_attention)
        
        # Load weights
        state_dict = torch.load(model_path / "pytorch_model.bin")
        instance.model.load_state_dict(state_dict)
        
        return instance
    
    def generate(self, prompt: str, max_length: int = 100, temperature: float = 0.7,
                top_p: float = 0.9, accuracy_callback: Optional[Callable] = None,
                update_interval: int = 5) -> str:
        """Generate text with automatic KV cache management"""
        if self.model is None:
            self.load_model()
        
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
            
            # Update inputs
            inputs = {
                'input_ids': next_token, 
                'attention_mask': torch.cat([
                    inputs['attention_mask'], 
                    torch.ones(1, 1, device=self.model.device, dtype=torch.long)
                ], dim=1)
            }
            
            if hasattr(outputs, 'past_key_values') and outputs.past_key_values is not None:
                inputs['past_key_values'] = outputs.past_key_values
            
            # Update KV managers
            if accuracy_callback and i % update_interval == 0:
                current_text = self.tokenizer.decode(generated_tokens)
                accuracy = accuracy_callback(prompt, current_text)
                for attention_layer in self.attention_layers:
                    attention_layer.update_based_on_accuracy(accuracy)
            
            # Print progress
            if i % 20 == 0 and self.attention_layers:
                stats = self.attention_layers[0].get_stats()
                print(f"Step {i}: Window={stats['current_window_size']}, "
                      f"MemorySave={stats['avg_memory_saving']:.3f}")
        
        return self.tokenizer.decode(generated_tokens)
    
    def get_memory_stats(self) -> List[Dict[str, float]]:
        """Get memory statistics from all layers"""
        return [layer.get_stats() for layer in self.attention_layers]


# Example usage
def main():
    # Initialize the integrated model
    model = IntegratedGemmaModel(
        model_name="google/gemma-3-1B-it",
        decay_type="cosine",
        window_size=2048,
        min_decay=0.6,
        compression_ratio=0.4,
        accuracy_threshold=0.95
    )
    
    # Load the model
    model.load_model()
    
    # Test generation
    def accuracy_callback(prompt: str, generated_text: str) -> float:
        return 0.96 * min(0.95, 1.0 - (len(generated_text) * 0.001))
    
    result = model.generate(
        prompt="Explain quantum computing:",
        max_length=50,
        accuracy_callback=accuracy_callback
    )
    
    print("Generated text:")
    print(result)
    
    # Save the model
    model.save_model("gemma-3-1B-it-HyDe-iKV")


if __name__ == "__main__":
    main()