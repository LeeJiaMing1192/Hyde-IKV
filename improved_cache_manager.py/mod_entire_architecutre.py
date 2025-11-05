import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaAttention, GemmaDecoderLayer, GemmaModel, GemmaForCausalLM
import numpy as np
from typing import Optional, Tuple, Callable, List, Dict, Any
import warnings
import matplotlib.pyplot as plt

class IntegratedAccuracyAwareAttention(GemmaAttention):
    def __init__(
        self,
        config: GemmaConfig,
        layer_idx: int,
        decay_type: str = "cosine",
        window_size: int = 2048,
        decay_factor: float = 0.95,
        importance_power: float = 0.3,
        min_decay: float = 0.6,
        compression_ratio: float = 0.4,
        accuracy_threshold: float = 0.95,
        enable_compression: bool = True
    ):
        super().__init__(config, layer_idx)
        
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
        
        # Statistics tracking (optional)
        self.stats = {
            'compression_ratios': [],
            'window_sizes': [],
            'accuracy_values': [],
            'memory_savings': []
        }
    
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
        
        # Normalize with temperature to sharpen distribution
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
    
    def manage_kv_cache(self, keys: torch.Tensor, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Main KV cache management method"""
        # First, compress with accuracy protection
        if self.enable_compression and keys.shape[2] > self.window_size:
            importance = self.enhanced_attention_importance(keys, values)
            keys, values = self.accuracy_preserving_compress(keys, values, importance)
        
        # Apply accuracy-aware decay
        batch_size, num_heads, seq_len, head_dim = keys.shape
        positions = torch.arange(seq_len, device=keys.device).expand(batch_size, num_heads, seq_len)
        
        importance = self.enhanced_attention_importance(keys, values)
        decay_factors = self.accuracy_aware_decay(positions, self.current_step, importance)
        
        decayed_keys = keys * decay_factors.unsqueeze(-1)
        decayed_values = values * decay_factors.unsqueeze(-1)
        
        return decayed_keys, decayed_values
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """Modified forward pass with integrated KV cache management"""
        
        # Call the original forward method
        attn_output, attn_weights, past_key_value = super().forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs
        )
        
        # Store attention weights for next step
        self.prev_attention = attn_weights.detach() if attn_weights is not None else None
        
        # Manage KV cache if we have past key values
        if past_key_value is not None and use_cache:
            self.current_step = past_key_value[0].shape[2] if past_key_value[0] is not None else 0
            
            # Apply KV cache management
            managed_k, managed_v = self.manage_kv_cache(past_key_value[0], past_key_value[1])
            past_key_value = (managed_k, managed_v)
        
        return attn_output, attn_weights, past_key_value
    
    def update_based_on_accuracy(self, current_accuracy: float):
        """Update strategy based on accuracy feedback"""
        self.accuracy_history.append(current_accuracy)
        self.stats['accuracy_values'].append(current_accuracy)
        self.stats['window_sizes'].append(self.window_size)
        
        if len(self.accuracy_history) >= 5:
            recent_trend = np.mean(self.accuracy_history[-5:])
            previous_trend = np.mean(self.accuracy_history[-10:-5]) if len(self.accuracy_history) >= 10 else recent_trend
            
            if recent_trend < self.accuracy_threshold - 0.03:
                # Significant accuracy drop - be much more conservative
                self.min_decay = max(0.4, self.min_decay * 1.15)
                self.window_size = min(int(self.window_size * 1.2), 4096)
                
            elif recent_trend < self.accuracy_threshold:
                # Mild accuracy drop - be slightly more conservative
                self.min_decay = max(0.5, self.min_decay * 1.08)
                self.window_size = min(int(self.window_size * 1.1), 4096)
                
            elif recent_trend > self.accuracy_threshold + 0.02 and previous_trend > self.accuracy_threshold:
                # Good accuracy - can optimize more aggressively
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


# Alternative approach: Use a simpler monkey patching that preserves all original attributes
def create_integrated_gemma_model(model_name: str, **kv_manager_kwargs):
    """
    Create an integrated Gemma model by monkey patching the attention layers.
    """
    # Load the original model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Store original attention classes for reference
    original_attention_class = type(model.model.layers[0].self_attn)
    
    # Replace attention layers in all decoder layers
    for layer_idx, layer in enumerate(model.model.layers):
        original_attention = layer.self_attn
        
        # Create a dynamic class that inherits from the original attention class
        # and adds our custom methods
        class DynamicIntegratedAttention(original_attention_class):
            def __init__(self, original_attention, **kwargs):
                # Copy all attributes from original attention
                self.__dict__.update(original_attention.__dict__)
                
                # Add our custom attributes
                self.window_size = kwargs.get('window_size', 2048)
                self.original_window_size = self.window_size
                self.decay_factor = kwargs.get('decay_factor', 0.95)
                self.importance_power = kwargs.get('importance_power', 0.3)
                self.min_decay = kwargs.get('min_decay', 0.6)
                self.compression_ratio = kwargs.get('compression_ratio', 0.4)
                self.accuracy_threshold = kwargs.get('accuracy_threshold', 0.95)
                self.enable_compression = kwargs.get('enable_compression', True)
                
                self.prev_attention = None
                self.smoothed_attention = None
                self.current_step = 0
                self.accuracy_history = []
                self.previous_accuracy = 1.0
                
                self.decay_fn = self._get_decay_fn(kwargs.get('decay_type', 'cosine'))
                self.stats = {
                    'compression_ratios': [],
                    'window_sizes': [],
                    'accuracy_values': [],
                    'memory_savings': []
                }
            
            def _get_decay_fn(self, decay_type: str) -> Callable:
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
                decay_start = max(0, current_step - self.window_size)
                relative_positions = positions - decay_start
                decay_factors = torch.clamp(1.0 - relative_positions / (self.window_size * 1.5), 
                                          self.min_decay, 1.0)
                return decay_factors
            
            def exponential_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
                decay_start = max(0, current_step - self.window_size)
                relative_positions = positions - decay_start
                decay_factors = self.decay_factor ** (relative_positions / 10.0)
                decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
                return decay_factors
            
            def cosine_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
                decay_start = max(0, current_step - self.window_size)
                relative_positions = positions - decay_start
                decay_factors = 0.6 + 0.4 * torch.cos(np.pi * relative_positions / (self.window_size * 2.0))
                decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
                return decay_factors
            
            def enhanced_attention_importance(self, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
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
                base_decay = self.decay_fn(positions, current_step)
                importance_modulator = importance ** self.importance_power
                final_decay = base_decay + (1 - base_decay) * importance_modulator
                return torch.clamp(final_decay, self.min_decay, 1.0)
            
            def accuracy_preserving_compress(self, keys: torch.Tensor, values: torch.Tensor,
                                           importance: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
            
            def forward(self, *args, **kwargs):
                # Call the original forward method
                result = super().forward(*args, **kwargs)
                
                # Extract attention weights and past key values
                if len(result) == 3:  # (attn_output, attn_weights, past_key_value)
                    attn_output, attn_weights, past_key_value = result
                    self.prev_attention = attn_weights.detach() if attn_weights is not None else None
                    
                    # Manage KV cache if we have past key values
                    if past_key_value is not None and kwargs.get('use_cache', False):
                        self.current_step = past_key_value[0].shape[2] if past_key_value[0] is not None else 0
                        managed_k, managed_v = self.manage_kv_cache(past_key_value[0], past_key_value[1])
                        past_key_value = (managed_k, managed_v)
                    
                    return attn_output, attn_weights, past_key_value
                else:
                    return result
            
            def update_based_on_accuracy(self, current_accuracy: float):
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
                return {
                    'current_window_size': self.window_size,
                    'current_min_decay': self.min_decay,
                    'avg_compression_ratio': np.mean(self.stats['compression_ratios']) if self.stats['compression_ratios'] else 1.0,
                    'avg_memory_saving': np.mean(self.stats['memory_savings']) if self.stats['memory_savings'] else 0.0,
                    'recent_accuracy': np.mean(self.accuracy_history[-5:]) if len(self.accuracy_history) >= 5 else 1.0,
                }
        
        # Replace the attention layer
        layer.self_attn = DynamicIntegratedAttention(original_attention, **kv_manager_kwargs)
    
    return model


# Simplified wrapper for easy usage
class IntegratedGemmaWrapper:
    def __init__(self, model_name: str, **kv_manager_kwargs):
        """
        Easy-to-use wrapper for integrated Gemma with KV cache management.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Use monkey patching approach
        self.model = create_integrated_gemma_model(model_name, **kv_manager_kwargs)
        
        # Store reference to all attention layers for easy access
        self.attention_layers = []
        for layer in self.model.model.layers:
            if hasattr(layer, 'self_attn'):
                self.attention_layers.append(layer.self_attn)
    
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
            inputs = {
                'input_ids': next_token, 
                'attention_mask': torch.cat([
                    inputs['attention_mask'], 
                    torch.ones(1, 1, device=self.model.device, dtype=torch.long)
                ], dim=1)
            }
            
            # Update past key values if they exist
            if hasattr(outputs, 'past_key_values') and outputs.past_key_values is not None:
                inputs['past_key_values'] = outputs.past_key_values
            
            # Update KV managers based on accuracy
            if accuracy_callback and i % update_interval == 0 and self.attention_layers:
                current_text = self.tokenizer.decode(generated_tokens)
                accuracy = accuracy_callback(prompt, current_text)
                for attention_layer in self.attention_layers:
                    if hasattr(attention_layer, 'update_based_on_accuracy'):
                        attention_layer.update_based_on_accuracy(accuracy)
            
            # Print progress
            if i % 20 == 0 and self.attention_layers:
                if hasattr(self.attention_layers[0], 'get_stats'):
                    stats = self.attention_layers[0].get_stats()
                    print(f"Step {i}: Window={stats['current_window_size']}, "
                          f"MemorySave={stats['avg_memory_saving']:.3f}")
        
        return self.tokenizer.decode(generated_tokens)
    
    def get_memory_stats(self) -> List[Dict[str, float]]:
        """Get memory statistics from all layers"""
        stats = []
        for layer in self.attention_layers:
            if hasattr(layer, 'get_stats'):
                stats.append(layer.get_stats())
        return stats


# Example usage
def main():
    # Initialize the integrated model
    model = IntegratedGemmaWrapper(
        model_name="google/gemma-3-1B-it",  # Using a more accessible model
        decay_type="cosine",
        window_size=2048,
        min_decay=0.6,
        compression_ratio=0.4,
        accuracy_threshold=0.95
    )
    
    # Define a simple accuracy callback
    def accuracy_callback(prompt: str, generated_text: str) -> float:
        """Example accuracy metric - replace with your actual evaluation"""
        # Simple heuristic: accuracy decreases slightly over time
        length_penalty = min(0.95, 1.0 - (len(generated_text) * 0.001))
        return 0.96 * length_penalty
    
    # Generate text
    prompt = "Explain the concept of quantum computing in simple terms:"
    result = model.generate(
        prompt=prompt,
        max_length=100,
        temperature=0.7,
        top_p=0.9,
        accuracy_callback=accuracy_callback,
        update_interval=5
    )
    
    print("\nGenerated text:")
    print(result)
    
    print("\nMemory statistics (first layer):")
    if model.attention_layers and hasattr(model.attention_layers[0], 'get_stats'):
        stats = model.attention_layers[0].get_stats()
        for k, v in stats.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()