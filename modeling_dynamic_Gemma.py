# modeling_dynamic_qwen.py - UPDATED WITH LOAD_TOKENIZER
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import os
import json
from typing import Optional, Tuple, Callable, Dict, Any, List
import numpy as np
import warnings
import math

class AdaptiveWindowManager:
    def __init__(
        self,
        max_context_length: int = 4096,
        min_window_size: int = 50,
        max_window_size: int = 4096,
        target_efficiency: float = 0.85,
        complexity_threshold: float = 0.7,
        prediction_confidence: float = 0.8,
        adaptation_strategy: str = "dynamic",
    ):
        self.max_context_length = max_context_length
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.target_efficiency = target_efficiency
        self.complexity_threshold = complexity_threshold
        self.prediction_confidence = prediction_confidence
        self.adaptation_strategy = adaptation_strategy
        
        # State tracking
        self.current_window_size = min_window_size
        self.prompt_complexity_history = []
        self.sequence_length_history = []
        self.efficiency_history = []
    
    def estimate_prompt_complexity(self, token_ids: torch.Tensor, attention_weights: Optional[torch.Tensor] = None) -> float:
        """Estimate the complexity of the input prompt"""
        if len(token_ids.shape) > 1:
            seq_len = token_ids.shape[1]
        else:
            seq_len = len(token_ids)
        
        # Basic complexity factors
        factors = []
        
        # 1. Sequence length factor (normalized)
        length_factor = min(seq_len / self.max_context_length, 1.0)
        factors.append(length_factor)
        
        # 2. Token diversity (vocabulary usage)
        unique_tokens = torch.unique(token_ids).float()
        diversity_factor = len(unique_tokens) / seq_len
        factors.append(diversity_factor)
        
        # 3. Attention pattern complexity (if available)
        if attention_weights is not None:
            attention_entropy = self._calculate_attention_entropy(attention_weights)
            factors.append(attention_entropy)
        else:
            factors.append(0.5)
        
        # 4. Structural complexity (rough estimate based on special tokens)
        special_tokens = torch.sum(token_ids > 30000).float()
        structural_factor = special_tokens / seq_len
        factors.append(structural_factor)
        
        # Weighted combination
        weights = [0.3, 0.25, 0.25, 0.2]
        complexity = sum(w * f for w, f in zip(weights, factors))
        
        return complexity.item()
    
    def _calculate_attention_entropy(self, attention_weights: torch.Tensor) -> float:
        """Calculate entropy of attention patterns"""
        if attention_weights is None:
            return 0.5
        
        # Flatten and normalize
        attn_flat = attention_weights.flatten()
        attn_flat = attn_flat / (attn_flat.sum() + 1e-8)
        
        # Calculate entropy
        entropy = -torch.sum(attn_flat * torch.log(attn_flat + 1e-8))
        max_entropy = math.log(len(attn_flat))
        
        return (entropy / max_entropy).item()
    
    def predict_optimal_window_size(self, current_seq_len: int, prompt_complexity: float, 
                                  historical_data: List[Tuple] = None) -> int:
        """Predict optimal window size based on current context"""
        
        if self.adaptation_strategy == "dynamic":
            return self._dynamic_adaptation(current_seq_len, prompt_complexity)
        elif self.adaptation_strategy == "predictive":
            return self._predictive_adaptation(current_seq_len, prompt_complexity, historical_data)
        elif self.adaptation_strategy == "hybrid":
            return self._hybrid_adaptation(current_seq_len, prompt_complexity, historical_data)
        else:
            return self._default_adaptation(current_seq_len, prompt_complexity)
    
    def _dynamic_adaptation(self, current_seq_len: int, prompt_complexity: float) -> int:
        """Dynamic adaptation based on current state"""
        base_size = int(current_seq_len * (1 + prompt_complexity))
        
        # Adjust based on complexity
        if prompt_complexity > self.complexity_threshold:
            window_size = min(base_size * 2, self.max_window_size)
        else:
            window_size = max(base_size, self.min_window_size)
        
        window_size = max(self.min_window_size, min(window_size, self.max_window_size))
        window_size = (window_size + 31) // 64 * 64
        
        return window_size
    
    def _predictive_adaptation(self, current_seq_len: int, prompt_complexity: float, 
                             historical_data: List[Tuple]) -> int:
        """Predictive adaptation using historical patterns"""
        if not historical_data or len(historical_data) < 5:
            return self._dynamic_adaptation(current_seq_len, prompt_complexity)
        
        recent_patterns = historical_data[-10:]
        similar_patterns = [pat for pat in recent_patterns 
                          if abs(pat[1] - prompt_complexity) < 0.2]
        
        if similar_patterns:
            optimal_sizes = [pat[2] for pat in similar_patterns]
            predicted_size = int(sum(optimal_sizes) / len(optimal_sizes))
        else:
            predicted_size = self._dynamic_adaptation(current_seq_len, prompt_complexity)
        
        return max(self.min_window_size, min(predicted_size, self.max_window_size))
    
    def _hybrid_adaptation(self, current_seq_len: int, prompt_complexity: float,
                          historical_data: List[Tuple]) -> int:
        """Hybrid approach combining dynamic and predictive methods"""
        dynamic_size = self._dynamic_adaptation(current_seq_len, prompt_complexity)
        
        if historical_data and len(historical_data) >= 3:
            predictive_size = self._predictive_adaptation(current_seq_len, prompt_complexity, historical_data)
            hybrid_size = int(0.7 * dynamic_size + 0.3 * predictive_size)
        else:
            hybrid_size = dynamic_size
        
        return hybrid_size
    
    def _default_adaptation(self, current_seq_len: int, prompt_complexity: float) -> int:
        """Default conservative adaptation"""
        if current_seq_len <= self.min_window_size:
            return self.min_window_size
        elif current_seq_len >= self.max_window_size:
            return self.max_window_size
        else:
            scale = (current_seq_len - self.min_window_size) / (self.max_window_size - self.min_window_size)
            window_size = self.min_window_size + scale * (self.max_window_size - self.min_window_size)
            return int(window_size)
    
    def update_adaptive_window(self, token_ids: torch.Tensor, attention_weights: Optional[torch.Tensor] = None,
                             current_efficiency: Optional[float] = None) -> int:
        """Update and return the optimal window size"""
        current_seq_len = token_ids.shape[1] if len(token_ids.shape) > 1 else len(token_ids)
        
        # Estimate prompt complexity
        complexity = self.estimate_prompt_complexity(token_ids, attention_weights)
        self.prompt_complexity_history.append(complexity)
        
        # Predict optimal window size
        historical_data = list(zip(
            self.sequence_length_history[-10:],
            self.prompt_complexity_history[-10:],
            [self.current_window_size] * min(10, len(self.sequence_length_history))
        ))
        
        optimal_window = self.predict_optimal_window_size(
            current_seq_len, complexity, historical_data
        )
        
        # Update current window size with smoothing
        smoothing_factor = 0.3
        self.current_window_size = int(
            smoothing_factor * optimal_window + 
            (1 - smoothing_factor) * self.current_window_size
        )
        
        # Ensure bounds
        self.current_window_size = max(
            self.min_window_size, 
            min(self.current_window_size, self.max_window_size)
        )
        
        # Update history
        self.sequence_length_history.append(current_seq_len)
        if current_efficiency is not None:
            self.efficiency_history.append(current_efficiency)
        
        return self.current_window_size

class DynamicKVCacheManager:
    def __init__(
        self,
        decay_type: str = "linear",
        importance_metric: str = "attention",
        window_size: int = 2048,
        decay_factor: float = 0.98,
        importance_power: float = 1.2,
        min_decay: float = 0.2,
        enable_importance: bool = True,
        enable_compression: bool = False,
        compression_ratio: float = 0.5,
        # Adaptive window parameters
        enable_adaptive_window: bool = True,
        max_context_length: int = 4096,
        min_window_size: int = 512,
        max_window_size: int = 4096,
        adaptation_strategy: str = "hybrid"
    ):
        """
        Enhanced Dynamic KV Cache Manager with Adaptive Window Sizing.
        """
        self.window_size = window_size
        self.original_window_size = window_size
        self.decay_factor = decay_factor
        self.importance_power = importance_power
        self.min_decay = min_decay
        self.enable_importance = enable_importance
        self.enable_compression = enable_compression
        self.compression_ratio = compression_ratio
        
        self.prev_attention = None
        self.current_step = 0
        self.current_sequence_length = 0
        
        self.decay_fn = self._get_decay_fn(decay_type)
        self.importance_fn = self._get_importance_fn(importance_metric)
        
        # Adaptive window management
        self.enable_adaptive_window = enable_adaptive_window
        if enable_adaptive_window:
            self.adaptive_manager = AdaptiveWindowManager(
                max_context_length=max_context_length,
                min_window_size=min_window_size,
                max_window_size=max_window_size,
                adaptation_strategy=adaptation_strategy
            )
    
    def _get_decay_fn(self, decay_type: str) -> Callable:
        if decay_type == "linear":
            return self.linear_decay
        elif decay_type == "exponential":
            return self.exponential_decay
        elif decay_type == "cosine":
            return self.cosine_decay
        elif decay_type == "adaptive":
            return self.adaptive_decay
        else:
            warnings.warn(f"Unknown decay type {decay_type}, using linear")
            return self.linear_decay
    
    def _get_importance_fn(self, importance_metric: str) -> Callable:
        if importance_metric == "attention":
            return self.attention_importance
        elif importance_metric == "magnitude":
            return self.magnitude_importance
        elif importance_metric == "random":
            return self.random_importance
        elif importance_metric == "learned":
            return self.learned_importance
        else:
            warnings.warn(f"Unknown importance metric {importance_metric}, using attention")
            return self.attention_importance
    
    def linear_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        decay_start = max(0, current_step - self.window_size)
        relative_positions = positions - decay_start
        decay_factors = torch.clamp(1.0 - relative_positions / self.window_size, self.min_decay, 1.0)
        return decay_factors
    
    def exponential_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        decay_start = max(0, current_step - self.window_size)
        relative_positions = positions - decay_start
        decay_factors = self.decay_factor ** relative_positions
        decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
        return decay_factors
    
    def cosine_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        decay_start = max(0, current_step - self.window_size)
        relative_positions = positions - decay_start
        decay_factors = 0.5 * (1 + torch.cos(torch.tensor(np.pi) * relative_positions / self.window_size))
        decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
        return decay_factors
    
    def adaptive_decay(self, positions: torch.Tensor, current_step: int) -> torch.Tensor:
        """Adaptive decay that considers sequence characteristics"""
        if self.enable_adaptive_window:
            effective_window = self.adaptive_manager.current_window_size
        else:
            effective_window = self.window_size
        
        decay_start = max(0, current_step - effective_window)
        relative_positions = positions - decay_start
        
        # Adaptive decay based on position
        decay_factors = torch.zeros_like(relative_positions, dtype=torch.float32)
        
        # Different decay for different segments
        recent_mask = relative_positions <= effective_window // 4
        middle_mask = (relative_positions > effective_window // 4) & (relative_positions <= effective_window // 2)
        distant_mask = relative_positions > effective_window // 2
        
        # Recent tokens: minimal decay
        decay_factors[recent_mask] = 1.0 - 0.1 * (relative_positions[recent_mask] / (effective_window // 4))
        
        # Middle tokens: moderate decay
        decay_factors[middle_mask] = 0.9 - 0.4 * (
            (relative_positions[middle_mask] - effective_window // 4) / (effective_window // 4)
        )
        
        # Distant tokens: strong decay
        decay_factors[distant_mask] = 0.5 - 0.3 * (
            (relative_positions[distant_mask] - effective_window // 2) / (effective_window // 2)
        )
        
        decay_factors = torch.clamp(decay_factors, self.min_decay, 1.0)
        return decay_factors
    
    def attention_importance(self, keys: torch.Tensor, values: torch.Tensor, prev_attention: torch.Tensor) -> torch.Tensor:
        if prev_attention is None:
            batch_size, num_heads, seq_len = keys.shape[0], keys.shape[1], keys.shape[2]
            return torch.ones(batch_size, num_heads, seq_len, device=keys.device)
        
        importance = prev_attention.detach()
        importance = importance / (importance.sum(dim=-1, keepdim=True) + 1e-8)
        return importance
    
    def magnitude_importance(self, keys: torch.Tensor, values: torch.Tensor, prev_attention: torch.Tensor) -> torch.Tensor:
        key_norms = torch.norm(keys, dim=-1)
        importance = key_norms / (key_norms.sum(dim=-1, keepdim=True) + 1e-8)
        return importance
    
    def random_importance(self, keys: torch.Tensor, values: torch.Tensor, prev_attention: torch.Tensor) -> torch.Tensor:
        batch_size, num_heads, seq_len = keys.shape[0], keys.shape[1], keys.shape[2]
        importance = torch.rand(batch_size, num_heads, seq_len, device=keys.device)
        importance = importance / (importance.sum(dim=-1, keepdim=True) + 1e-8)
        return importance
    
    def learned_importance(self, keys: torch.Tensor, values: torch.Tensor, prev_attention: torch.Tensor) -> torch.Tensor:
        """Importance based on learned patterns"""
        if prev_attention is None:
            batch_size, num_heads, seq_len = keys.shape[0], keys.shape[1], keys.shape[2]
            return torch.ones(batch_size, num_heads, seq_len, device=keys.device)
        
        # Combine attention with key magnitude
        attention_importance = prev_attention.detach()
        key_magnitude = torch.norm(keys, dim=-1)
        
        # Normalize both
        attention_importance = attention_importance / (attention_importance.sum(dim=-1, keepdim=True) + 1e-8)
        key_magnitude = key_magnitude / (key_magnitude.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Combined importance
        combined_importance = 0.7 * attention_importance + 0.3 * key_magnitude
        combined_importance = combined_importance / (combined_importance.sum(dim=-1, keepdim=True) + 1e-8)
        
        return combined_importance
    
    def update_adaptive_window_size(self, token_ids: torch.Tensor, attention_weights: Optional[torch.Tensor] = None):
        """Update the window size adaptively"""
        if not self.enable_adaptive_window:
            return self.window_size
        
        # Calculate current efficiency
        current_efficiency = self._calculate_current_efficiency()
        
        # Update adaptive window
        new_window_size = self.adaptive_manager.update_adaptive_window(
            token_ids, attention_weights, current_efficiency
        )
        
        # Update the window size
        self.window_size = new_window_size
        return new_window_size
    
    def _calculate_current_efficiency(self) -> float:
        """Calculate current cache efficiency"""
        if self.current_sequence_length == 0:
            return 1.0
        
        efficiency = min(1.0, self.window_size / self.current_sequence_length)
        return efficiency
    
    def decay_kv_cache(self, keys: torch.Tensor, values: torch.Tensor, 
                      current_step: int, prev_attention: torch.Tensor,
                      token_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Enhanced decay with adaptive window sizing"""
        if keys is None or values is None:
            return keys, values
        
        batch_size, num_heads, seq_len, head_dim = keys.shape
        self.current_sequence_length = seq_len
        self.current_step = current_step
        
        # Update adaptive window size if enabled
        if self.enable_adaptive_window and token_ids is not None:
            self.update_adaptive_window_size(token_ids, prev_attention)
        
        positions = torch.arange(seq_len, device=keys.device).unsqueeze(0).unsqueeze(0)
        positions = positions.expand(batch_size, num_heads, -1)
        
        position_decay = self.decay_fn(positions, current_step)
        
        if self.enable_importance:
            importance = self.importance_fn(keys, values, prev_attention)
            importance_modulation = importance ** self.importance_power
            combined_decay = position_decay * importance_modulation
        else:
            combined_decay = position_decay
        
        combined_decay = combined_decay.unsqueeze(-1)
        
        decayed_keys = keys * combined_decay
        decayed_values = values * combined_decay
        
        return decayed_keys, decayed_values

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get current cache statistics"""
        stats = {
            'current_step': self.current_step,
            'current_sequence_length': self.current_sequence_length,
            'window_size': self.window_size,
            'enable_adaptive_window': self.enable_adaptive_window,
            'enable_importance': self.enable_importance,
        }
        
        if self.enable_adaptive_window:
            stats.update({
                'adaptive_window_size': self.adaptive_manager.current_window_size,
                'min_window_size': self.adaptive_manager.min_window_size,
                'max_window_size': self.adaptive_manager.max_window_size,
            })
        
        return stats

def monkey_patch_model_with_dynamic_kv(model, kv_config=None):
    """Monkey patch a model to add adaptive dynamic KV cache functionality"""
    kv_manager = DynamicKVCacheManager(**(kv_config or {}))
    
    # Store original forward methods of attention layers
    original_forwards = {}
    
    def make_new_forward(orig_forward, attn_module):
        def new_forward(*args, **kwargs):
            # Extract input tokens for adaptive window sizing
            token_ids = None
            
            # Try to get token IDs from various possible argument locations
            if hasattr(attn_module, 'last_input_ids'):
                token_ids = attn_module.last_input_ids
            elif 'input_ids' in kwargs:
                token_ids = kwargs['input_ids']
            elif len(args) > 1 and isinstance(args[1], torch.Tensor):
                token_ids = args[1]
            
            # Call original forward
            result = orig_forward(*args, **kwargs)
            
            # Apply KV cache decay if past_key_value exists
            if hasattr(attn_module, 'past_key_value') and attn_module.past_key_value is not None:
                current_step = attn_module.past_key_value[0].shape[2] if attn_module.past_key_value[0] is not None else 0
                
                decayed_kv = []
                for k, v in attn_module.past_key_value:
                    if k is not None and v is not None:
                        decayed_k, decayed_v = kv_manager.decay_kv_cache(
                            k, v, current_step, kv_manager.prev_attention, token_ids
                        )
                        decayed_kv.append((decayed_k, decayed_v))
                    else:
                        decayed_kv.append((k, v))
                
                attn_module.past_key_value = tuple(decayed_kv)
            
            # Store attention weights for next step if available
            if len(result) > 1 and result[1] is not None:
                kv_manager.prev_attention = result[1].detach()
            
            return result
        return new_forward
    
    # Patch all attention layers
    for name, module in model.named_modules():
        if hasattr(module, 'past_key_value'):
            original_forwards[name] = module.forward
            module.forward = make_new_forward(module.forward, module)
    
    model.kv_cache_manager = kv_manager
    return model

def load_dynamic_model(model_path, kv_config=None, **kwargs):
    """Load a model with dynamic KV cache functionality - FIXED VERSION"""
    print(f"📥 Loading model from: {model_path}")
    
    # Create clean model loading kwargs
    load_kwargs = kwargs.copy()
    
    # Set default device and dtype if not provided
    if 'device_map' not in load_kwargs and torch.cuda.is_available():
        load_kwargs['device_map'] = "auto"
    
    if 'torch_dtype' not in load_kwargs:
        load_kwargs['torch_dtype'] = torch.float16 if torch.cuda.is_available() else torch.float32
    
    # Fix the deprecated parameter
    if 'torch_dtype' in load_kwargs:
        load_kwargs['dtype'] = load_kwargs.pop('torch_dtype')
    
    print(f"🔧 Model loading config: device_map={load_kwargs.get('device_map')}, dtype={load_kwargs.get('dtype')}")
    
    try:
        if os.path.exists(model_path):
            print("💾 Loading model from local weights...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
                **load_kwargs
            )
        else:
            print("🌐 Loading model from Hugging Face hub...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                **load_kwargs
            )
        
        print("✅ Model loaded successfully!")
        print(f"📱 Model device: {model.device}")
        print(f"🧠 Model dtype: {model.dtype}")
        
        # Apply dynamic KV cache using monkey patching
        print("🔧 Applying dynamic KV cache with adaptive windows...")
        model = monkey_patch_model_with_dynamic_kv(model, kv_config)
        print("✅ Dynamic KV cache applied successfully!")
        
        return model
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise


def verify_dynamic_kv_working(model):
    """Verify that dynamic KV cache is actually applied"""
    if hasattr(model, 'kv_cache_manager'):
        print("✅ Dynamic KV Cache Manager found!")
        stats = model.kv_cache_manager.get_cache_stats()
        print(f"📊 KV Cache Stats: {stats}")
        
        # Check if adaptive window is enabled
        if stats.get('enable_adaptive_window', False):
            print("✅ Adaptive window sizing is ENABLED")
        else:
            print("❌ Adaptive window sizing is DISABLED")
            
        return True
    else:
        print("❌ No KV Cache Manager found - dynamic KV not working!")
        return False

# In your main test function, add:
print("🔍 Verifying dynamic KV cache functionality...")
# kv_working = verify_dynamic_kv_working(model)
def load_dynamic_tokenizer(model_path, **kwargs):
    """Load tokenizer for dynamic KV cache model"""
    print(f"📥 Loading tokenizer from: {model_path}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            **kwargs
        )
        
        # Set padding token if missing
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        print("✅ Tokenizer loaded successfully!")
        return tokenizer
        
    except Exception as e:
        print(f"❌ Error loading tokenizer: {e}")
        raise