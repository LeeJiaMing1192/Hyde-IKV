#!/usr/bin/env python3
"""
Loader script that makes integrated Gemma load like regular Transformers models
"""

# Import your architecture file to apply the monkey patch
from final_mod_architecture import IntegratedAccuracyAwareAttention

# Now import transformers - the patch will be applied
from transformers import AutoModelForCausalLM, AutoTokenizer, GemmaForCausalLM
import torch

def load_integrated_gemma(model_name="google/gemma-2b-it", **kwargs):
    """
    Load integrated Gemma model just like any other Transformers model
    """
    # Set default integrated parameters if not provided
    integrated_kwargs = {
        'decay_type': 'cosine',
        'window_size': 2048,
        'min_decay': 0.6,
        'compression_ratio': 0.4,
        'accuracy_threshold': 0.95,
        'torch_dtype': torch.float16,
        'device_map': 'auto',
        **kwargs  # Override with user provided kwargs
    }
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load model with integrated architecture
    model = AutoModelForCausalLM.from_pretrained(model_name, **integrated_kwargs)
    
    return model, tokenizer

# Example usage
if __name__ == "__main__":
    # Load model just like regular Transformers!
    model, tokenizer = load_integrated_gemma(
        "google/gemma-2b-it",
        decay_type="cosine",
        window_size=2048,
        min_decay=0.6
    )
    
    print("✅ Integrated Gemma loaded successfully!")
    print(f"Model device: {model.device}")
    print(f"Model dtype: {model.dtype}")