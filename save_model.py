import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from architecture_implementation.modeling_dynamic_Gemma import monkey_patch_model_with_dynamic_kv
import os
import json
import shutil

def create_and_save_dynamic_model():
    """Create and save the dynamic Qwen model using monkey patching"""
    
    # Save directory
    save_dir = "google/gemma-3-1b-it"
    os.makedirs(save_dir, exist_ok=True)
    
    # Load original model with memory optimization
    print("Loading original Qwen model with memory optimization...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b-it",
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained("gemma-2-2b-it")
    
    # Apply dynamic KV cache using monkey patching
    print("Applying dynamic KV cache...")
    kv_config = {
        "decay_type": "exponential",
        "importance_metric": "attention",
        "window_size": 2048,
        "decay_factor": 0.95,
        "importance_power": 0.7,
        "min_decay": 0.2
    }
    
    model = monkey_patch_model_with_dynamic_kv(model, kv_config)
    
    # Save the model using the proper save_pretrained method
    print("Saving model...")
    model.save_pretrained(
        save_dir,
        max_shard_size="2GB",
        safe_serialization=True
    )
    
    # Save tokenizer
    tokenizer.save_pretrained(save_dir)
    
    # Update config to indicate dynamic KV cache
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, "r") as f:
        config_data = json.load(f)
    
    config_data["dynamic_kv_cache"] = True
    config_data["kv_cache_manager_config"] = kv_config
    
    with open(config_path, "w") as f:
        json.dump(config_data, f, indent=2)
    
    # Save the modeling file
    print("Saving modeling file...")
    with open(os.path.join(save_dir, "modeling_dynamic_qwen.py"), "w") as f:
        with open("modeling_dynamic_qwen.py", "r") as source_file:
            f.write(source_file.read())
    
    # Create __init__.py
    with open(os.path.join(save_dir, "__init__.py"), "w") as f:
        f.write("from .modeling_dynamic_qwen import *\n")
    
    # Verify all required files are present
    print("Verifying saved files...")
    required_files = [
        'config.json',
        'model.safetensors',
        'tokenizer_config.json',
        'vocab.json',
        'merges.txt',
        'special_tokens_map.json',
        'tokenizer.json'
    ]
    
    for file in required_files:
        file_path = os.path.join(save_dir, file)
        if os.path.exists(file_path):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} (missing)")
    
    print(f"Model successfully saved to {save_dir}")
    print("You can load it with: from modeling_dynamic_qwen import load_dynamic_model")
    print("Then: model = load_dynamic_model('./qwen-dynamic-kv-1.7B')")

def create_model_without_full_loading():
    """Alternative method: Create model files without loading full model into memory"""
    
    save_dir = "./qwen-dynamic-kv-1.7B"
    os.makedirs(save_dir, exist_ok=True)
    
    print("Using alternative method to create model files...")
    
    # Step 1: Save tokenizer and config first
    print("Saving tokenizer and config...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    config = AutoConfig.from_pretrained("Qwen/Qwen3-1.7B")
    
    tokenizer.save_pretrained(save_dir)
    
    # Update config
    config_dict = config.to_dict()
    config_dict["dynamic_kv_cache"] = True
    config_dict["kv_cache_manager_config"] = {
        "decay_type": "exponential",
        "importance_metric": "attention",
        "window_size": 2048,
        "decay_factor": 0.95,
        "importance_power": 0.7,
        "min_decay": 0.2
    }
    
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    
    # Step 2: Copy modeling file
    print("Saving modeling file...")
    with open(os.path.join(save_dir, "modeling_dynamic_qwen.py"), "w") as f:
        with open("modeling_dynamic_qwen.py", "r") as source_file:
            f.write(source_file.read())
    
    # Step 3: Create __init__.py
    with open(os.path.join(save_dir, "__init__.py"), "w") as f:
        f.write("from .modeling_dynamic_qwen import *\n")
    
    # Create a README explaining how to use
    readme_content = """# Dynamic KV Cache Qwen Model

This model uses dynamic KV cache functionality. When loaded, it will automatically:
1. Download the original Qwen/Qwen3-1.7B weights
2. Apply dynamic KV cache monkey patching
3. Provide enhanced memory management for long sequences

Usage:
```python
from modeling_dynamic_qwen import load_dynamic_model

model = load_dynamic_model("./qwen-dynamic-kv-1.7B")
tokenizer = AutoTokenizer.from_pretrained("./qwen-dynamic-kv-1.7B")"""


create_and_save_dynamic_model()