#!/usr/bin/env python3
"""
Test loading the integrated model like a regular Transformers model
"""

# This import applies the monkey patch
from load_integrated_gemma import load_integrated_gemma
import torch

# Example 1: Basic loading
print("Loading integrated Gemma...")
model, tokenizer = load_integrated_gemma("google/gemma-2b-it")

# Example 2: With custom parameters
print("\nLoading with custom parameters...")
model, tokenizer = load_integrated_gemma(
    "google/gemma-2b-it",
    decay_type="exponential",
    window_size=4096,
    min_decay=0.7,
    compression_ratio=0.3
)

# Example 3: Direct Transformers loading (after patch)
print("\nLoading directly with Transformers...")
from transformers import AutoModelForCausalLM, AutoTokenizer

# This will now load the INTEGRATED model automatically!
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2b-it",
    decay_type="cosine",
    window_size=2048,
    torch_dtype=torch.float16,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b-it")

print("✅ All loading methods work!")