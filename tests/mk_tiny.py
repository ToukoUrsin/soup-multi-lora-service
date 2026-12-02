
import sys, os
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
import torch
out = sys.argv[1]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=16, vocab_size=151936, tie_word_embeddings=True, max_position_embeddings=4096)
torch.manual_seed(0)
m = Qwen3ForCausalLM(cfg)
m.save_pretrained(out)
tok.save_pretrained(out)
print("ok", sum(p.numel() for p in m.parameters()))
