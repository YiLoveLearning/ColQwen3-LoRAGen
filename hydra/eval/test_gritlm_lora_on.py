"""Test GritLM dual-head model: generation with LoRA ON vs LoRA OFF.

Does GritLM-style joint training enable generation WITHOUT toggling LoRA off?
"""
import sys, os, torch, torch.nn.functional as F

# B200 patches
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionPatchEmbed, Qwen3_5Model

_orig_pf = Qwen3_5VisionPatchEmbed.forward
def _patched_pf(self, hs):
    dt = self.proj.weight.dtype
    hs = hs.reshape(-1, self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size)
    return F.linear(hs.to(dtype=dt), self.proj.weight.reshape(self.embed_dim, -1), self.proj.bias)
Qwen3_5VisionPatchEmbed.forward = _patched_pf

_orig_mf = Qwen3_5Model.forward
def _patched_mf(self, *a, **kw):
    self.rope_deltas = None
    return _orig_mf(self, *a, **kw)
Qwen3_5Model.forward = _patched_mf

for p in [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"), "/root"]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from hydra import HydraQwen3_5
from datasets import load_dataset
from transformers import AutoProcessor

adapter_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dual_head_4b_v4"
base_model = "Qwen/Qwen3.5-4B"

print(f"Loading model with adapter: {adapter_path}")
hydra = HydraQwen3_5.from_pretrained(base_model=base_model, adapter_path=adapter_path)
proc = AutoProcessor.from_pretrained(base_model)

ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")

# Test 1: LoRA OFF generation
print("\n" + "=" * 60)
print("  LoRA OFF generation (standard Hydra mode)")
print("=" * 60)
for i in range(5):
    img = ds[i]["image"].convert("RGB")
    q = ds[i]["question"]
    gt = ds[i]["answers"]
    ans = hydra.generate(img, q, max_new_tokens=50, temperature=0)
    print(f"  Q: {q[:70]}")
    print(f"  A: {ans[:100]}")
    print(f"  GT: {gt[0][:50]}")
    print()

# Test 2: LoRA ON generation
print("=" * 60)
print("  LoRA ON generation (GritLM mode - no toggling)")
print("=" * 60)

# Enable LoRA but keep causal attention
model = hydra.model
model.enable_adapter_layers()
hydra._set_causal()

# Load the trained lm_head
lm_head = hydra.lm_head

for i in range(5):
    img = ds[i]["image"].convert("RGB")
    q = ds[i]["question"]
    gt = ds[i]["answers"]

    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": q},
    ]}]
    txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = proc(text=[txt], images=[img], return_tensors="pt", padding=True)
    inp = {k: v.cuda() for k, v in inp.items()}

    # Access the language model directly, bypassing ColQwen's custom_text_proj
    with torch.no_grad():
        # PeftModel -> ColQwen3_5 -> Qwen3_5Model (language_model)
        peft_model = model
        colqwen = peft_model.base_model.model if hasattr(peft_model, 'base_model') else peft_model
        lang_model = colqwen.language_model if hasattr(colqwen, 'language_model') else colqwen.model
        out = lang_model(**inp, use_cache=False, output_hidden_states=True, return_dict=True)
        hidden = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
        logits = lm_head(hidden)

    top5 = torch.topk(logits[0, -1], 5)
    top5_tokens = [proc.tokenizer.decode([t.item()]) for t in top5.indices]
    top5_probs = torch.softmax(top5.values, dim=-1).tolist()

    print(f"  Q: {q[:70]}")
    print(f"  Top-5 tokens: {top5_tokens}")
    print(f"  Top-5 probs:  {[f'{p:.3f}' for p in top5_probs]}")
    print(f"  GT: {gt[0][:50]}")
    print()

# Disable LoRA again
model.disable_adapter_layers()
print("Done.")
