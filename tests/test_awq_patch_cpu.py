"""Usage: python tests/test_awq_patch_cpu.py {patch,nopatch} <dir with granite tokenizer files>

Local CPU check of quantlab.awq_patches on a tiny random Granite model (FP16).

The last layer's MLP weights are scaled up so that the per-batch FP16 sum of squared
errors exceeds 65,504, reproducing the pilot failure; then the patch must fix it."""
import json, sys
from pathlib import Path
import torch
from datasets import Dataset
from transformers import GraniteConfig, GraniteForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier

use_patch = sys.argv[1] == "patch"
# test-only: CPU has no pinned memory; the GPU path is unaffected
from llmcompressor.pipelines.cache import IntermediatesCache
IntermediatesCache._pin_intermediate = classmethod(lambda cls, iv: None)
cfg = GraniteConfig(vocab_size=100352, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                    tie_word_embeddings=False, residual_multiplier=0.22, embedding_multiplier=12.0,
                    attention_multiplier=0.0078125, logits_scaling=8.0)
torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
tiny = str(Path(__file__).resolve().parent / "_tiny_granite")  # created on first run, not committed
if not Path(tiny, "config.json").exists():
    m = GraniteForCausalLM(cfg).to(torch.float16)
    with torch.no_grad():
        m.model.layers[1].mlp.down_proj.weight.mul_(400)
    m.save_pretrained(tiny)
    AutoTokenizer.from_pretrained(sys.argv[2]).save_pretrained(tiny)
model = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float16)
rows = [json.loads(l) for l in open(Path(__file__).resolve().parents[1] / "data/calibration/calibration.jsonl")][:8]
ids = [r["input_ids"][:256] for r in rows]
ds = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
if use_patch:
    from quantlab import awq_patches
    print(awq_patches.apply())
recipe = [AWQModifier(duo_scaling=True),
          QuantizationModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
try:
    oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=256, num_calibration_samples=8,
            shuffle_calibration_samples=False)
    print("RESULT ok")
except Exception as e:
    import traceback; traceback.print_exc(); print("RESULT failed:", str(e)[:120])
if use_patch:
    print("STATS", awq_patches.STATS)
