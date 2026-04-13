"""ViDoRe eval using MTEB framework — multi-GPU.

Usage:
    python eval_vidore_mteb.py --version v1
    python eval_vidore_mteb.py --version v2v3 --num-gpus 6 --gpu-offset 1
    python eval_vidore_mteb.py --version all --base-model Qwen/Qwen3.5-4B --adapter-path athrael-soju/HydraQwen3.5-4B
"""
import argparse
import os
import sys
import subprocess
import json

VIDORE_V1 = [
    "VidoreArxivQARetrieval",
    "VidoreDocVQARetrieval",
    "VidoreShiftProjectRetrieval",
    "VidoreSyntheticDocQAAIRetrieval",
    "VidoreSyntheticDocQAEnergyRetrieval",
    "VidoreSyntheticDocQAGovernmentReportsRetrieval",
    "VidoreSyntheticDocQAHealthcareIndustryRetrieval",
    "VidoreTabfquadRetrieval",
    "VidoreTatdqaRetrieval",
]

VIDORE_V2 = [
    "Vidore2BioMedicalLecturesRetrieval",
    "Vidore2ESGReportsHLRetrieval",
    "Vidore2ESGReportsRetrieval",
    "Vidore2EconomicsReportsRetrieval",
]

VIDORE_V3 = [
    "Vidore3ComputerScienceRetrieval",
    "Vidore3EnergyRetrieval",
    "Vidore3FinanceEnRetrieval",
    "Vidore3FinanceFrRetrieval",
    "Vidore3HrRetrieval",
    "Vidore3IndustrialRetrieval",
    "Vidore3PharmaceuticalsRetrieval",
    "Vidore3PhysicsRetrieval",
]

TASK_SETS = {
    "v1": VIDORE_V1,
    "v2": VIDORE_V2,
    "v3": VIDORE_V3,
    "v2v3": VIDORE_V2 + VIDORE_V3,
    "all": VIDORE_V1 + VIDORE_V2 + VIDORE_V3,
}

NUM_GPUS = 7

WORKER_SCRIPT = r'''
import os, sys, torch, torch.nn.functional as F

gpu_id = sys.argv[1]
task_name = sys.argv[2]
adapter_path = sys.argv[3]
base_model = sys.argv[4]
results_dir = sys.argv[5]

os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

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

# Patch bidirectional attention
from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
from peft import PeftModel

print(f"[GPU {gpu_id}] {task_name}: loading model...", flush=True)
model = ColQwen3_5.from_pretrained(
    base_model, torch_dtype=torch.bfloat16,
    use_cache=False, attn_implementation="sdpa",
    ignore_mismatched_sizes=True,
)

for layer in model.language_model.layers:
    if layer.layer_type == "full_attention":
        _orig = layer.forward
        def make_bidir(orig):
            def bidir(hidden_states, position_embeddings, attention_mask=None, **kw):
                if (attention_mask is not None and attention_mask.ndim == 4 and attention_mask.dtype.is_floating_point):
                    min_dtype = torch.finfo(attention_mask.dtype).min
                    diag = torch.diagonal(attention_mask, dim1=-2, dim2=-1)
                    is_valid = diag > (min_dtype / 2)
                    bidir_mask = torch.where(
                        is_valid.unsqueeze(-1) & is_valid.unsqueeze(-2),
                        attention_mask.new_zeros(1),
                        attention_mask.new_full((1,), min_dtype),
                    )
                    attention_mask = bidir_mask
                return orig(hidden_states, position_embeddings=position_embeddings,
                            attention_mask=attention_mask, **kw)
            return bidir
        layer.forward = make_bidir(_orig)

model = PeftModel.from_pretrained(model, adapter_path)
model = model.cuda().eval()

processor = ColQwen3_5Processor.from_pretrained(base_model, max_num_visual_tokens=768)

# Monkey-patch MTEB's ColQwen3_5Wrapper to use our model
import mteb
from mteb.models.model_implementations.colqwen_models import ColQwen3_5Wrapper
from mteb.models.model_meta import ModelMeta, ScoringFunction

n_params = sum(p.numel() for p in model.parameters())
model_tag = base_model.split("/")[-1].lower().replace("qwen3.5-", "")

class DualHeadWrapper(ColQwen3_5Wrapper):
    def __init__(self):
        # Skip parent __init__, set up manually
        self.device = "cuda:0"
        self.model = model
        self.processor = processor
        self.mteb_model_meta = ModelMeta(
            loader=None, name=f"athrael-soju/dual-head-{model_tag}", revision=None,
            release_date="2026-03-23", languages=None, n_parameters=n_params,
            memory_usage_mb=int(n_params * 2 / 1e6), max_tokens=262144, embed_dim=320,
            license="apache-2.0", open_weights=True, public_training_code=None,
            public_training_data=None, similarity_fn_name=ScoringFunction.MAX_SIM,
            framework=["PyTorch"], reference=None, use_instructions=False,
            training_datasets=None, modalities=["image", "text"],
            model_type=["late-interaction"],
        )

print(f"[GPU {gpu_id}] {task_name}: running MTEB eval...", flush=True)
wrapper = DualHeadWrapper()
tasks = mteb.get_tasks(tasks=[task_name])
results = mteb.evaluate(
    wrapper, tasks=tasks, encode_kwargs={"batch_size": 4},
    prediction_folder=os.path.join(results_dir, task_name),
)

for task_result in results:
    for split, scores in task_result.scores.items():
        if scores:
            ndcg5 = scores[0].get("ndcg_at_5", 0)
            ndcg10 = scores[0].get("ndcg_at_10", 0)
            print(f"[GPU {gpu_id}] {task_name}: nDCG@5={ndcg5:.4f}  nDCG@10={ndcg10:.4f}", flush=True)

print(f"[GPU {gpu_id}] {task_name}: DONE", flush=True)
'''

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", default="athrael-soju/HydraQwen3.5-4B")
    p.add_argument("--results-dir", default="/tmp/mteb_results")
    p.add_argument("--num-gpus", type=int, default=NUM_GPUS)
    p.add_argument("--gpu-offset", type=int, default=0, help="First GPU index to use (e.g. 1 to skip GPU 0)")
    p.add_argument("--version", default="v1", choices=list(TASK_SETS.keys()),
                   help="Task set: v1, v2, v3, v2v3, or all")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    tasks = TASK_SETS[args.version]
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    print(f"Running {args.version}: {len(tasks)} tasks on GPUs {args.gpu_offset}-{args.gpu_offset + args.num_gpus - 1}")

    # Write worker
    worker_path = "/tmp/mteb_worker.py"
    with open(worker_path, "w") as f:
        f.write(WORKER_SCRIPT)

    # Launch all tasks across GPUs
    procs = []
    for i, task in enumerate(tasks):
        gpu = str((i % args.num_gpus) + args.gpu_offset)
        log_file = os.path.join(results_dir, f"{task}.log")
        with open(log_file, "w") as lf:
            p = subprocess.Popen(
                [sys.executable, worker_path, gpu, task, args.adapter_path, args.base_model, results_dir],
                stdout=lf, stderr=subprocess.STDOUT,
            )
        procs.append((p, task, log_file))
        print(f"Launched {task} on GPU {gpu} (PID {p.pid})", flush=True)

    # Wait and collect
    for p, task, log_file in procs:
        p.wait()
        rc = p.returncode
        status = "OK" if rc == 0 else f"FAILED (rc={rc})"
        print(f"  {task}: {status}", flush=True)

    # Summarize results
    print("\n" + "=" * 60)
    results = {}
    for task in tasks:
        result_dir = os.path.join(results_dir, task)
        for root, dirs, files in os.walk(result_dir):
            for f in files:
                if f.endswith(".json") and f != "model_meta.json":
                    data = json.load(open(os.path.join(root, f)))
                    scores = data.get("scores", {})
                    for split, split_scores in scores.items():
                        if split_scores:
                            ndcg5 = split_scores[0].get("ndcg_at_5", 0)
                            results[task] = ndcg5
                            print(f"  {task}: nDCG@5 = {ndcg5:.4f}")

    if results:
        import numpy as np
        avg = float(np.mean(list(results.values())))
        print(f"\n  AVERAGE nDCG@5 = {avg:.4f}")
        json.dump({args.version: results, "avg": avg}, open(os.path.join(results_dir, "summary.json"), "w"), indent=2)

    print("\nDone.", flush=True)
