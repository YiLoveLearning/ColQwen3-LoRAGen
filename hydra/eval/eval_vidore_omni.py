"""ViDoRe eval using MTEB — multi-GPU parallel.

Runs each task on a separate GPU via subprocesses.
Uses MTEB's ColQwen wrapper with vidore/colqwen-omni-v0.1.

Usage:
    python eval_vidore.py --version v1
    python eval_vidore.py --version v2v3 --num-gpus 6 --gpu-offset 1
    python eval_vidore.py --version all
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
import os, sys, torch

gpu_id = sys.argv[1]
task_name = sys.argv[2]
model_name = sys.argv[3]
results_dir = sys.argv[4]

os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

from colpali_engine.models import ColQwen2_5Omni, ColQwen2_5OmniProcessor

print(f"[GPU {gpu_id}] {task_name}: loading model...", flush=True)
model = ColQwen2_5Omni.from_pretrained(
    model_name, torch_dtype=torch.bfloat16,
    device_map="cuda", attn_implementation="sdpa",
    ignore_mismatched_sizes=True,
).eval()

processor = ColQwen2_5OmniProcessor.from_pretrained(model_name)

# Patch bidirectional attention for all decoder layers
for layer in model.model.layers:
    _orig = layer.forward
    def make_bidir(orig):
        def bidir(hidden_states, position_embeddings=None, attention_mask=None, **kw):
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

# Create MTEB wrapper
import mteb
from mteb.models.model_meta import ModelMeta, ScoringFunction

# Try to find the right wrapper class
try:
    from mteb.models.model_implementations.colqwen_models import ColQwen2_5OmniWrapper as WrapperBase
    print(f"[GPU {gpu_id}] Using ColQwen2_5OmniWrapper", flush=True)
except ImportError:
    try:
        from mteb.models.model_implementations.colqwen_models import ColQwen2_5Wrapper as WrapperBase
        print(f"[GPU {gpu_id}] Using ColQwen2_5Wrapper (fallback)", flush=True)
    except ImportError:
        from mteb.models.model_implementations.colqwen_models import ColQwen3_5Wrapper as WrapperBase
        print(f"[GPU {gpu_id}] Using ColQwen3_5Wrapper (fallback)", flush=True)

n_params = sum(p.numel() for p in model.parameters())

class OmniWrapper(WrapperBase):
    def __init__(self):
        self.device = "cuda:0"
        self.mdl = model
        self.model = model
        self.processor = processor
        self.mteb_model_meta = ModelMeta(
            loader=None, name="vidore/colqwen-omni-v0.1", revision=None,
            release_date="2026-03-28", languages=None, n_parameters=n_params,
            memory_usage_mb=int(n_params * 2 / 1e6), max_tokens=262144, embed_dim=128,
            license="apache-2.0", open_weights=True, public_training_code=None,
            public_training_data=None, similarity_fn_name=ScoringFunction.MAX_SIM,
            framework=["PyTorch"], reference=None, use_instructions=False,
            training_datasets=None, modalities=["image", "text"],
            model_type=["late-interaction"],
        )

print(f"[GPU {gpu_id}] {task_name}: running eval...", flush=True)
wrapper = OmniWrapper()
tasks = mteb.get_tasks(tasks=[task_name])
results = mteb.evaluate(
    wrapper, tasks=tasks, encode_kwargs={"batch_size": 4},
    prediction_folder=os.path.join(results_dir, task_name),
)

# Extract and print score
for r in results:
    scores = r.scores.get("test", [{}])
    if scores:
        ndcg5 = scores[0].get("ndcg_at_5", "N/A")
        print(f"[GPU {gpu_id}] {task_name}: nDCG@5 = {ndcg5}", flush=True)

print(f"[GPU {gpu_id}] {task_name}: DONE", flush=True)
'''


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vidore/colqwen-omni-v0.1")
    p.add_argument("--version", default="all", choices=list(TASK_SETS.keys()))
    p.add_argument("--results-dir", default="/tmp/hydra_omni_eval")
    p.add_argument("--num-gpus", type=int, default=NUM_GPUS)
    p.add_argument("--gpu-offset", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    tasks = TASK_SETS[args.version]
    os.makedirs(args.results_dir, exist_ok=True)

    # Write worker script to temp file
    worker_path = "/tmp/_vidore_worker.py"
    with open(worker_path, "w") as f:
        f.write(WORKER_SCRIPT)

    print(f"Evaluating {len(tasks)} tasks on {args.num_gpus} GPUs (offset {args.gpu_offset})")
    print(f"Model: {args.model}")
    print(f"Results: {args.results_dir}")

    # Launch tasks in batches of num_gpus
    all_results = {}
    for batch_start in range(0, len(tasks), args.num_gpus):
        batch_tasks = tasks[batch_start:batch_start + args.num_gpus]
        procs = []

        for i, task in enumerate(batch_tasks):
            gpu = str(args.gpu_offset + i)
            cmd = [sys.executable, worker_path, gpu, task, args.model, args.results_dir]
            print(f"  Launching {task} on GPU {gpu}")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            procs.append((task, p))

        # Wait for batch
        for task, p in procs:
            stdout, _ = p.communicate()
            output = stdout.decode()
            print(output)

            # Parse nDCG@5 from output
            for line in output.split("\n"):
                if "nDCG@5" in line and "=" in line:
                    try:
                        score = float(line.split("=")[-1].strip())
                        all_results[task] = score
                    except ValueError:
                        pass

    # Summary
    print(f"\n{'='*60}")
    print(f"ViDoRe {args.version.upper()} Results")
    print(f"{'='*60}")
    for task, score in sorted(all_results.items()):
        print(f"  {task}: {score:.4f}")
    valid = [v for v in all_results.values() if v is not None]
    avg = sum(valid) / len(valid) if valid else 0
    print(f"\n  Average nDCG@5: {avg:.4f} ({len(valid)}/{len(tasks)} tasks)")

    # Save
    results_path = os.path.join(args.results_dir, f"vidore_{args.version}_results.json")
    with open(results_path, "w") as f:
        json.dump({"version": args.version, "model": args.model, "results": all_results, "average": avg}, f, indent=2)
    print(f"\nSaved to {results_path}")
