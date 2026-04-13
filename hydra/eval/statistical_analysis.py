"""Statistical significance analysis for Hydra retrieval results.

Compares Hydra vs a ColQwen3.5 baseline on ViDoRe V1 (9 tasks) using:
  1. Paired bootstrap CI (B=10,000) on mean nDCG@5 difference
  2. Wilcoxon signed-rank test

CPU-only — operates on pre-computed MTEB JSON files.

Usage:
    python statistical_analysis.py \
        --hydra-dir ../eval_results/4b \
        --baseline-dir /path/to/baseline/eval_results

    # Use hardcoded baseline scores (ColQwen3.5-v3) if no baseline dir:
    python statistical_analysis.py \
        --hydra-dir ../eval_results/4b
"""
import argparse
import json
import os
import numpy as np
from scipy import stats


# V1 tasks in evaluation order
V1_TASKS = [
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

V1_TASK_NAMES = [
    "ArxivQA", "DocVQA", "ShiftProject", "SynthDocQA-AI",
    "SynthDocQA-Energy", "SynthDocQA-Gov", "SynthDocQA-Health",
    "Tabfquad", "Tatdqa",
]

# Hardcoded ColQwen3.5-v3 baseline (3-round optimized, from paper Table 1 footnote)
# Average nDCG@5 = 0.8893
# Per-task scores not available for v3; set to None to require --baseline-dir
HARDCODED_BASELINE = None


def load_ndcg5_scores(results_dir, tasks):
    """Load nDCG@5 from MTEB JSON files."""
    scores = []
    for task in tasks:
        path = os.path.join(results_dir, f"{task}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        with open(path) as f:
            data = json.load(f)
        ndcg5 = data["scores"]["test"][0]["ndcg_at_5"]
        scores.append(ndcg5)
    return np.array(scores)


def paired_bootstrap_ci(a, b, n_boot=10000, alpha=0.05, seed=42):
    """Bootstrap CI on mean(a - b)."""
    rng = np.random.default_rng(seed)
    diffs = a - b
    boot_means = np.array([
        np.mean(rng.choice(diffs, size=len(diffs), replace=True))
        for _ in range(n_boot)
    ])
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(lo), float(hi), boot_means


def main():
    p = argparse.ArgumentParser(description="Statistical analysis of retrieval results")
    p.add_argument("--hydra-dir", required=True,
                   help="Directory with Hydra MTEB JSON files")
    p.add_argument("--baseline-dir", default=None,
                   help="Directory with baseline MTEB JSON files")
    p.add_argument("--baseline-json", default=None,
                   help="Single JSON file with baseline scores (alternative to --baseline-dir)")
    p.add_argument("--metric", default="ndcg_at_5", choices=["ndcg_at_5", "ndcg_at_10"])
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--output", default=None, help="Save results to JSON")
    args = p.parse_args()

    # Load Hydra scores
    hydra_scores = load_ndcg5_scores(args.hydra_dir, V1_TASKS)

    # Load baseline scores
    if args.baseline_json:
        with open(args.baseline_json) as f:
            bdata = json.load(f)
        baseline_scores = np.array([bdata["v1"][task]["ndcg5"] for task in V1_TASKS])
    elif args.baseline_dir:
        baseline_scores = load_ndcg5_scores(args.baseline_dir, V1_TASKS)
    elif HARDCODED_BASELINE is not None:
        baseline_scores = np.array(HARDCODED_BASELINE)
    else:
        print("ERROR: --baseline-dir or --baseline-json required")
        return

    # Per-task comparison
    print(f"\n{'='*70}")
    print(f"  RETRIEVAL STATISTICAL ANALYSIS (ViDoRe V1, {len(V1_TASKS)} tasks)")
    print(f"{'='*70}\n")

    print(f"  {'Task':<20} {'Hydra':>8} {'Baseline':>9} {'Delta':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*9} {'-'*8}")
    for name, h, b in zip(V1_TASK_NAMES, hydra_scores, baseline_scores):
        print(f"  {name:<20} {h:>8.4f} {b:>9.4f} {h-b:>+8.4f}")
    print(f"  {'-'*20} {'-'*8} {'-'*9} {'-'*8}")
    print(f"  {'Average':<20} {np.mean(hydra_scores):>8.4f} "
          f"{np.mean(baseline_scores):>9.4f} "
          f"{np.mean(hydra_scores) - np.mean(baseline_scores):>+8.4f}")

    # Paired differences
    diffs = hydra_scores - baseline_scores
    mean_diff = float(np.mean(diffs))

    # Bootstrap CI
    ci_lo, ci_hi, boot_means = paired_bootstrap_ci(
        hydra_scores, baseline_scores, n_boot=args.n_boot)

    # Bootstrap p-value (two-sided): fraction of bootstrap means on opposite side of 0
    if mean_diff >= 0:
        p_boot = float(2 * np.mean(boot_means <= 0))
    else:
        p_boot = float(2 * np.mean(boot_means >= 0))
    p_boot = min(p_boot, 1.0)

    # Wilcoxon signed-rank test
    try:
        stat_w, p_wilcoxon = stats.wilcoxon(hydra_scores, baseline_scores,
                                             alternative="two-sided")
    except ValueError:
        # All differences are zero
        stat_w, p_wilcoxon = 0.0, 1.0

    # Paired t-test (for completeness)
    stat_t, p_ttest = stats.ttest_rel(hydra_scores, baseline_scores)

    print(f"\n  Statistical Tests:")
    print(f"  {'-'*50}")
    print(f"  Mean nDCG@5 diff:        {mean_diff:+.4f}")
    print(f"  Bootstrap 95% CI:        [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"  Bootstrap p-value:       {p_boot:.4f}")
    print(f"  Wilcoxon signed-rank p:  {p_wilcoxon:.4f} (W={stat_w:.1f})")
    print(f"  Paired t-test p:         {p_ttest:.4f} (t={stat_t:.3f})")
    print(f"")

    includes_zero = ci_lo <= 0 <= ci_hi
    print(f"  Conclusion: 95% CI {'INCLUDES' if includes_zero else 'EXCLUDES'} zero.")
    if includes_zero:
        print(f"  The nDCG@5 difference is NOT statistically significant.")
        print(f"  Hydra's retrieval quality is equivalent to the baseline.")
    else:
        direction = "higher" if mean_diff > 0 else "lower"
        print(f"  Hydra's nDCG@5 is significantly {direction} than baseline.")

    print(f"\n{'='*70}")

    # Save results
    if args.output:
        result = {
            "n_tasks": len(V1_TASKS),
            "hydra_mean": float(np.mean(hydra_scores)),
            "baseline_mean": float(np.mean(baseline_scores)),
            "mean_diff": mean_diff,
            "bootstrap_ci_95": [ci_lo, ci_hi],
            "bootstrap_p": p_boot,
            "wilcoxon_stat": float(stat_w),
            "wilcoxon_p": float(p_wilcoxon),
            "ttest_stat": float(stat_t),
            "ttest_p": float(p_ttest),
            "ci_includes_zero": includes_zero,
            "n_bootstrap": args.n_boot,
            "per_task": {
                name: {"hydra": float(h), "baseline": float(b), "diff": float(h - b)}
                for name, h, b in zip(V1_TASK_NAMES, hydra_scores, baseline_scores)
            },
        }
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
