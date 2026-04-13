# Hydra: Unifying Document Retrieval and Generation in a Single Vision-Language Model

Training and evaluation code for the Hydra paper.

## Paper
https://arxiv.org/abs/2603.28554

## Models

| Model | HuggingFace |
|---|---|
| HydraQwen3.5-4B | [athrael-soju/HydraQwen3.5-4B](https://huggingface.co/athrael-soju/HydraQwen3.5-4B) |
| HydraQwen2.5-Omni-3B | [athrael-soju/HydraQwen2.5-Omni-3B](https://huggingface.co/athrael-soju/HydraQwen2.5-Omni-3B) |
| Controlled baseline | [athrael-soju/ColQwen3.5-4B-controlled-baseline](https://huggingface.co/athrael-soju/ColQwen3.5-4B-controlled-baseline) |
| GritLM ablation | [athrael-soju/DualHead-GritLM-Qwen3.5-4B](https://huggingface.co/athrael-soju/DualHead-GritLM-Qwen3.5-4B) |

## Structure

```
hydra/
├── models/
│   ├── hydra_qwen35.py          # HydraQwen3.5 model class
│   ├── hydra_omni.py            # HydraQwen2.5-Omni model class
│   └── pipeline.py              # RAG pipeline
├── eval/
│   ├── eval_vidore_mteb.py      # ViDoRe V1/V2/V3 retrieval eval
│   ├── eval_vidore_omni.py      # ViDoRe eval for omni variant
│   ├── eval_audiocaps.py        # AudioCaps zero-shot retrieval
│   ├── eval_generation.py       # Generation equivalence (ANLS)
│   ├── eval_msrvtt.py           # Video retrieval eval
│   ├── bench_docvqa_anls.py     # DocVQA ANLS benchmark
│   ├── bench_vqa_multi.py       # Multi-benchmark VQA eval
│   ├── bench_mode_switching.py  # Mode-switch latency benchmark
│   ├── bench_vram.py            # VRAM measurement
│   ├── statistical_analysis.py  # Bootstrap CI, Wilcoxon, TOST
│   └── test_gritlm_lora_on.py  # GritLM ablation: LoRA-on generation test
├── training/
│   ├── train_retrieval.py       # Hydra retrieval-only training
│   ├── train_dual_head.py       # GritLM-style joint training (ablation)
│   └── train_multimodal.py      # Omni multimodal training
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt

# Retrieval evaluation (ViDoRe V1)
python eval/eval_vidore_mteb.py --model athrael-soju/HydraQwen3.5-4B

# Generation equivalence
python eval/bench_docvqa_anls.py --model athrael-soju/HydraQwen3.5-4B

# Train retrieval adapter
python training/train_retrieval.py
```

## Raw results

All evaluation JSONs are available in the [HydraQwen3.5-4B model repo](https://huggingface.co/athrael-soju/HydraQwen3.5-4B/tree/main/results).

## Citation

```bibtex
@article{georgiou2026hydra,
  title={Hydra: Unifying Document Retrieval and Generation in a Single Vision-Language Model},
  author={Georgiou, Athos},
  year={2026}
}
```

## License

Apache 2.0
