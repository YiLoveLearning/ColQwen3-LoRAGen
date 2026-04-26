#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from grounded_qa.answering import AnswerGenerator
from grounded_qa.critics import CompletenessCritic, EvidenceSupportCritic
from grounded_qa.pipeline import PageGroundedQAPipeline
from grounded_qa.reranker import QwenVlReranker
from grounded_qa.retrieval import PageRetriever, load_index_or_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Page-first grounded QA with reranked evidence.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", default="", help="Path to one existing PDF page index .pt file.")
    source.add_argument("--index-dir", default="", help="Directory containing existing PDF page index .pt files.")
    parser.add_argument("--question", required=True, help="User question.")
    parser.add_argument("--output-dir", default="./outputs/grounded_qa", help="Parent output directory.")

    parser.add_argument("--model-path", default="./models/base_models/qwen3-vl-4b-instruct")
    parser.add_argument("--adapter-path", default="./outputs/stage1_base_retriever/adapter_latest")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--max-num-visual-tokens", type=int, default=1280)
    parser.add_argument("--embed-dim", type=int, default=320)
    parser.add_argument("--retrieval-head-name", default="custom_text_proj")
    parser.add_argument("--enable-bidirectional-attention", type=int, default=0, choices=[0, 1])

    parser.add_argument("--reranker-model-path", default="Qwen/Qwen3-VL-Reranker-2B")
    parser.add_argument("--reranker-device", default="auto", choices=["auto", "cuda", "cpu"])

    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank-top-k", type=int, default=1)
    parser.add_argument("--refine-top-k", type=int, default=5)
    parser.add_argument("--max-refinement-rounds", type=int, default=1)
    parser.add_argument("--evidence-top-k", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=144)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    from cli.infer_stage1_retrieve_generate import Stage1RetrieverGenerator

    loaded_index = load_index_or_dir(index=args.index, index_dir=args.index_dir)
    engine = Stage1RetrieverGenerator(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        device=args.device,
        attn_impl=args.attn_impl,
        max_num_visual_tokens=args.max_num_visual_tokens,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
        enable_bidirectional_attention=args.enable_bidirectional_attention == 1,
    )
    retriever = PageRetriever(engine=engine, loaded_index=loaded_index)
    reranker = QwenVlReranker(
        model_path=args.reranker_model_path,
        device=args.reranker_device,
        dpi=args.dpi,
    )
    answer_generator = AnswerGenerator(engine=engine, dpi=args.dpi, max_new_tokens=args.max_new_tokens)
    completeness_critic = CompletenessCritic(engine=engine, dpi=args.dpi, max_new_tokens=args.max_new_tokens)
    evidence_critic = EvidenceSupportCritic(engine=engine, max_new_tokens=args.max_new_tokens)
    pipeline = PageGroundedQAPipeline(
        retriever=retriever,
        reranker=reranker,
        answer_generator=answer_generator,
        completeness_critic=completeness_critic,
        evidence_critic=evidence_critic,
        output_dir=Path(args.output_dir),
        top_k=args.top_k,
        rerank_top_k=args.rerank_top_k,
        refine_top_k=args.refine_top_k,
        max_refinement_rounds=args.max_refinement_rounds,
        evidence_top_k=args.evidence_top_k,
        dpi=args.dpi,
    )
    result = pipeline.run(args.question)
    print(result["artifacts"].result_json_path)


if __name__ == "__main__":
    main()
