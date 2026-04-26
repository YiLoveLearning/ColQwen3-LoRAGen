from __future__ import annotations

from pathlib import Path
from typing import Any

from .schemas import RerankedPage


ANSWER_PROMPT = """You are a document question answering assistant.
Answer the user question using the complete document page image.
If the page does not contain the answer, say that the answer is not available on this page.

Question:
{query}
"""

FUSION_PROMPT = """You are a document question answering assistant.
Produce one final answer to the question using the page-level answers below.
Prefer answers that are directly supported by page evidence. Be concise.

Question:
{query}

Page-level answers:
{page_answers}
"""


class AnswerGenerator:
    def __init__(self, engine: Any, dpi: int = 144, max_new_tokens: int = 256) -> None:
        self.engine = engine
        self.dpi = dpi
        self.max_new_tokens = max_new_tokens

    def answer_page(self, query: str, page: RerankedPage) -> str:
        from cli.infer_stage1_retrieve_generate import render_pdf_page

        image = render_pdf_page(Path(page.meta.pdf_path), page.meta.page_index, self.dpi)
        prompt = ANSWER_PROMPT.format(query=query)
        return self.engine.generate(image=image, user_prompt=prompt, max_new_tokens=self.max_new_tokens)

    def answer_pages(self, query: str, pages: list[RerankedPage]) -> tuple[str, list[dict[str, str]]]:
        page_answers: list[dict[str, str]] = []
        for page in pages:
            answer = self.answer_page(query, page)
            page_answers.append(
                {
                    "pdf_path": page.meta.pdf_path,
                    "page_no": str(page.meta.page_no),
                    "answer": answer,
                }
            )
        if len(page_answers) == 1:
            return page_answers[0]["answer"], page_answers
        if not page_answers:
            return "", []

        joined = "\n".join(
            f"- {Path(item['pdf_path']).name} page {item['page_no']}: {item['answer']}"
            for item in page_answers
        )
        fusion_prompt = FUSION_PROMPT.format(query=query, page_answers=joined)
        anchor = pages[0]
        from cli.infer_stage1_retrieve_generate import render_pdf_page

        image = render_pdf_page(Path(anchor.meta.pdf_path), anchor.meta.page_index, self.dpi)
        final = self.engine.generate(image=image, user_prompt=fusion_prompt, max_new_tokens=self.max_new_tokens)
        return final, page_answers
