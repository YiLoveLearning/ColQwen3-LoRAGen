from PIL import Image

from grounded_qa.critics import EvidenceSupportCritic
from grounded_qa.schemas import EvidenceBlock


def test_evidence_critic_salvages_supported_block_from_truncated_json():
    class Engine:
        def generate(self, image, user_prompt, max_new_tokens):
            return """
{
  "critic_name": "EvidenceSupportCritic",
  "supported_blocks": [
    {
      "block_id": "table-block",
      "support_level": "high",
      "score": 0.98,
      "reason": "Contains the needed values."
    }
  ],
  "rejected_blocks": [
    {
      "block_id": "title-block",
      "reason": "Only a title."
"""

    candidates = [
        EvidenceBlock(
            block_id="title-block",
            pdf_path="doc.pdf",
            page_no=1,
            page_index=0,
            bbox=(0, 0, 10, 10),
            text="Title only",
            scores={"total": 0.9},
        ),
        EvidenceBlock(
            block_id="table-block",
            pdf_path="doc.pdf",
            page_no=1,
            page_index=0,
            bbox=(0, 10, 10, 20),
            text="Answer table",
            scores={"total": 0.8},
        ),
    ]

    critic = EvidenceSupportCritic(engine=Engine(), max_new_tokens=128)
    result = critic.review("question", "answer", candidates, Image.new("RGB", (10, 10)))

    assert result.critic_parse_error is True
    assert [block["block_id"] for block in result.supported_blocks] == ["table-block"]
    assert result.rejected_blocks[0]["block_id"] == "title-block"
