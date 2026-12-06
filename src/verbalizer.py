from __future__ import annotations

from typing import Optional

from .llm_client import GenerationOutput, Qwen3Client
from .schemas import KBSResult


VERBALIZATION_MAX_NEW_TOKENS = 200

VERBALIZER_SYSTEM_PROMPT = """You are a concise D&D 5e SRD 5.1 rules explainer.
You are given a verified deterministic verdict, proof trace, side effects, missing fields, and SRD 5.1 citations produced by a symbolic knowledge base.

Rules:
1. Start your response with: VERDICT: <exact verdict from the KBS>
2. Never contradict the KBS verdict.
3. If verdict is INSUFFICIENT_DATA, explicitly list every missing field.
4. If there is a concentration consequence (e.g. an active spell ends), explicitly state it.
5. Cite the provided SRD 5.1 section reference.
6. Keep the explanation concise (under 150 words, no repetition).
"""


def verbalize_proof_trace(
    client: Qwen3Client,
    question: str,
    kbs_result: KBSResult,
    greedy: bool = False,
    seed: Optional[int] = None,
) -> GenerationOutput:
    """Stage 3: Convert deterministic KBS proof trace into a concise explanation (max 200 tokens)."""
    payload = [
        f"Question: {question}",
        f"Verified Verdict: {kbs_result.verdict}",
        f"Missing Fields: {', '.join(kbs_result.missing_fields) if kbs_result.missing_fields else 'None'}",
        f"Side Effects: {', '.join(kbs_result.side_effects) if kbs_result.side_effects else 'None'}",
        "Proof Trace:",
        *[f"- {step}" for step in kbs_result.proof_trace],
        f"SRD Citations: {'; '.join(kbs_result.srd_citations)}",
    ]
    messages = [
        {"role": "system", "content": VERBALIZER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(payload)},
    ]
    return client.generate_chat(
        messages=messages,
        max_new_tokens=VERBALIZATION_MAX_NEW_TOKENS,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
    )
