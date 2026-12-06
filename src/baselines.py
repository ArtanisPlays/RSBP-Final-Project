from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np

from .guardrail import check_loop_details, extract_verdict_from_text
from .llm_client import GenerationOutput, Qwen3Client
from .schemas import VerdictType


BASELINE_MAX_NEW_TOKENS = 256
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

BASELINE1_SYSTEM_PROMPT = """You are a D&D 5e SRD 5.1 rules judge.
Answer whether the character build or combat action is legal under D&D 5e SRD 5.1 rules.
Start your answer with exactly one of:
VERDICT: LEGAL
VERDICT: ILLEGAL
VERDICT: INSUFFICIENT_DATA

Then give a concise explanation citing the relevant SRD 5.1 rule. If information required to decide is missing, answer VERDICT: INSUFFICIENT_DATA and list the missing fields.
"""

BASELINE2_SYSTEM_PROMPT = """You are a D&D 5e SRD 5.1 rules judge.
Use the provided SRD 5.1 reference excerpts to answer whether the character build or combat action is legal.
Start your answer with exactly one of:
VERDICT: LEGAL
VERDICT: ILLEGAL
VERDICT: INSUFFICIENT_DATA

Then give a concise explanation citing the relevant SRD 5.1 rule. If information required to decide is missing, answer VERDICT: INSUFFICIENT_DATA and list the missing fields.
"""


@dataclass
class BaselineResponse:
    config_name: str
    question: str
    verdict: Optional[VerdictType]
    text: str
    raw_text: str
    num_tokens: int
    hit_max_tokens: bool
    repetition_loop: bool
    loop_detected: bool
    loop_reason: Optional[str]
    llm_calls: int = 1
    latency_s: float = 0.0
    retrieved_chunks: List[Dict] = field(default_factory=list)


class SRDRetriever:
    """Dense embedding retriever over SRD 5.1 text chunks (top-4 for Baseline 2)."""

    def __init__(
        self,
        chunks_path: str | Path | None = None,
        model_id: str = EMBEDDING_MODEL_ID,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        root = Path(__file__).resolve().parent.parent
        self.chunks_path = Path(chunks_path) if chunks_path else root / "data" / "srd_chunks.json"
        self.chunks: List[Dict] = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(model_id)
        texts = [f"{c['section']}: {c['text']}" for c in self.chunks]
        self.embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        q_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        scores = np.dot(self.embeddings, q_emb)
        top_idx = np.argsort(scores)[::-1][:top_k]
        results: List[Dict] = []
        for idx in top_idx:
            item = dict(self.chunks[int(idx)])
            item["score"] = float(scores[int(idx)])
            results.append(item)
        return results


def run_baseline_llm_only(
    client: Qwen3Client,
    question: str,
    greedy: bool = False,
    seed: Optional[int] = None,
    max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
) -> BaselineResponse:
    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": BASELINE1_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    gen: GenerationOutput = client.generate_chat(
        messages=messages,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
    )
    verdict = extract_verdict_from_text(gen.text)
    loop_res = check_loop_details(gen.raw_text, gen.hit_max_tokens)
    return BaselineResponse(
        config_name="baseline_1_llm_only",
        question=question,
        verdict=verdict,
        text=gen.text,
        raw_text=gen.raw_text,
        num_tokens=gen.num_tokens,
        hit_max_tokens=loop_res.hit_max_tokens,
        repetition_loop=loop_res.repetition_loop,
        loop_detected=loop_res.combined_loop,
        loop_reason=loop_res.reason,
        llm_calls=1,
        latency_s=round(time.perf_counter() - t0, 3),
    )


def run_baseline_llm_rag(
    client: Qwen3Client,
    retriever: SRDRetriever,
    question: str,
    greedy: bool = False,
    seed: Optional[int] = None,
    top_k: int = 4,
    max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
) -> BaselineResponse:
    t0 = time.perf_counter()
    chunks = retriever.retrieve(question, top_k=top_k)
    context_blocks = [
        f"[Excerpt {i+1} | {c['section']} (p.{c['page']})]\n{c['text']}"
        for i, c in enumerate(chunks)
    ]
    user_content = (
        "SRD 5.1 Context:\n"
        + "\n\n".join(context_blocks)
        + f"\n\nQuestion:\n{question}"
    )
    messages = [
        {"role": "system", "content": BASELINE2_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    gen: GenerationOutput = client.generate_chat(
        messages=messages,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
    )
    verdict = extract_verdict_from_text(gen.text)
    loop_res = check_loop_details(gen.raw_text, gen.hit_max_tokens)
    return BaselineResponse(
        config_name="baseline_2_llm_rag",
        question=question,
        verdict=verdict,
        text=gen.text,
        raw_text=gen.raw_text,
        num_tokens=gen.num_tokens,
        hit_max_tokens=loop_res.hit_max_tokens,
        repetition_loop=loop_res.repetition_loop,
        loop_detected=loop_res.combined_loop,
        loop_reason=loop_res.reason,
        llm_calls=1,
        latency_s=round(time.perf_counter() - t0, 3),
        retrieved_chunks=chunks,
    )
