from __future__ import annotations

import time
from typing import Optional

from .extractor import ExtractionMode, extract_facts_with_llm
from .guardrail import (
    apply_guardrail,
    check_loop_details,
    extract_verdict_from_text,
    render_deterministic_explanation,
)
from .kbs_engine import DnDKBSEngine
from .llm_client import Qwen3Client
from .schemas import ExtractedFacts, KBSResult, PipelineResponse
from .verbalizer import verbalize_proof_trace


class NeuroSymbolicPipeline:
    """Proposed 4-stage pipeline with transparent ablation toggles:
    1. Extraction (Qwen3-0.6B -> JSON, <=192 tokens; mode='llm_only'|'hybrid'|'regex_only')
    2. Symbolic Inference (RDF/OWL + SWI-Prolog R1-R7)
    3. Verbalization (Qwen3-0.6B -> short explanation, <=200 tokens)
    4. Symbolic Guardrail (negation-aware loop/verdict/side-effect/citation check + deterministic fallback)
    """

    def __init__(
        self,
        llm_client: Qwen3Client,
        kbs_engine: Optional[DnDKBSEngine] = None,
        extraction_mode: ExtractionMode = "hybrid",
        use_guardrail: bool = True,
        allow_extraction_retry: bool = True,
    ) -> None:
        self.llm = llm_client
        self.kbs = kbs_engine or DnDKBSEngine()
        self.extraction_mode = extraction_mode
        self.use_guardrail = use_guardrail
        self.allow_extraction_retry = allow_extraction_retry

    def run(
        self,
        question: str,
        greedy: bool = False,
        seed: Optional[int] = None,
        override_facts: Optional[ExtractedFacts] = None,
        extraction_mode: Optional[ExtractionMode] = None,
        use_guardrail: Optional[bool] = None,
    ) -> PipelineResponse:
        t0 = time.perf_counter()
        mode = extraction_mode or self.extraction_mode
        guard_on = self.use_guardrail if use_guardrail is None else use_guardrail

        raw_ext_text = ""
        ext_tokens = 0
        llm_calls = 0
        raw_rep_loop = False
        raw_hit_max = False
        ext_audit: dict = {}

        # Stage 1: Extraction
        if override_facts is not None:
            facts: Optional[ExtractedFacts] = override_facts
            ext_err: Optional[str] = None
            ext_audit = {"mode": "gold_facts"}
        else:
            facts, ext_gen, ext_err, ext_audit = extract_facts_with_llm(
                self.llm, question, greedy=greedy, seed=seed, mode=mode
            )
            if mode != "regex_only":
                llm_calls += 1
            raw_ext_text = ext_gen.text
            ext_tokens = ext_gen.num_tokens
            ext_loop_res = check_loop_details(ext_gen.raw_text, ext_gen.hit_max_tokens)
            raw_rep_loop = raw_rep_loop or ext_loop_res.repetition_loop
            raw_hit_max = raw_hit_max or ext_loop_res.hit_max_tokens

            # Optional single deterministic retry on JSON syntax failure during sampling
            if facts is None and not greedy and self.allow_extraction_retry and mode != "regex_only":
                facts, retry_gen, ext_err, ext_audit = extract_facts_with_llm(
                    self.llm, question, greedy=True, seed=seed, mode=mode
                )
                llm_calls += 1
                raw_ext_text = retry_gen.text
                ext_tokens += retry_gen.num_tokens
                retry_loop = check_loop_details(retry_gen.raw_text, retry_gen.hit_max_tokens)
                raw_rep_loop = raw_rep_loop or retry_loop.repetition_loop
                raw_hit_max = raw_hit_max or retry_loop.hit_max_tokens

        if facts is None:
            fallback_facts = ExtractedFacts(task_type="multiclass_prereq")
            fallback_kbs = KBSResult(
                verdict="INSUFFICIENT_DATA",
                missing_fields=["structured_facts"],
                proof_trace=[f"Stage 1 extraction failed ({ext_err}); cannot safely deduce verdict."],
                srd_citations=["SRD 5.1"],
                rules_fired=[],
                extracted_facts=fallback_facts,
            )
            final_text = render_deterministic_explanation(fallback_kbs)
            final_loop = check_loop_details(final_text, hit_max_tokens=False)
            return PipelineResponse(
                question=question,
                verdict="INSUFFICIENT_DATA",
                explanation=final_text,
                used_fallback=True,
                extraction_failed=True,
                guardrail_reasons=[f"extraction_failed:{ext_err}"],
                kbs_result=fallback_kbs,
                raw_extraction_text=raw_ext_text,
                extraction_tokens=ext_tokens,
                llm_calls=llm_calls,
                latency_s=round(time.perf_counter() - t0, 3),
                raw_loop_detected=raw_rep_loop or raw_hit_max,
                raw_repetition_loop=raw_rep_loop,
                raw_hit_max_tokens=raw_hit_max,
                final_loop_detected=final_loop.combined_loop,
                final_repetition_loop=final_loop.repetition_loop,
                loop_detected=final_loop.combined_loop,
                extraction_audit=ext_audit,
            )

        # Stage 2: Symbolic Inference (RDF/OWL + SWI-Prolog R1-R7)
        kbs_result = self.kbs.evaluate(facts)

        # Stage 3: Verbalization (Qwen3-0.6B)
        verb_gen = verbalize_proof_trace(
            self.llm, question, kbs_result, greedy=greedy, seed=seed
        )
        llm_calls += 1
        verb_loop = check_loop_details(verb_gen.raw_text, verb_gen.hit_max_tokens)
        raw_rep_loop = raw_rep_loop or verb_loop.repetition_loop
        raw_hit_max = raw_hit_max or verb_loop.hit_max_tokens

        # Stage 4: Symbolic Guardrail (can be toggled off for guardrail ablation)
        if guard_on:
            guard = apply_guardrail(
                verbalized_text=verb_gen.text,
                num_tokens=verb_gen.num_tokens,
                hit_max_tokens=verb_gen.hit_max_tokens,
                kbs_result=kbs_result,
            )
            final_text = guard.final_text
            final_verdict = kbs_result.verdict
            used_fallback = guard.used_fallback
            guard_reasons = guard.reasons
            # Measure final delivered text with the EXACT same loop detector used for baselines!
            final_loop = check_loop_details(
                final_text,
                hit_max_tokens=False if used_fallback else verb_gen.hit_max_tokens,
            )
        else:
            final_text = verb_gen.text
            final_verdict = extract_verdict_from_text(final_text) or kbs_result.verdict
            used_fallback = False
            guard_reasons = []
            final_loop = verb_loop

        return PipelineResponse(
            question=question,
            verdict=final_verdict,
            explanation=final_text,
            used_fallback=used_fallback,
            extraction_failed=False,
            guardrail_reasons=guard_reasons,
            kbs_result=kbs_result,
            raw_extraction_text=raw_ext_text,
            raw_verbalization_text=verb_gen.text,
            extraction_tokens=ext_tokens,
            verbalization_tokens=verb_gen.num_tokens,
            llm_calls=llm_calls,
            latency_s=round(time.perf_counter() - t0, 3),
            raw_loop_detected=raw_rep_loop or raw_hit_max,
            raw_repetition_loop=raw_rep_loop,
            raw_hit_max_tokens=raw_hit_max,
            final_loop_detected=final_loop.combined_loop,
            final_repetition_loop=final_loop.repetition_loop,
            loop_detected=final_loop.combined_loop,
            extraction_audit=ext_audit,
        )
