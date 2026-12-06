"""Batched evaluation runner for Baseline 1 (LLM only), Baseline 2 (LLM + RAG),
Proposed Neuro-Symbolic configs, and Extraction/Guardrail Ablations on D&D 5e SRD 5.1.

Audit-hardened evaluation:
- Identical tightened loop detector on BOTH raw generation and final delivered text for all configs
- Separates consecutive repetition loops from max_new_tokens truncation
- Never awards verdict accuracy credit on Stage 1 extraction failures
- Paired Stage 1 extraction shared across `proposed_llm_only_extractor` and `proposed_hybrid_kbs`
- Reports 3x3 confusion matrices, abstention & extraction-failure rates, 95% cluster-bootstrap CIs,
  paired guardrail on/off repair stats, and resource budget (avg LLM calls, tokens, latency)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tabulate import tabulate

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import (
    BASELINE1_SYSTEM_PROMPT,
    BASELINE2_SYSTEM_PROMPT,
    BASELINE_MAX_NEW_TOKENS,
    EMBEDDING_MODEL_ID,
    SRDRetriever,
)
from src.extractor import (
    EXTRACTION_MAX_NEW_TOKENS,
    EXTRACTOR_SYSTEM_PROMPT,
    _apply_ontology_linker,
    _extract_first_json_object,
    _prune_only_hallucinations,
    extract_facts_regex_only,
)
from src.guardrail import (
    apply_guardrail,
    check_loop_details,
    extract_verdict_from_text,
    render_deterministic_explanation,
)
from src.kbs_engine import DnDKBSEngine
from src.llm_client import DEFAULT_MODEL_ID, GenerationOutput, QWEN3_RECOMMENDED_SAMPLING, Qwen3Client
from src.metrics import check_explanation_validity, compute_config_metrics
from src.schemas import ExtractedFacts, KBSResult
from src.verbalizer import VERBALIZATION_MAX_NEW_TOKENS, VERBALIZER_SYSTEM_PROMPT


SAMPLING_SEEDS = [42, 43, 44]

ALL_CONFIGS = [
    "baseline_1_llm_only",
    "baseline_2_llm_rag",
    "proposed_llm_only_extractor",
    "proposed_hybrid_kbs",
    "ablation_regex_only",
    "ablation_gold_facts",
    "ablation_no_guardrail",
]

CONFIG_LABELS = {
    "baseline_1_llm_only": "Baseline 1: LLM only",
    "baseline_2_llm_rag": "Baseline 2: LLM + RAG",
    "proposed_llm_only_extractor": "Proposed (Pure Qwen3 Extractor + KBS)",
    "proposed_hybrid_kbs": "Proposed (Qwen3 + Ontology Linker + KBS)",
    "ablation_regex_only": "Ablation: Regex Extractor + KBS",
    "ablation_gold_facts": "Ablation: Gold Facts + KBS + Qwen3 Verb.",
    "ablation_no_guardrail": "Ablation: Hybrid + KBS (No Guardrail)",
}


def _build_verbalizer_messages(question: str, kbs_result: KBSResult) -> List[Dict[str, str]]:
    payload = [
        f"Question: {question}",
        f"Verified Verdict: {kbs_result.verdict}",
        f"Missing Fields: {', '.join(kbs_result.missing_fields) if kbs_result.missing_fields else 'None'}",
        f"Side Effects: {', '.join(kbs_result.side_effects) if kbs_result.side_effects else 'None'}",
        "Proof Trace:",
        *[f"- {step}" for step in kbs_result.proof_trace],
        f"SRD Citations: {'; '.join(kbs_result.srd_citations)}",
    ]
    return [
        {"role": "system", "content": VERBALIZER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(payload)},
    ]


def _run_batched_baseline1(
    client: Qwen3Client,
    test_cases: List[Dict[str, Any]],
    greedy: bool,
    seed: Optional[int],
    batch_size: int,
) -> List[Dict[str, Any]]:
    msgs = [
        [
            {"role": "system", "content": BASELINE1_SYSTEM_PROMPT},
            {"role": "user", "content": tc["question"]},
        ]
        for tc in test_cases
    ]
    t0 = time.perf_counter()
    gens = client.generate_chat_batch(
        msgs,
        max_new_tokens=BASELINE_MAX_NEW_TOKENS,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
        batch_size=batch_size,
    )
    avg_lat = round((time.perf_counter() - t0) / max(len(test_cases), 1), 3)

    out: List[Dict[str, Any]] = []
    for tc, gen in zip(test_cases, gens):
        verdict = extract_verdict_from_text(gen.text)
        loop_res = check_loop_details(gen.raw_text, gen.hit_max_tokens)
        valid = check_explanation_validity(
            gen.text,
            verdict,
            tc["ground_truth_verdict"],
            tc["required_keywords_any"],
            tc["required_keywords_all"],
        )
        out.append({
            "verdict": verdict,
            "explanation": gen.text,
            "extraction_failed": False,
            "num_tokens": gen.num_tokens,
            "total_tokens": gen.num_tokens,
            "llm_calls": 1,
            "latency_s": avg_lat,
            "hit_max_tokens": loop_res.hit_max_tokens,
            "raw_hit_max_tokens": loop_res.hit_max_tokens,
            "repetition_loop": loop_res.repetition_loop,
            "raw_repetition_loop": loop_res.repetition_loop,
            "final_repetition_loop": loop_res.repetition_loop,
            "raw_loop_detected": loop_res.combined_loop,
            "final_loop_detected": loop_res.combined_loop,
            "loop_detected": loop_res.combined_loop,
            "loop_reason": loop_res.reason,
            "explanation_valid": valid,
        })
    return out


def _run_batched_baseline2(
    client: Qwen3Client,
    retriever: SRDRetriever,
    test_cases: List[Dict[str, Any]],
    greedy: bool,
    seed: Optional[int],
    batch_size: int,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    all_chunks = [retriever.retrieve(tc["question"], top_k=4) for tc in test_cases]
    msgs = []
    for tc, chunks in zip(test_cases, all_chunks):
        blocks = [
            f"[Excerpt {i+1} | {c['section']} (p.{c['page']})]\n{c['text']}"
            for i, c in enumerate(chunks)
        ]
        user_content = "SRD 5.1 Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion:\n{tc['question']}"
        msgs.append([
            {"role": "system", "content": BASELINE2_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ])

    # RAG prompts are longer (~900 tokens); cap batch size to keep VRAM comfy on 6GB GPUs
    rag_bs = max(1, min(batch_size, 6))
    gens = client.generate_chat_batch(
        msgs,
        max_new_tokens=BASELINE_MAX_NEW_TOKENS,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
        batch_size=rag_bs,
    )
    avg_lat = round((time.perf_counter() - t0) / max(len(test_cases), 1), 3)

    out: List[Dict[str, Any]] = []
    for tc, chunks, gen in zip(test_cases, all_chunks, gens):
        verdict = extract_verdict_from_text(gen.text)
        loop_res = check_loop_details(gen.raw_text, gen.hit_max_tokens)
        valid = check_explanation_validity(
            gen.text,
            verdict,
            tc["ground_truth_verdict"],
            tc["required_keywords_any"],
            tc["required_keywords_all"],
        )
        out.append({
            "verdict": verdict,
            "explanation": gen.text,
            "extraction_failed": False,
            "num_tokens": gen.num_tokens,
            "total_tokens": gen.num_tokens,
            "llm_calls": 1,
            "latency_s": avg_lat,
            "hit_max_tokens": loop_res.hit_max_tokens,
            "raw_hit_max_tokens": loop_res.hit_max_tokens,
            "repetition_loop": loop_res.repetition_loop,
            "raw_repetition_loop": loop_res.repetition_loop,
            "final_repetition_loop": loop_res.repetition_loop,
            "raw_loop_detected": loop_res.combined_loop,
            "final_loop_detected": loop_res.combined_loop,
            "loop_detected": loop_res.combined_loop,
            "loop_reason": loop_res.reason,
            "explanation_valid": valid,
            "retrieved_chunk_ids": [c["id"] for c in chunks],
        })
    return out


def _run_shared_stage1_extraction(
    client: Qwen3Client,
    test_cases: List[Dict[str, Any]],
    greedy: bool,
    seed: Optional[int],
    batch_size: int,
) -> Tuple[List[GenerationOutput], List[int], float]:
    """Run Stage 1 Qwen3-0.6B extraction once per batch (with optional greedy retry for JSON errors)."""
    t0 = time.perf_counter()
    msgs = [
        [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": tc["question"]},
        ]
        for tc in test_cases
    ]
    gens = client.generate_chat_batch(
        msgs,
        max_new_tokens=EXTRACTION_MAX_NEW_TOKENS,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
        batch_size=batch_size,
    )
    calls = [1] * len(test_cases)

    # Single deterministic retry for malformed JSON during sampling
    if not greedy:
        retry_indices = [i for i, g in enumerate(gens) if _extract_first_json_object(g.text) is None]
        if retry_indices:
            retry_msgs = [msgs[i] for i in retry_indices]
            retry_gens = client.generate_chat_batch(
                retry_msgs,
                max_new_tokens=EXTRACTION_MAX_NEW_TOKENS,
                greedy=True,
                seed=None,
                enable_thinking=False,
                batch_size=batch_size,
            )
            for idx, rg in zip(retry_indices, retry_gens):
                prev = gens[idx]
                calls[idx] += 1
                # Combine token count & preserve worst-case loop flag from initial attempt
                gens[idx] = GenerationOutput(
                    text=rg.text,
                    raw_text=rg.raw_text,
                    num_tokens=prev.num_tokens + rg.num_tokens,
                    hit_max_tokens=prev.hit_max_tokens or rg.hit_max_tokens,
                    prompt_tokens=prev.prompt_tokens,
                    decoding_config=rg.decoding_config,
                )

    avg_ext_lat = (time.perf_counter() - t0) / max(len(test_cases), 1)
    return gens, calls, avg_ext_lat


def _run_batched_pipeline_config(
    client: Qwen3Client,
    kbs: DnDKBSEngine,
    test_cases: List[Dict[str, Any]],
    cfg_name: str,
    greedy: bool,
    seed: Optional[int],
    batch_size: int,
    shared_ext: Optional[Tuple[List[GenerationOutput], List[int], float]] = None,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    uses_llm_ext = cfg_name in ("proposed_llm_only_extractor", "proposed_hybrid_kbs", "ablation_no_guardrail")
    guard_on = cfg_name != "ablation_no_guardrail"

    if uses_llm_ext:
        assert shared_ext is not None
        ext_gens, ext_calls, avg_ext_lat = shared_ext
    else:
        ext_gens = [GenerationOutput(text="", raw_text="", num_tokens=0, hit_max_tokens=False, prompt_tokens=0)] * len(test_cases)
        ext_calls = [0] * len(test_cases)
        avg_ext_lat = 0.0

    # Stage 1 parse + Stage 2 Prolog KBS
    parsed_facts: List[Optional[ExtractedFacts]] = []
    ext_errors: List[Optional[str]] = []
    ext_audits: List[Dict[str, Any]] = []
    kbs_results: List[Optional[KBSResult]] = []

    for tc, gen in zip(test_cases, ext_gens):
        q = tc["question"]
        if cfg_name == "ablation_gold_facts":
            facts = ExtractedFacts.model_validate(tc["ground_truth_facts"])
            err, audit = None, {"mode": "gold_facts", "fills": [], "disagreements": []}
        elif cfg_name == "ablation_regex_only":
            facts, audit, err = extract_facts_regex_only(q)
            audit["mode"] = "regex_only"
        else:
            raw_obj = _extract_first_json_object(gen.text)
            if raw_obj is None:
                facts, err, audit = None, "json_parse_error", {"fills": [], "disagreements": []}
            else:
                if cfg_name == "proposed_llm_only_extractor":
                    cleaned = _prune_only_hallucinations(q, dict(raw_obj))
                    audit = {"mode": "llm_only", "fills": [], "disagreements": []}
                else:
                    cleaned, audit = _apply_ontology_linker(q, raw_obj, allow_override_task=False)
                    audit["mode"] = "hybrid"
                try:
                    facts = ExtractedFacts.model_validate(cleaned)
                    err = None
                except Exception as exc:
                    facts, err = None, f"schema_validation_error:{exc}"

        parsed_facts.append(facts)
        ext_errors.append(err)
        ext_audits.append(audit)
        kbs_results.append(kbs.evaluate(facts) if facts is not None else None)

    # Stage 3 Batched Verbalization for all successfully extracted cases
    verb_indices = [i for i, kr in enumerate(kbs_results) if kr is not None]
    verb_msgs = [_build_verbalizer_messages(test_cases[i]["question"], kbs_results[i]) for i in verb_indices]  # type: ignore[arg-type]
    t_v = time.perf_counter()
    verb_gens_list = client.generate_chat_batch(
        verb_msgs,
        max_new_tokens=VERBALIZATION_MAX_NEW_TOKENS,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
        batch_size=batch_size,
    )
    avg_verb_lat = (time.perf_counter() - t_v) / max(len(verb_indices), 1)
    verb_map = {idx: vg for idx, vg in zip(verb_indices, verb_gens_list)}
    avg_total_lat = round(avg_ext_lat + avg_verb_lat + (time.perf_counter() - t0 - (avg_verb_lat * len(verb_indices))) / max(len(test_cases), 1), 3)

    # Stage 4 Guardrail + Packaging
    out: List[Dict[str, Any]] = []
    for i, tc in enumerate(test_cases):
        ext_gen = ext_gens[i]
        ext_loop = check_loop_details(ext_gen.raw_text, ext_gen.hit_max_tokens)
        kr = kbs_results[i]

        if kr is None:
            fb_facts = ExtractedFacts(task_type="multiclass_prereq")
            fb_kbs = KBSResult(
                verdict="INSUFFICIENT_DATA",
                missing_fields=["structured_facts"],
                proof_trace=[f"Stage 1 extraction failed ({ext_errors[i]}); cannot safely deduce verdict."],
                srd_citations=["SRD 5.1"],
                rules_fired=[],
                extracted_facts=fb_facts,
            )
            final_text = render_deterministic_explanation(fb_kbs)
            final_loop = check_loop_details(final_text, hit_max_tokens=False)
            out.append({
                "verdict": "INSUFFICIENT_DATA",
                "explanation": final_text,
                "extraction_failed": True,
                "used_fallback": True,
                "guardrail_reasons": [f"extraction_failed:{ext_errors[i]}"],
                "extraction_tokens": ext_gen.num_tokens,
                "verbalization_tokens": 0,
                "total_tokens": ext_gen.num_tokens,
                "llm_calls": ext_calls[i],
                "latency_s": round(avg_ext_lat, 3),
                "raw_extraction_text": ext_gen.text,
                "raw_verbalization_text": "",
                "extracted_facts": fb_facts.model_dump(),
                "extraction_audit": ext_audits[i],
                "proof_trace": fb_kbs.proof_trace,
                "srd_citations": fb_kbs.srd_citations,
                "raw_loop_detected": ext_loop.combined_loop,
                "raw_repetition_loop": ext_loop.repetition_loop,
                "raw_hit_max_tokens": ext_loop.hit_max_tokens,
                "final_loop_detected": final_loop.combined_loop,
                "final_repetition_loop": final_loop.repetition_loop,
                "loop_detected": final_loop.combined_loop,
                "explanation_valid": False,
            })
            continue

        vg = verb_map[i]
        verb_loop = check_loop_details(vg.raw_text, vg.hit_max_tokens)
        raw_rep = ext_loop.repetition_loop or verb_loop.repetition_loop
        raw_hit = ext_loop.hit_max_tokens or verb_loop.hit_max_tokens

        if guard_on:
            guard = apply_guardrail(
                verbalized_text=vg.text,
                num_tokens=vg.num_tokens,
                hit_max_tokens=vg.hit_max_tokens,
                kbs_result=kr,
            )
            final_text = guard.final_text
            final_verdict = kr.verdict
            used_fallback = guard.used_fallback
            guard_reasons = guard.reasons
            final_loop = check_loop_details(
                final_text,
                hit_max_tokens=False if used_fallback else vg.hit_max_tokens,
            )
        else:
            final_text = vg.text
            final_verdict = extract_verdict_from_text(final_text) or kr.verdict
            used_fallback = False
            guard_reasons = []
            final_loop = verb_loop

        valid = check_explanation_validity(
            final_text,
            final_verdict,
            tc["ground_truth_verdict"],
            tc["required_keywords_any"],
            tc["required_keywords_all"],
            extraction_failed=False,
        )
        out.append({
            "verdict": final_verdict,
            "explanation": final_text,
            "extraction_failed": False,
            "used_fallback": used_fallback,
            "guardrail_reasons": guard_reasons,
            "extraction_tokens": ext_gen.num_tokens,
            "verbalization_tokens": vg.num_tokens,
            "total_tokens": ext_gen.num_tokens + vg.num_tokens,
            "llm_calls": ext_calls[i] + 1,
            "latency_s": avg_total_lat,
            "raw_extraction_text": ext_gen.text,
            "raw_verbalization_text": vg.text,
            "extracted_facts": kr.extracted_facts.model_dump(),
            "extraction_audit": ext_audits[i],
            "proof_trace": kr.proof_trace,
            "srd_citations": kr.srd_citations,
            "raw_loop_detected": raw_rep or raw_hit,
            "raw_repetition_loop": raw_rep,
            "raw_hit_max_tokens": raw_hit,
            "final_loop_detected": final_loop.combined_loop,
            "final_repetition_loop": final_loop.repetition_loop,
            "loop_detected": final_loop.combined_loop,
            "explanation_valid": valid,
        })

    return out


def build_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        f"# Evaluation Results — {summary['config']['dataset_name']}",
        "",
        f"- **Timestamp**: `{summary['timestamp']}`",
        f"- **Model**: `{summary['config']['model_id']}` on `{summary['config']['device']}` (`{summary['config']['dtype']}`)",
        f"- **Dataset**: `{summary['config']['cases_path']}` ({summary['config']['num_cases']} cases × {len(summary['config']['sampling_seeds'])} sampling + 1 greedy)",
        "",
        "## 1. Overall Metrics Comparison",
        "",
    ]

    headers = [
        "Configuration",
        "Acc % (95% CI)",
        "Consist %",
        "Rule Viol %",
        "Expl Valid %",
        "Final Loop % (Rep)",
        "Raw Loop % (Rep / Trunc)",
        "Abstain %",
        "Ext Fail %",
    ]
    rows = []
    for key in ALL_CONFIGS:
        if key not in summary["metrics"]:
            continue
        m = summary["metrics"][key]
        ci = m["verdict_accuracy_ci95"]
        rows.append([
            CONFIG_LABELS.get(key, key),
            f"{m['verdict_accuracy_pct']} [{ci[0]}, {ci[1]}]",
            m["consistency_pct"],
            m["rule_violation_rate_pct"],
            m["explanation_validity_pct"],
            f"{m['loop_rate_pct']} ({m['final_repetition_loop_pct']})",
            f"{m['raw_loop_rate_pct']} ({m['raw_repetition_loop_pct']} / {m['raw_truncation_rate_pct']})",
            m["abstention_rate_pct"],
            m["extraction_failure_rate_pct"],
        ])
    lines.append(tabulate(rows, headers=headers, tablefmt="github"))
    lines.append("")

    lines.append("## 2. Resource Budget & Cost per Run")
    lines.append("")
    cost_headers = ["Configuration", "Avg LLM Calls", "Avg Generated Tokens", "Avg Latency (s)"]
    cost_rows = []
    for key in ALL_CONFIGS:
        if key not in summary["metrics"]:
            continue
        m = summary["metrics"][key]
        cost_rows.append([
            CONFIG_LABELS.get(key, key),
            m["avg_llm_calls"],
            m["avg_generated_tokens"],
            m["avg_latency_s"],
        ])
    lines.append(tabulate(cost_rows, headers=cost_headers, tablefmt="github"))
    lines.append("")

    lines.append("## 3. Per-CQ Accuracy (%) Breakdown")
    lines.append("")
    present_keys = [k for k in ALL_CONFIGS if k in summary["metrics"]]
    cq_headers = ["CQ"] + [CONFIG_LABELS.get(k, k) for k in present_keys]
    cq_rows = []
    for cq in ["CQ1", "CQ2", "CQ3", "CQ4", "CQ5", "CQ6"]:
        r = [cq]
        for key in present_keys:
            val = summary["metrics"][key].get("per_cq", {}).get(cq, {}).get("accuracy_pct", "-")
            r.append(val)
        cq_rows.append(r)
    lines.append(tabulate(cq_rows, headers=cq_headers, tablefmt="github"))
    lines.append("")

    lines.append("## 4. Confusion Matrices (Sampling Runs: Ground Truth Rows × Predicted Cols)")
    lines.append("")
    for key in present_keys:
        cm = summary["metrics"][key]["confusion_matrix"]
        lines.append(f"### {CONFIG_LABELS.get(key, key)}")
        cm_rows = []
        for gt in ("LEGAL", "ILLEGAL", "INSUFFICIENT_DATA"):
            cm_rows.append([
                gt,
                cm[gt]["LEGAL"],
                cm[gt]["ILLEGAL"],
                cm[gt]["INSUFFICIENT_DATA"],
                cm[gt]["EXTRACTION_FAIL_OR_NONE"],
            ])
        lines.append(tabulate(cm_rows, headers=["GT \\ Pred", "LEGAL", "ILLEGAL", "INSUFFICIENT_DATA", "FAIL/NONE"], tablefmt="github"))
        lines.append("")

    if summary.get("pipeline_diagnostics"):
        lines.append("## 5. Pipeline Diagnostics (Guardrail On vs Off & Ontology Linker)")
        lines.append("")
        d_headers = [
            "Configuration",
            "Guardrail Fallback %",
            "Task-Type Match %",
            "Avg Linker Fills",
            "Raw Verb Acc % (No Guard)",
            "Raw Verb Expl % -> Guarded Expl %",
        ]
        d_rows = []
        for key, d in summary["pipeline_diagnostics"].items():
            d_rows.append([
                CONFIG_LABELS.get(key, key),
                d["fallback_rate_pct"],
                d["task_type_match_pct"],
                d["avg_linker_fills"],
                d.get("raw_verbalizer_verdict_acc_pct", "-"),
                f"{d.get('raw_verbalizer_expl_valid_pct', '-')} -> {d.get('guarded_expl_valid_pct', '-')}",
            ])
        lines.append(tabulate(d_rows, headers=d_headers, tablefmt="github"))
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batched RSBP Final Project evaluation benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model ID")
    parser.add_argument("--cases", default=str(ROOT / "tests" / "test_cases.json"))
    parser.add_argument("--dataset-name", default="Main 36-Case Benchmark")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of test cases (0 = all)")
    parser.add_argument("--cq", default="", help="Filter to a single CQ (e.g. CQ1)")
    parser.add_argument("--num-sampling", type=int, default=3, help="Number of sampling runs (default 3)")
    parser.add_argument("--batch-size", type=int, default=12, help="GPU batch size for Qwen3-0.6B")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "baseline_1_llm_only",
            "baseline_2_llm_rag",
            "proposed_llm_only_extractor",
            "proposed_hybrid_kbs",
        ],
        choices=ALL_CONFIGS,
    )
    parser.add_argument("--output-dir", default=str(ROOT / "results"))
    parser.add_argument("--prefix", default="", help="Optional filename prefix (e.g. 'holdout_')")
    args = parser.parse_args()

    test_cases: List[Dict[str, Any]] = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.cq:
        test_cases = [tc for tc in test_cases if tc["cq"].upper() == args.cq.upper()]
    if args.limit > 0:
        test_cases = test_cases[: args.limit]

    seeds = SAMPLING_SEEDS[: args.num_sampling]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model {args.model}...", flush=True)
    t0 = time.time()
    client = Qwen3Client(model_id=args.model)
    print(f"Model loaded on {client.device} ({client.dtype}) in {time.time() - t0:.1f}s", flush=True)

    retriever = None
    if "baseline_2_llm_rag" in args.configs:
        print("Loading SRD 5.1 RAG retriever...", flush=True)
        retriever = SRDRetriever()

    kbs = None
    if any(c not in ("baseline_1_llm_only", "baseline_2_llm_rag") for c in args.configs):
        print("Loading RDF/OWL + SWI-Prolog KBS engine...", flush=True)
        kbs = DnDKBSEngine()

    # Initialize per-case storage
    detailed: Dict[str, List[Dict[str, Any]]] = {
        cfg: [
            {
                "case_id": tc["id"],
                "cq": tc["cq"],
                "question": tc["question"],
                "ground_truth_verdict": tc["ground_truth_verdict"],
                "ground_truth_facts": tc["ground_truth_facts"],
                "sampling_runs": [],
                "greedy_run": None,
            }
            for tc in test_cases
        ]
        for cfg in args.configs
    }

    run_specs: List[Tuple[str, bool, Optional[int]]] = [
        (f"sampling_seed_{s}", False, s) for s in seeds
    ] + [("greedy", True, None)]

    needs_shared_ext = any(
        c in ("proposed_llm_only_extractor", "proposed_hybrid_kbs", "ablation_no_guardrail")
        for c in args.configs
    )

    for label, greedy, seed in run_specs:
        r_t0 = time.time()
        print(f"\n=== Pass: {label} ({len(test_cases)} cases, bs={args.batch_size}) ===", flush=True)

        shared_ext = None
        if needs_shared_ext:
            shared_ext = _run_shared_stage1_extraction(client, test_cases, greedy=greedy, seed=seed, batch_size=args.batch_size)
            print(f"  Shared Stage 1 extraction done in {time.time() - r_t0:.1f}s", flush=True)

        for cfg_name in args.configs:
            c_t0 = time.time()
            if cfg_name == "baseline_1_llm_only":
                batch_res = _run_batched_baseline1(client, test_cases, greedy=greedy, seed=seed, batch_size=args.batch_size)
            elif cfg_name == "baseline_2_llm_rag":
                assert retriever is not None
                batch_res = _run_batched_baseline2(client, retriever, test_cases, greedy=greedy, seed=seed, batch_size=args.batch_size)
            else:
                assert kbs is not None
                batch_res = _run_batched_pipeline_config(
                    client, kbs, test_cases, cfg_name, greedy=greedy, seed=seed, batch_size=args.batch_size, shared_ext=shared_ext
                )

            for i, res_item in enumerate(batch_res):
                if greedy:
                    detailed[cfg_name][i]["greedy_run"] = res_item
                else:
                    detailed[cfg_name][i]["sampling_runs"].append(res_item)

            print(f"  {cfg_name}: done in {time.time() - c_t0:.1f}s", flush=True)

    metrics = {cfg: compute_config_metrics(recs) for cfg, recs in detailed.items()}

    pipeline_diagnostics: Dict[str, Dict[str, Any]] = {}
    for cfg_name, recs in detailed.items():
        if cfg_name in ("baseline_1_llm_only", "baseline_2_llm_rag"):
            continue
        total_r = 0
        fallbacks = 0
        task_matches = 0
        total_fills = 0
        raw_verb_verdict_match = 0
        raw_verb_expl_valid = 0
        guarded_expl_valid = 0
        for rec in recs:
            gt_task = rec["ground_truth_facts"]["task_type"]
            gt_v = rec["ground_truth_verdict"]
            tc_match = next((t for t in test_cases if t["id"] == rec["case_id"]), None)
            for r in rec["sampling_runs"] + [rec["greedy_run"]]:
                total_r += 1
                if r.get("used_fallback"):
                    fallbacks += 1
                if not r.get("extraction_failed") and r.get("extracted_facts", {}).get("task_type") == gt_task:
                    task_matches += 1
                total_fills += len((r.get("extraction_audit") or {}).get("fills", []))
                raw_v_text = r.get("raw_verbalization_text", "")
                raw_v_verdict = extract_verdict_from_text(raw_v_text)
                if not r.get("extraction_failed") and raw_v_verdict == gt_v:
                    raw_verb_verdict_match += 1
                if tc_match and check_explanation_validity(
                    raw_v_text,
                    raw_v_verdict,
                    gt_v,
                    tc_match["required_keywords_any"],
                    tc_match["required_keywords_all"],
                    extraction_failed=bool(r.get("extraction_failed")),
                ):
                    raw_verb_expl_valid += 1
                if r.get("explanation_valid"):
                    guarded_expl_valid += 1
        pipeline_diagnostics[cfg_name] = {
            "fallback_rate_pct": round(100.0 * fallbacks / max(total_r, 1), 2),
            "task_type_match_pct": round(100.0 * task_matches / max(total_r, 1), 2),
            "avg_linker_fills": round(total_fills / max(total_r, 1), 2),
            "raw_verbalizer_verdict_acc_pct": round(100.0 * raw_verb_verdict_match / max(total_r, 1), 2),
            "raw_verbalizer_expl_valid_pct": round(100.0 * raw_verb_expl_valid / max(total_r, 1), 2),
            "guarded_expl_valid_pct": round(100.0 * guarded_expl_valid / max(total_r, 1), 2),
        }

    summary: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "dataset_name": args.dataset_name,
            "cases_path": str(Path(args.cases).name),
            "model_id": args.model,
            "device": client.device,
            "dtype": str(client.dtype),
            "batch_size": args.batch_size,
            "num_cases": len(test_cases),
            "sampling_seeds": seeds,
            "sampling_params": QWEN3_RECOMMENDED_SAMPLING,
            "baseline_max_new_tokens": BASELINE_MAX_NEW_TOKENS,
            "extraction_max_new_tokens": EXTRACTION_MAX_NEW_TOKENS,
            "verbalization_max_new_tokens": VERBALIZATION_MAX_NEW_TOKENS,
            "embedding_model_id": EMBEDDING_MODEL_ID,
        },
        "prompts": {
            "baseline_1_system": BASELINE1_SYSTEM_PROMPT,
            "baseline_2_system": BASELINE2_SYSTEM_PROMPT,
            "extractor_system": EXTRACTOR_SYSTEM_PROMPT,
            "verbalizer_system": VERBALIZER_SYSTEM_PROMPT,
        },
        "metrics": metrics,
        "pipeline_diagnostics": pipeline_diagnostics,
    }

    p = args.prefix
    (out_dir / f"{p}summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{p}runs_detailed.json").write_text(json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf-8")

    md = build_markdown_report(summary)
    (out_dir / f"{p}summary.md").write_text(md, encoding="utf-8")

    print("\n" + md, flush=True)
    print(f"Artifacts saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
