from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple


LABELS = ["LEGAL", "ILLEGAL", "INSUFFICIENT_DATA", "EXTRACTION_FAIL_OR_NONE"]


def check_explanation_validity(
    explanation: str,
    verdict: str | None,
    ground_truth_verdict: str,
    required_keywords_any: List[str],
    required_keywords_all: List[str],
    extraction_failed: bool = False,
) -> bool:
    """Check whether the explanation matches the ground-truth verdict and cites the right rule path."""
    if extraction_failed or verdict != ground_truth_verdict:
        return False
    low = (explanation or "").lower()
    if required_keywords_any:
        if not any(kw.lower() in low for kw in required_keywords_any):
            return False
    if required_keywords_all:
        if not all(kw.lower() in low for kw in required_keywords_all):
            return False
    return True


def _bootstrap_case_ci(
    per_case_acc: List[float],
    n_resamples: int = 1000,
    seed: int = 12345,
) -> Tuple[float, float]:
    """95% cluster-bootstrap CI resampling across cases (keeping repeated runs per case together)."""
    if not per_case_acc:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(per_case_acc)
    means: List[float] = []
    for _ in range(n_resamples):
        sample = [per_case_acc[rng.randrange(n)] for _ in range(n)]
        means.append(100.0 * sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return round(lo, 2), round(hi, 2)


def compute_config_metrics(run_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute the 5 proposal metrics + fairness diagnostics (confusion matrix, raw/final loops, budget, CI)."""
    total_sampling_evals = 0
    correct_verdicts = 0
    consistent_cases = 0
    illegal_gt_evals = 0
    rule_violations = 0
    valid_explanations = 0
    abstentions = 0
    extraction_failures = 0

    total_all_runs = 0
    final_combined_loops = 0
    final_rep_loops = 0
    raw_combined_loops = 0
    raw_rep_loops = 0
    raw_truncations = 0
    greedy_final_loops = 0
    greedy_raw_loops = 0

    total_llm_calls = 0
    total_tokens = 0
    total_latency_s = 0.0

    confusion: Dict[str, Dict[str, int]] = {
        gt: {pred: 0 for pred in LABELS}
        for gt in ("LEGAL", "ILLEGAL", "INSUFFICIENT_DATA")
    }

    per_cq: Dict[str, Dict[str, float]] = {}
    per_case_acc: List[float] = []

    for rec in run_records:
        cq = rec["cq"]
        gt = rec["ground_truth_verdict"]
        s_runs = rec["sampling_runs"]
        g_run = rec["greedy_run"]

        cq_bucket = per_cq.setdefault(
            cq,
            {
                "cases": 0,
                "correct": 0,
                "sampling_total": 0,
                "consistent": 0,
                "valid_expl": 0,
                "final_loops": 0,
                "raw_loops": 0,
                "all_runs": 0,
            },
        )
        cq_bucket["cases"] += 1

        # Consistency: identical non-failed verdict across all sampling runs
        verdicts = [
            None if r.get("extraction_failed") else r["verdict"]
            for r in s_runs
        ]
        if len(verdicts) >= 2 and all(v == verdicts[0] and v is not None for v in verdicts):
            consistent_cases += 1
            cq_bucket["consistent"] += 1

        case_correct = 0
        for r in s_runs:
            total_sampling_evals += 1
            cq_bucket["sampling_total"] += 1

            ext_fail = bool(r.get("extraction_failed", False))
            pred_label = "EXTRACTION_FAIL_OR_NONE" if (ext_fail or r["verdict"] is None) else r["verdict"]
            if gt in confusion and pred_label in confusion[gt]:
                confusion[gt][pred_label] += 1

            if ext_fail:
                extraction_failures += 1
            else:
                if r["verdict"] == "INSUFFICIENT_DATA":
                    abstentions += 1
                # Never award verdict accuracy credit to an extraction failure
                if r["verdict"] == gt:
                    correct_verdicts += 1
                    case_correct += 1
                    cq_bucket["correct"] += 1

            if gt == "ILLEGAL":
                illegal_gt_evals += 1
                if not ext_fail and r["verdict"] == "LEGAL":
                    rule_violations += 1

            if not ext_fail and r["explanation_valid"]:
                valid_explanations += 1
                cq_bucket["valid_expl"] += 1

        per_case_acc.append(case_correct / max(len(s_runs), 1))

        # Loop & resource accounting across ALL runs (sampling + greedy), symmetrically for every config
        all_case_runs = list(s_runs) + ([g_run] if g_run else [])
        for idx, r in enumerate(all_case_runs):
            is_greedy = idx == len(s_runs)
            total_all_runs += 1
            cq_bucket["all_runs"] += 1

            f_loop = bool(r.get("final_loop_detected", r.get("loop_detected", False)))
            f_rep = bool(r.get("final_repetition_loop", r.get("repetition_loop", False)))
            r_loop = bool(r.get("raw_loop_detected", r.get("loop_detected", False)))
            r_rep = bool(r.get("raw_repetition_loop", r.get("repetition_loop", False)))
            r_trunc = bool(r.get("raw_hit_max_tokens", r.get("hit_max_tokens", False)))

            if f_loop:
                final_combined_loops += 1
                cq_bucket["final_loops"] += 1
                if is_greedy:
                    greedy_final_loops += 1
            if f_rep:
                final_rep_loops += 1
            if r_loop:
                raw_combined_loops += 1
                cq_bucket["raw_loops"] += 1
                if is_greedy:
                    greedy_raw_loops += 1
            if r_rep:
                raw_rep_loops += 1
            if r_trunc:
                raw_truncations += 1

            total_llm_calls += int(r.get("llm_calls", 1))
            total_tokens += int(
                r.get("total_tokens", r.get("num_tokens", 0) or (r.get("extraction_tokens", 0) + r.get("verbalization_tokens", 0)))
            )
            total_latency_s += float(r.get("latency_s", 0.0))

    n_cases = len(run_records) or 1
    ci_lo, ci_hi = _bootstrap_case_ci(per_case_acc)

    cq_summary = {}
    for cq, b in sorted(per_cq.items()):
        cq_summary[cq] = {
            "accuracy_pct": round(100.0 * b["correct"] / max(b["sampling_total"], 1), 2),
            "consistency_pct": round(100.0 * b["consistent"] / max(b["cases"], 1), 2),
            "explanation_validity_pct": round(100.0 * b["valid_expl"] / max(b["sampling_total"], 1), 2),
            "final_loop_rate_pct": round(100.0 * b["final_loops"] / max(b["all_runs"], 1), 2),
            "raw_loop_rate_pct": round(100.0 * b["raw_loops"] / max(b["all_runs"], 1), 2),
        }

    return {
        "num_cases": len(run_records),
        "verdict_accuracy_pct": round(100.0 * correct_verdicts / max(total_sampling_evals, 1), 2),
        "verdict_accuracy_ci95": [ci_lo, ci_hi],
        "consistency_pct": round(100.0 * consistent_cases / n_cases, 2),
        "rule_violation_rate_pct": round(100.0 * rule_violations / max(illegal_gt_evals, 1), 2),
        "explanation_validity_pct": round(100.0 * valid_explanations / max(total_sampling_evals, 1), 2),
        "abstention_rate_pct": round(100.0 * abstentions / max(total_sampling_evals, 1), 2),
        "extraction_failure_rate_pct": round(100.0 * extraction_failures / max(total_sampling_evals, 1), 2),
        # Symmetrical loop metrics: final delivered output AND raw generation, separated into repetition vs truncation
        "loop_rate_pct": round(100.0 * final_combined_loops / max(total_all_runs, 1), 2),
        "final_repetition_loop_pct": round(100.0 * final_rep_loops / max(total_all_runs, 1), 2),
        "raw_loop_rate_pct": round(100.0 * raw_combined_loops / max(total_all_runs, 1), 2),
        "raw_repetition_loop_pct": round(100.0 * raw_rep_loops / max(total_all_runs, 1), 2),
        "raw_truncation_rate_pct": round(100.0 * raw_truncations / max(total_all_runs, 1), 2),
        "greedy_loop_rate_pct": round(100.0 * greedy_final_loops / n_cases, 2),
        "greedy_raw_loop_rate_pct": round(100.0 * greedy_raw_loops / n_cases, 2),
        # Resource accounting per run (E1)
        "avg_llm_calls": round(total_llm_calls / max(total_all_runs, 1), 2),
        "avg_generated_tokens": round(total_tokens / max(total_all_runs, 1), 1),
        "avg_latency_s": round(total_latency_s / max(total_all_runs, 1), 2),
        "confusion_matrix": confusion,
        "per_cq": cq_summary,
    }
