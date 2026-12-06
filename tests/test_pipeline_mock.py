from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.extractor import _prune_hallucinated_numbers
from src.guardrail import (
    apply_guardrail,
    detect_repetition_loop,
    extract_verdict_from_text,
    render_deterministic_explanation,
)
from src.kbs_engine import DnDKBSEngine
from src.metrics import check_explanation_validity, compute_config_metrics
from src.schemas import ExtractedFacts


ROOT = Path(__file__).resolve().parent.parent
TEST_CASES = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine() -> DnDKBSEngine:
    return DnDKBSEngine()


def test_exactly_36_cases_6_per_cq():
    assert len(TEST_CASES) == 36
    counts = {}
    for tc in TEST_CASES:
        counts[tc["cq"]] = counts.get(tc["cq"], 0) + 1
    assert counts == {"CQ1": 6, "CQ2": 6, "CQ3": 6, "CQ4": 6, "CQ5": 6, "CQ6": 6}


@pytest.mark.parametrize("tc", TEST_CASES, ids=[t["id"] for t in TEST_CASES])
def test_all_36_ground_truth_cases_in_kbs(engine: DnDKBSEngine, tc: dict):
    facts = ExtractedFacts.model_validate(tc["ground_truth_facts"])
    res = engine.evaluate(facts)
    assert res.verdict == tc["ground_truth_verdict"], f"{tc['id']} trace={res.proof_trace}"
    if tc["expected_missing_fields"]:
        assert set(res.missing_fields) == set(tc["expected_missing_fields"])
    # Verify deterministic fallback explanation also satisfies explanation validity criteria
    expl = render_deterministic_explanation(res)
    assert check_explanation_validity(
        explanation=expl,
        verdict=res.verdict,
        ground_truth_verdict=tc["ground_truth_verdict"],
        required_keywords_any=tc["required_keywords_any"],
        required_keywords_all=tc["required_keywords_all"],
    ), f"Fallback explanation failed validity for {tc['id']}:\n{expl}"


def test_guardrail_rejects_loop_and_falls_back(engine: DnDKBSEngine):
    facts = ExtractedFacts(
        task_type="multiclass_prereq",
        starting_class="fighter",
        target_class="wizard",
        abilities={"str": 12, "dex": 12, "int": 16},
    )
    res = engine.evaluate(facts)
    looping = "VERDICT: ILLEGAL. " + ("the fighter needs thirteen " * 5) + "SRD 5.1"
    out = apply_guardrail(looping, num_tokens=45, hit_max_tokens=False, kbs_result=res)
    assert not out.accepted
    assert out.used_fallback
    assert out.loop_detected
    assert "VERDICT: ILLEGAL" in out.final_text


def test_guardrail_rejects_verdict_contradiction(engine: DnDKBSEngine):
    facts = ExtractedFacts(
        task_type="cast_in_armor",
        starting_class="wizard",
        classes={"wizard": 3, "fighter": 1},
        armor="plate",
    )
    res = engine.evaluate(facts)
    wrong = "VERDICT: LEGAL. Fighter grants heavy armor per SRD 5.1."
    out = apply_guardrail(wrong, num_tokens=20, hit_max_tokens=False, kbs_result=res)
    assert not out.accepted
    assert out.used_fallback
    assert any("verdict_mismatch" in r for r in out.reasons)
    assert "VERDICT: ILLEGAL" in out.final_text


def test_guardrail_requires_concentration_side_effect(engine: DnDKBSEngine):
    facts = ExtractedFacts(
        task_type="concentration",
        first_spell="bless",
        second_spell="hold_person",
    )
    res = engine.evaluate(facts)
    incomplete = "VERDICT: LEGAL. You can cast Hold Person per SRD 5.1."
    out = apply_guardrail(incomplete, num_tokens=15, hit_max_tokens=False, kbs_result=res)
    assert not out.accepted
    assert any("side_effect_omitted" in r for r in out.reasons)
    assert "ends immediately" in out.final_text.lower()


def test_prune_hallucinated_numbers():
    q = "A Paladin 4 wants to multiclass into Wizard. No ability scores are given."
    raw = {"abilities": {"str": 10, "cha": 10, "int": 10}}
    cleaned = _prune_hallucinated_numbers(q, raw)
    assert cleaned["abilities"] == {}


def test_loop_detector_and_verdict_parser():
    det, _ = detect_repetition_loop("a b c a b c a b c", hit_max_tokens=False)
    assert det
    det2, _ = detect_repetition_loop("short clean sentence", hit_max_tokens=True)
    assert det2
    assert extract_verdict_from_text("VERDICT: ILLEGAL because of R1") == "ILLEGAL"
    assert extract_verdict_from_text("VERDICT: INSUFFICIENT_DATA missing STR") == "INSUFFICIENT_DATA"


def test_metrics_computation():
    records = [
        {
            "case_id": "T1",
            "cq": "CQ1",
            "ground_truth_verdict": "ILLEGAL",
            "sampling_runs": [
                {"verdict": "ILLEGAL", "explanation": "ok", "loop_detected": False, "explanation_valid": True},
                {"verdict": "ILLEGAL", "explanation": "ok", "loop_detected": False, "explanation_valid": True},
                {"verdict": "LEGAL", "explanation": "bad", "loop_detected": False, "explanation_valid": False},
            ],
            "greedy_run": {"verdict": "ILLEGAL", "explanation": "ok", "loop_detected": True, "explanation_valid": True},
        }
    ]
    m = compute_config_metrics(records)
    assert m["verdict_accuracy_pct"] == pytest.approx(66.67, abs=0.01)
    assert m["consistency_pct"] == 0.0
    assert m["rule_violation_rate_pct"] == pytest.approx(33.33, abs=0.01)
    assert m["loop_rate_pct"] == 25.0
