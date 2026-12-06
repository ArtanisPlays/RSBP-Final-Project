"""Regression tests covering every High and Medium finding from the Claude + Codex audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.extractor import _apply_ontology_linker, _prune_only_hallucinations, extract_facts_regex_only
from src.guardrail import (
    apply_guardrail,
    check_loop_details,
    extract_verdict_from_text,
    render_deterministic_explanation,
)
from src.kbs_engine import DnDKBSEngine
from src.metrics import check_explanation_validity, compute_config_metrics
from src.schemas import ExtractedFacts


ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_CASES = json.loads((ROOT / "tests" / "holdout_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine() -> DnDKBSEngine:
    return DnDKBSEngine()


# --- M1: R5 action economy (reaction + reaction must be ILLEGAL) ---


def test_m1_two_reactions_same_turn_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="bonus_action_spell",
            first_spell="counterspell",
            second_spell="shield_spell",
            same_turn=True,
        )
    )
    assert r.verdict == "ILLEGAL"
    assert any("one reaction" in step.lower() for step in r.proof_trace)


def test_m1_action_plus_reaction_same_turn_legal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="bonus_action_spell",
            first_spell="fireball",
            second_spell="counterspell",
            same_turn=True,
        )
    )
    assert r.verdict == "LEGAL"


# --- M2: same_turn defaults to None and yields INSUFFICIENT_DATA ---


def test_m2_same_turn_missing_returns_insufficient_data(engine: DnDKBSEngine):
    facts = ExtractedFacts(
        task_type="bonus_action_spell",
        first_spell="misty_step",
        second_spell="fireball",
    )
    assert facts.same_turn is None
    r = engine.evaluate(facts)
    assert r.verdict == "INSUFFICIENT_DATA"
    assert "same_turn" in r.missing_fields


# --- M3: R4 single-class half-caster uses single-class progression, not multiclass slot table ---


def test_m3_single_class_paladin5_slot_progression(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="learn_or_prepare_spell",
            classes={"paladin": 5, "fighter": 1},
            spell="lesser_restoration",
        )
    )
    assert r.verdict == "LEGAL"
    trace_joined = " ".join(r.proof_trace).lower()
    assert "single spellcasting class paladin" in trace_joined
    assert "highest spell slot level: 2" in trace_joined


# --- M4: R7 Extra Attack Kleene 3-valued lower/upper bounds ---


def test_m4_extra_attack_fighter11_unknown_paladin_legal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="extra_attack",
            classes={"fighter": 11, "paladin": None},
            claimed_attacks=3,
        )
    )
    assert r.verdict == "LEGAL"


def test_m4_extra_attack_barbarian_paladin_unknown_levels_3_attacks_illegal(engine: DnDKBSEngine):
    # Neither Barbarian nor Paladin can EVER grant > 2 attacks
    r = engine.evaluate(
        ExtractedFacts(
            task_type="extra_attack",
            classes={"barbarian": None, "paladin": None},
            claimed_attacks=3,
        )
    )
    assert r.verdict == "ILLEGAL"


def test_m4_extra_attack_fighter_unknown_barbarian5_3_attacks_insufficient_data(engine: DnDKBSEngine):
    # Fighter could be level 11+ (upper bound 4), while known lower bound is 2 -> INSUFFICIENT_DATA
    r = engine.evaluate(
        ExtractedFacts(
            task_type="extra_attack",
            classes={"fighter": None, "barbarian": 5},
            claimed_attacks=3,
        )
    )
    assert r.verdict == "INSUFFICIENT_DATA"
    assert "class_level" in r.missing_fields


# --- M5: R1 already-owned target class & ontology-driven forbidsMetalArmor ---


def test_m5_r1_already_has_target_class_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="multiclass_prereq",
            classes={"wizard": 3},
            target_class="wizard",
            abilities={"int": 16},
        )
    )
    assert r.verdict == "ILLEGAL"
    assert any("already has class wizard" in s.lower() for s in r.proof_trace)


# --- H2: Non-destructive extractor preserves valid LLM levels, handles 'casts' and 'Shield' ---


def test_h2_preserve_llm_class_levels_for_paraphrases():
    q1 = "Can a level 11 fighter make 3 attacks with the Attack action?"
    pruned1 = _prune_only_hallucinations(q1, {"task_type": "extra_attack", "classes": {"fighter": 11}, "claimed_attacks": 3})
    assert pruned1["classes"]["fighter"] == 11

    q2 = "A 5th-level wizard wants to learn Fireball."
    pruned2 = _prune_only_hallucinations(q2, {"task_type": "learn_or_prepare_spell", "classes": {"wizard": 5}, "spell": "fireball"})
    assert pruned2["classes"]["wizard"] == 5


def test_h2_casts_shield_in_plate_routes_to_cast_in_armor_illegal(engine: DnDKBSEngine):
    q = "A wizard with Strength 8 wears plate armor and casts Shield. Legal?"
    facts, _, err = extract_facts_regex_only(q)
    assert err is None and facts is not None
    assert facts.task_type == "cast_in_armor"
    assert facts.armor == "plate"
    assert engine.evaluate(facts).verdict == "ILLEGAL"


def test_h2_healing_word_and_shield_same_turn_routes_to_bonus_action_spell(engine: DnDKBSEngine):
    q = "Can I cast Healing Word and Shield on the same turn?"
    facts, _, err = extract_facts_regex_only(q)
    assert err is None and facts is not None
    assert facts.task_type == "bonus_action_spell"
    assert facts.armor is None
    assert facts.first_spell == "healing_word"
    assert facts.second_spell == "shield_spell"
    assert engine.evaluate(facts).verdict == "ILLEGAL"


# --- H3: Tightened consecutive loop detector avoids false positives on normal answers ---


def test_h3_loop_detector_no_false_positive_on_recurring_domain_terms():
    normal = (
        "VERDICT: ILLEGAL. A Cleric 4 / Wizard 1 has a level 3 spell slot, "
        "but preparing a level 3 spell requires Wizard level 5. "
        "Therefore the level 3 spell Fireball cannot be learned under SRD 5.1."
    )
    res = check_loop_details(normal, hit_max_tokens=False)
    assert not res.repetition_loop
    assert not res.combined_loop

    runaway = "VERDICT: ILLEGAL. The rule says you cannot " + ("cast a spell in armor " * 3)
    res2 = check_loop_details(runaway, hit_max_tokens=False)
    assert res2.repetition_loop
    assert res2.combined_loop


# --- H4: Negation in verdict parser and concentration guardrail ---


def test_h4_verdict_parser_handles_not_legal():
    assert extract_verdict_from_text("This action is not legal under SRD 5.1.") == "ILLEGAL"
    assert extract_verdict_from_text("No, that isn't legal because Fighter needs STR or DEX 13.") == "ILLEGAL"
    assert extract_verdict_from_text("VERDICT: LEGAL. This is allowed.") == "LEGAL"
    assert extract_verdict_from_text("VERDICT: NOT LEGAL.") == "ILLEGAL"


def test_h4_guardrail_rejects_negated_concentration_end(engine: DnDKBSEngine):
    facts = ExtractedFacts(
        task_type="concentration",
        first_spell="bless",
        second_spell="hold_person",
    )
    res = engine.evaluate(facts)
    bad = "VERDICT: LEGAL. Under SRD 5.1, Bless does not end when you cast Hold Person."
    out = apply_guardrail(bad, num_tokens=20, hit_max_tokens=False, kbs_result=res)
    assert not out.accepted
    assert out.used_fallback
    assert any("side_effect_omitted_or_negated" in r for r in out.reasons)
    assert "ends immediately" in out.final_text.lower()


# --- E3: Extraction failures never get verdict credit on INSUFFICIENT_DATA cases ---


def test_e3_extraction_failure_gets_no_credit_on_insufficient_data():
    records = [
        {
            "case_id": "CQ6-01",
            "cq": "CQ6",
            "ground_truth_verdict": "INSUFFICIENT_DATA",
            "sampling_runs": [
                {"verdict": "INSUFFICIENT_DATA", "extraction_failed": True, "explanation": "", "loop_detected": False, "explanation_valid": False},
                {"verdict": "INSUFFICIENT_DATA", "extraction_failed": True, "explanation": "", "loop_detected": False, "explanation_valid": False},
                {"verdict": "INSUFFICIENT_DATA", "extraction_failed": True, "explanation": "", "loop_detected": False, "explanation_valid": False},
            ],
            "greedy_run": {"verdict": "INSUFFICIENT_DATA", "extraction_failed": True, "explanation": "", "loop_detected": False, "explanation_valid": False},
        }
    ]
    m = compute_config_metrics(records)
    assert m["verdict_accuracy_pct"] == 0.0
    assert m["extraction_failure_rate_pct"] == 100.0
    assert m["confusion_matrix"]["INSUFFICIENT_DATA"]["EXTRACTION_FAIL_OR_NONE"] == 3


# --- Holdout 18-case suite verification ---


@pytest.mark.parametrize("tc", HOLDOUT_CASES, ids=[t["id"] for t in HOLDOUT_CASES])
def test_all_18_holdout_cases_in_kbs(engine: DnDKBSEngine, tc: dict):
    facts = ExtractedFacts.model_validate(tc["ground_truth_facts"])
    res = engine.evaluate(facts)
    assert res.verdict == tc["ground_truth_verdict"], f"{tc['id']} trace={res.proof_trace}"
    if tc["expected_missing_fields"]:
        assert set(res.missing_fields) == set(tc["expected_missing_fields"])
    expl = render_deterministic_explanation(res)
    assert check_explanation_validity(
        explanation=expl,
        verdict=res.verdict,
        ground_truth_verdict=tc["ground_truth_verdict"],
        required_keywords_any=tc["required_keywords_any"],
        required_keywords_all=tc["required_keywords_all"],
    ), f"Holdout fallback explanation failed validity for {tc['id']}:\n{expl}"
