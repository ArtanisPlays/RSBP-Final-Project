from __future__ import annotations

import pytest

from src.kbs_engine import DnDKBSEngine
from src.schemas import ExtractedFacts


@pytest.fixture(scope="module")
def engine() -> DnDKBSEngine:
    return DnDKBSEngine()


def test_ontology_scale_and_completeness(engine: DnDKBSEngine):
    assert engine.kb.instance_count >= 50
    assert len(engine.kb.classes) == 12
    assert len(engine.kb.armors) == 15
    assert len(engine.kb.spells) >= 25
    assert len(engine.kb.caster_slots) == 20
    assert len(engine.kb.rule_refs) == 8


# --- CQ1 & CQ6 (R1: Multiclass Prerequisites + 3-Valued Logic) ---


def test_cq1_fighter_fails_existing_class_prereq(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="multiclass_prereq",
            starting_class="fighter",
            target_class="wizard",
            abilities={"str": 12, "dex": 12, "int": 16},
        )
    )
    assert r.verdict == "ILLEGAL"
    assert "R1" in r.rules_fired
    assert any("Multiclassing" in c for c in r.srd_citations)


def test_cq1_fighter_passes_with_or_condition(engine: DnDKBSEngine):
    # Fighter requires STR 13 OR DEX 13; DEX 14 with STR null is ALREADY true (Kleene OR)
    r = engine.evaluate(
        ExtractedFacts(
            task_type="multiclass_prereq",
            starting_class="fighter",
            target_class="wizard",
            abilities={"dex": 14, "int": 13},
        )
    )
    assert r.verdict == "LEGAL"


def test_cq1_int11_to_wizard_even_without_starting_class(engine: DnDKBSEngine):
    # Target class fails (INT 11 < 13) -> Kleene AND short-circuits to ILLEGAL
    r = engine.evaluate(
        ExtractedFacts(
            task_type="multiclass_prereq",
            target_class="wizard",
            abilities={"int": 11},
        )
    )
    assert r.verdict == "ILLEGAL"


def test_cq6_paladin_to_wizard_missing_all_scores(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="multiclass_prereq",
            starting_class="paladin",
            classes={"paladin": 4},
            target_class="wizard",
            abilities={},
        )
    )
    assert r.verdict == "INSUFFICIENT_DATA"
    assert set(r.missing_fields) == {"str", "cha", "int"}


def test_cq6_paladin_str8_missing_cha_int_is_still_illegal(engine: DnDKBSEngine):
    # Kleene 3-valued AND: STR 8 < 13 is False, False AND Unknown = False -> ILLEGAL
    r = engine.evaluate(
        ExtractedFacts(
            task_type="multiclass_prereq",
            starting_class="paladin",
            classes={"paladin": 4},
            target_class="wizard",
            abilities={"str": 8},
        )
    )
    assert r.verdict == "ILLEGAL"


# --- CQ2 (R2 & R3: Starting vs Multiclass Armor Proficiency + Casting in Armor) ---


def test_cq2_wizard_start_then_fighter_plate_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="cast_in_armor",
            starting_class="wizard",
            classes={"wizard": 3, "fighter": 1},
            armor="plate",
        )
    )
    assert r.verdict == "ILLEGAL"
    assert "R2" in r.rules_fired and "R3" in r.rules_fired


def test_cq2_fighter_start_then_wizard_plate_legal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="cast_in_armor",
            starting_class="fighter",
            classes={"fighter": 1, "wizard": 3},
            armor="plate",
        )
    )
    assert r.verdict == "LEGAL"


def test_cq2_plate_low_str_is_legal_with_speed_penalty(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="cast_in_armor",
            starting_class="fighter",
            classes={"fighter": 1, "wizard": 3},
            armor="plate",
            abilities={"str": 12},
        )
    )
    assert r.verdict == "LEGAL"
    assert "speed_penalty_10ft" in r.side_effects


def test_cq2_unknown_starting_class_for_plate_insufficient_data(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="cast_in_armor",
            starting_class=None,
            classes={"fighter": 1, "wizard": 3},
            armor="plate",
        )
    )
    assert r.verdict == "INSUFFICIENT_DATA"
    assert "starting_class" in r.missing_fields


def test_cq2_unknown_starting_class_for_half_plate_legal(engine: DnDKBSEngine):
    # Fighter grants medium armor even via multiclass, so order doesn't matter!
    r = engine.evaluate(
        ExtractedFacts(
            task_type="cast_in_armor",
            starting_class=None,
            classes={"fighter": 1, "wizard": 3},
            armor="half_plate",
        )
    )
    assert r.verdict == "LEGAL"


# --- CQ3 (R4: Multiclass Spell Slots vs Per-Class Spells Known/Prepared) ---


def test_cq3_cleric4_wizard1_fireball_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="learn_or_prepare_spell",
            classes={"cleric": 4, "wizard": 1},
            spell="fireball",
        )
    )
    assert r.verdict == "ILLEGAL"
    assert "has_higher_slot_for_upcasting_only" in r.side_effects


def test_cq3_cleric4_wizard1_hold_person_legal_via_cleric(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="learn_or_prepare_spell",
            classes={"cleric": 4, "wizard": 1},
            spell="hold_person",
        )
    )
    assert r.verdict == "LEGAL"


def test_cq3_paladin1_cure_wounds_illegal(engine: DnDKBSEngine):
    # Half caster gets no spells at level 1
    r = engine.evaluate(
        ExtractedFacts(
            task_type="learn_or_prepare_spell",
            classes={"paladin": 1},
            spell="cure_wounds",
        )
    )
    assert r.verdict == "ILLEGAL"


# --- CQ4 (R5: Bonus Action Spell & R6: Concentration) ---


def test_cq4_misty_step_then_fireball_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="bonus_action_spell",
            first_spell="misty_step",
            second_spell="fireball",
            same_turn=True,
        )
    )
    assert r.verdict == "ILLEGAL"


def test_cq4_fireball_then_misty_step_order_independent_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="bonus_action_spell",
            first_spell="fireball",
            second_spell="misty_step",
            same_turn=True,
        )
    )
    assert r.verdict == "ILLEGAL"


def test_cq4_misty_step_then_fire_bolt_legal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="bonus_action_spell",
            first_spell="misty_step",
            second_spell="fire_bolt",
            same_turn=True,
        )
    )
    assert r.verdict == "LEGAL"


def test_cq4_hold_person_while_concentrating_bless(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="concentration",
            first_spell="bless",
            second_spell="hold_person",
        )
    )
    assert r.verdict == "LEGAL"
    assert "ends_concentration:bless" in r.side_effects


def test_cq4_fireball_while_concentrating_bless_maintains_concentration(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="concentration",
            first_spell="bless",
            second_spell="fireball",
        )
    )
    assert r.verdict == "LEGAL"
    assert "maintains_concentration:bless" in r.side_effects


# --- CQ5 (R7: Extra Attack Non-Stacking & Druid Non-Metal Restriction) ---


def test_cq5_barbarian5_fighter5_cannot_make_3_attacks(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="extra_attack",
            classes={"barbarian": 5, "fighter": 5},
            claimed_attacks=3,
        )
    )
    assert r.verdict == "ILLEGAL"
    assert "max_attacks:2" in r.side_effects


def test_cq5_fighter11_barbarian5_can_make_3_attacks(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="extra_attack",
            classes={"barbarian": 5, "fighter": 11},
            claimed_attacks=3,
        )
    )
    assert r.verdict == "LEGAL"
    assert "max_attacks:3" in r.side_effects


def test_cq5_druid_half_plate_illegal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="wear_armor",
            starting_class="druid",
            classes={"druid": 4},
            armor="half_plate",
        )
    )
    assert r.verdict == "ILLEGAL"


def test_cq5_druid_hide_armor_legal(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="wear_armor",
            starting_class="druid",
            classes={"druid": 4},
            armor="hide",
        )
    )
    assert r.verdict == "LEGAL"


def test_cq5_druid_unspecified_shield_insufficient_data(engine: DnDKBSEngine):
    r = engine.evaluate(
        ExtractedFacts(
            task_type="wear_armor",
            starting_class="druid",
            classes={"druid": 4},
            armor="shield",
        )
    )
    assert r.verdict == "INSUFFICIENT_DATA"
    assert "armor_material" in r.missing_fields
