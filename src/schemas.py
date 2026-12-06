from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


VerdictType = Literal["LEGAL", "ILLEGAL", "INSUFFICIENT_DATA"]

TaskType = Literal[
    "multiclass_prereq",
    "cast_in_armor",
    "wear_armor",
    "learn_or_prepare_spell",
    "bonus_action_spell",
    "concentration",
    "extra_attack",
]

VALID_CLASSES = {
    "barbarian", "bard", "cleric", "druid", "fighter", "monk",
    "paladin", "ranger", "rogue", "sorcerer", "warlock", "wizard",
}

VALID_ABILITIES = {"str", "dex", "con", "int", "wis", "cha"}

ARMOR_ALIASES: Dict[str, str] = {
    "padded": "padded",
    "padded armor": "padded",
    "leather": "leather",
    "leather armor": "leather",
    "studded leather": "studded_leather",
    "studded leather armor": "studded_leather",
    "studded_leather": "studded_leather",
    "hide": "hide",
    "hide armor": "hide",
    "chain shirt": "chain_shirt",
    "chain_shirt": "chain_shirt",
    "scale mail": "scale_mail",
    "scale_mail": "scale_mail",
    "breastplate": "breastplate",
    "half plate": "half_plate",
    "half-plate": "half_plate",
    "half_plate": "half_plate",
    "half plate armor": "half_plate",
    "ring mail": "ring_mail",
    "ring_mail": "ring_mail",
    "chain mail": "chain_mail",
    "chain_mail": "chain_mail",
    "splint": "splint",
    "splint armor": "splint",
    "plate": "plate",
    "plate armor": "plate",
    "full plate": "plate",
    "wooden shield": "wooden_shield",
    "wooden_shield": "wooden_shield",
    "wood shield": "wooden_shield",
    "perisai kayu": "wooden_shield",
    "metal shield": "metal_shield",
    "metal_shield": "metal_shield",
    "steel shield": "metal_shield",
    "iron shield": "metal_shield",
    "perisai logam": "metal_shield",
    "perisai besi": "metal_shield",
    "shield": "shield",
    "perisai": "shield",
}

SPELL_ALIASES: Dict[str, str] = {
    "fire bolt": "fire_bolt",
    "firebolt": "fire_bolt",
    "fire_bolt": "fire_bolt",
    "ray of frost": "ray_of_frost",
    "ray_of_frost": "ray_of_frost",
    "sacred flame": "sacred_flame",
    "sacred_flame": "sacred_flame",
    "shillelagh": "shillelagh",
    "eldritch blast": "eldritch_blast",
    "eldritch_blast": "eldritch_blast",
    "guidance": "guidance",
    "vicious mockery": "vicious_mockery",
    "vicious_mockery": "vicious_mockery",
    "bless": "bless",
    "cure wounds": "cure_wounds",
    "cure_wounds": "cure_wounds",
    "healing word": "healing_word",
    "healing_word": "healing_word",
    "magic missile": "magic_missile",
    "magic_missile": "magic_missile",
    "shield": "shield_spell",
    "shield spell": "shield_spell",
    "shield_spell": "shield_spell",
    "shield of faith": "shield_of_faith",
    "shield_of_faith": "shield_of_faith",
    "faerie fire": "faerie_fire",
    "faerie_fire": "faerie_fire",
    "entangle": "entangle",
    "misty step": "misty_step",
    "misty_step": "misty_step",
    "hold person": "hold_person",
    "hold_person": "hold_person",
    "spiritual weapon": "spiritual_weapon",
    "spiritual_weapon": "spiritual_weapon",
    "pass without trace": "pass_without_trace",
    "pass_without_trace": "pass_without_trace",
    "invisibility": "invisibility",
    "lesser restoration": "lesser_restoration",
    "lesser_restoration": "lesser_restoration",
    "fireball": "fireball",
    "counterspell": "counterspell",
    "spirit guardians": "spirit_guardians",
    "spirit_guardians": "spirit_guardians",
    "haste": "haste",
    "revivify": "revivify",
    "polymorph": "polymorph",
    "cone of cold": "cone_of_cold",
    "cone_of_cold": "cone_of_cold",
}

ABILITY_ALIASES: Dict[str, str] = {
    "str": "str", "strength": "str",
    "dex": "dex", "dexterity": "dex",
    "con": "con", "constitution": "con",
    "int": "int", "intelligence": "int",
    "wis": "wis", "wisdom": "wis",
    "cha": "cha", "charisma": "cha",
}


def normalize_token(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("", "null", "none", "n/a", "unknown"):
        return None
    return s


def normalize_class(val: Optional[str]) -> Optional[str]:
    s = normalize_token(val)
    if s is None:
        return None
    return s if s in VALID_CLASSES else s.replace(" ", "_")


def normalize_armor(val: Optional[str]) -> Optional[str]:
    s = normalize_token(val)
    if s is None:
        return None
    if s in ARMOR_ALIASES:
        return ARMOR_ALIASES[s]
    # Substring fallback against canonical KB armor aliases (longest match first)
    for alias in sorted(ARMOR_ALIASES.keys(), key=len, reverse=True):
        if alias in s:
            return ARMOR_ALIASES[alias]
    return s.replace(" ", "_").replace("-", "_")


def normalize_spell(val: Optional[str]) -> Optional[str]:
    s = normalize_token(val)
    if s is None:
        return None
    return SPELL_ALIASES.get(s, s.replace(" ", "_").replace("-", "_"))


class ExtractedFacts(BaseModel):
    """Structured facts extracted from a natural-language D&D 5e legality question."""

    task_type: TaskType
    starting_class: Optional[str] = None
    classes: Dict[str, Optional[int]] = Field(default_factory=dict)
    target_class: Optional[str] = None
    abilities: Dict[str, Optional[int]] = Field(default_factory=dict)
    armor: Optional[str] = None
    spell: Optional[str] = None
    first_spell: Optional[str] = None
    second_spell: Optional[str] = None
    same_turn: Optional[bool] = None
    claimed_attacks: Optional[int] = None

    @field_validator("starting_class", "target_class", mode="before")
    @classmethod
    def _norm_class(cls, v):
        return normalize_class(v)

    @field_validator("armor", mode="before")
    @classmethod
    def _norm_armor(cls, v):
        return normalize_armor(v)

    @field_validator("spell", "first_spell", "second_spell", mode="before")
    @classmethod
    def _norm_spell(cls, v):
        return normalize_spell(v)

    @field_validator("classes", mode="before")
    @classmethod
    def _norm_classes(cls, v):
        if not v:
            return {}
        out: Dict[str, Optional[int]] = {}
        if isinstance(v, list):
            for item in v:
                if isinstance(item, str):
                    k = normalize_class(item)
                    if k:
                        out[k] = None
                elif isinstance(item, dict) and "class" in item:
                    k = normalize_class(item["class"])
                    if k:
                        lvl = item.get("level")
                        out[k] = int(lvl) if isinstance(lvl, (int, float)) else None
            return out
        if isinstance(v, dict):
            for k, lvl in v.items():
                nk = normalize_class(k)
                if not nk:
                    continue
                if lvl is None or (isinstance(lvl, str) and lvl.strip().lower() in ("", "null", "none")):
                    out[nk] = None
                else:
                    try:
                        out[nk] = int(lvl)
                    except (ValueError, TypeError):
                        out[nk] = None
        return out

    @field_validator("abilities", mode="before")
    @classmethod
    def _norm_abilities(cls, v):
        if not v or not isinstance(v, dict):
            return {}
        out: Dict[str, Optional[int]] = {}
        for k, val in v.items():
            nk = ABILITY_ALIASES.get(str(k).strip().lower())
            if not nk:
                continue
            if val is None or (isinstance(val, str) and val.strip().lower() in ("", "null", "none")):
                out[nk] = None
            else:
                try:
                    out[nk] = int(val)
                except (ValueError, TypeError):
                    out[nk] = None
        return out


class KBSResult(BaseModel):
    verdict: VerdictType
    missing_fields: List[str] = Field(default_factory=list)
    side_effects: List[str] = Field(default_factory=list)
    proof_trace: List[str] = Field(default_factory=list)
    srd_citations: List[str] = Field(default_factory=list)
    rules_fired: List[str] = Field(default_factory=list)
    extracted_facts: ExtractedFacts


class PipelineResponse(BaseModel):
    question: str
    verdict: VerdictType
    explanation: str
    used_fallback: bool
    extraction_failed: bool = False
    guardrail_reasons: List[str] = Field(default_factory=list)
    kbs_result: KBSResult
    raw_extraction_text: str = ""
    raw_verbalization_text: str = ""
    extraction_tokens: int = 0
    verbalization_tokens: int = 0
    llm_calls: int = 0
    latency_s: float = 0.0
    raw_loop_detected: bool = False
    raw_repetition_loop: bool = False
    raw_hit_max_tokens: bool = False
    final_loop_detected: bool = False
    final_repetition_loop: bool = False
    loop_detected: bool = False
    extraction_audit: Dict[str, object] = Field(default_factory=dict)
