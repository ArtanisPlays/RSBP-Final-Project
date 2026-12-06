from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from .llm_client import GenerationOutput, Qwen3Client
from .schemas import ARMOR_ALIASES, ExtractedFacts, SPELL_ALIASES, VALID_CLASSES


EXTRACTION_MAX_NEW_TOKENS = 192
ExtractionMode = Literal["llm_only", "hybrid", "regex_only"]

# Compact prompt tailored for Qwen3-0.6B (keeps context short so 0.6B stays fast & accurate)
EXTRACTOR_SYSTEM_PROMPT = """Extract D&D 5e SRD 5.1 facts from the question into ONE JSON object only. No markdown or text.
Never guess missing attributes; use null or {} when unstated.

task_type (pick one):
- "multiclass_prereq": multiclass ability prerequisite check
- "cast_in_armor": casting a spell while wearing armor/shield
- "wear_armor": wearing/equipping armor or shield (no spellcasting)
- "learn_or_prepare_spell": learning/preparing a spell (no armor)
- "bonus_action_spell": casting two spells on the same turn
- "concentration": casting a spell while concentrating on another spell
- "extra_attack": number of attacks per Attack action

Schema:
{"task_type":"...","starting_class":null,"classes":{},"target_class":null,"abilities":{},"armor":null,"spell":null,"first_spell":null,"second_spell":null,"same_turn":null,"claimed_attacks":null}"""


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract and parse the first balanced JSON object from raw LLM output."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    if start == -1:
        return None

    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : i + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        return None
    return None


def _entity_in_text(canonical: str, alias_map: Dict[str, str], q_low: str) -> bool:
    if canonical.replace("_", " ") in q_low or canonical in q_low:
        return True
    for alias, target in alias_map.items():
        if target == canonical and re.search(rf"\b{re.escape(alias)}\b", q_low):
            return True
    return False


def _is_shield_used_as_spell(q_low: str) -> bool:
    """Disambiguate 'Shield' (1st-level reaction spell) vs 'Shield' (armor/equipment)."""
    if re.search(r"\b(?:wooden|metal|steel|iron|wood)\s+shield\b", q_low):
        return False
    if re.search(r"\b(?:equip|wear|wearing|wield|wielding|hold|holding|find|finds|found)\s+(?:a\s+)?shield\b", q_low):
        return False
    if re.search(r"\bshield\s+material\b|\bshield's\s+material\b|\bwood\s+or\s+metal\b", q_low):
        return False
    # Spellcasting context for Shield
    if re.search(r"\bcast(?:s|ing)?\s+(?:[a-z]+\s+){0,4}shield\b", q_low):
        return True
    if re.search(r"\bshield\s*\([^)]*(?:reaction|level\s*1|spell)", q_low):
        return True
    if re.search(r"\b(?:same\s+turn|bonus\s+action)\b", q_low) and re.search(r"\bshield\b", q_low):
        return True
    return False


def _find_kb_spells_in_order(q_low: str) -> List[str]:
    """Find canonical KB spells appearing verbatim in the question, ordered by position."""
    shield_is_spell = _is_shield_used_as_spell(q_low)
    matches: List[Tuple[int, int, str]] = []
    for alias in sorted(SPELL_ALIASES.keys(), key=len, reverse=True):
        if alias == "shield" and not shield_is_spell:
            continue
        for m in re.finditer(rf"\b{re.escape(alias)}\b", q_low):
            s, e = m.start(), m.end()
            if any(not (e <= ms or s >= me) for ms, me, _ in matches):
                continue
            matches.append((s, e, SPELL_ALIASES[alias]))
    matches.sort(key=lambda x: x[0])
    ordered: List[str] = []
    for _, _, canon in matches:
        if canon not in ordered:
            ordered.append(canon)
    return ordered


def _find_kb_armor(q_low: str) -> Optional[str]:
    """Find the most specific canonical KB armor/shield appearing verbatim in the question."""
    shield_is_spell = _is_shield_used_as_spell(q_low)
    for alias in sorted(ARMOR_ALIASES.keys(), key=len, reverse=True):
        if alias == "shield" and (shield_is_spell or re.search(r"\bshield\s+of\s+faith\b", q_low)):
            continue
        if re.search(rf"\b{re.escape(alias)}\b", q_low):
            return ARMOR_ALIASES[alias]
    return None


def _find_explicit_abilities(q_low: str) -> Dict[str, int]:
    """Find explicit '<ABILITY> <score>' mentions without guessing missing ones."""
    ab_patterns = {
        "str": r"\b(?:str|strength)\s*(?:score\s*)?(?:of\s*|is\s*|=\s*|:\s*)?(\d{1,2})\b",
        "dex": r"\b(?:dex|dexterity)\s*(?:score\s*)?(?:of\s*|is\s*|=\s*|:\s*)?(\d{1,2})\b",
        "con": r"\b(?:con|constitution)\s*(?:score\s*)?(?:of\s*|is\s*|=\s*|:\s*)?(\d{1,2})\b",
        "int": r"\b(?:int|intelligence)\s*(?:score\s*)?(?:of\s*|is\s*|=\s*|:\s*)?(\d{1,2})\b",
        "wis": r"\b(?:wis|wisdom)\s*(?:score\s*)?(?:of\s*|is\s*|=\s*|:\s*)?(\d{1,2})\b",
        "cha": r"\b(?:cha|charisma)\s*(?:score\s*)?(?:of\s*|is\s*|=\s*|:\s*)?(\d{1,2})\b",
    }
    found: Dict[str, int] = {}
    for ab, pat in ab_patterns.items():
        m = re.search(pat, q_low)
        if m:
            found[ab] = int(m.group(1))
    return found


def _find_class_levels_in_text(q_low: str) -> Dict[str, int]:
    """Find explicit class-level patterns: 'Fighter 11', 'level 11 fighter', '5th-level wizard', 'Wizard level 5'."""
    found: Dict[str, int] = {}
    for cls in sorted(VALID_CLASSES):
        patterns = [
            rf"\b{cls}\s+(?:level\s+)?(\d{{1,2}})\b",
            rf"\blevel\s+(\d{{1,2}})\s+{cls}\b",
            rf"\b(\d{{1,2}})(?:st|nd|rd|th)[\-\s]+level\s+{cls}\b",
        ]
        for pat in patterns:
            m = re.search(pat, q_low)
            if m:
                found[cls] = int(m.group(1))
                break
    return found


def _prune_only_hallucinations(question: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Minimal, non-backfilling anti-hallucination guard for pure `llm_only` mode.

    Removes ability scores/entities not present in the question, without adding or overriding
    anything with regex rules.
    """
    q_numbers = set(int(m) for m in re.findall(r"\d+", question))
    q_low = question.lower()

    abilities = data.get("abilities")
    if isinstance(abilities, dict):
        ab_names = {
            "str": ("str", "strength"),
            "dex": ("dex", "dexterity"),
            "con": ("con", "constitution"),
            "int": ("int", "intelligence"),
            "wis": ("wis", "wisdom"),
            "cha": ("cha", "charisma"),
        }
        cleaned_ab: Dict[str, Optional[int]] = {}
        for k, v in abilities.items():
            if v is None:
                continue
            try:
                iv = int(v)
            except (ValueError, TypeError):
                continue
            k_low = str(k).strip().lower()
            short_k = next((sk for sk, aliases in ab_names.items() if k_low in aliases), None)
            if not short_k:
                continue
            label_present = any(re.search(rf"\b{alias}\b", q_low) for alias in ab_names[short_k])
            if iv in q_numbers and label_present:
                cleaned_ab[short_k] = iv
        data["abilities"] = cleaned_ab

    # Reject hallucinated classes not mentioned in the question, while preserving valid LLM levels!
    classes = data.get("classes")
    if isinstance(classes, dict):
        cleaned_cls: Dict[str, Optional[int]] = {}
        for ck, lvl in classes.items():
            ck_low = str(ck).strip().lower()
            if ck_low in VALID_CLASSES and re.search(rf"\b{re.escape(ck_low)}\b", q_low):
                if lvl is not None:
                    try:
                        ilvl = int(lvl)
                        # Keep LLM's class level whenever the number exists in the question (does NOT require '<Class> <N>' order!)
                        cleaned_cls[ck_low] = ilvl if (1 <= ilvl <= 20 and ilvl in q_numbers) else None
                    except (ValueError, TypeError):
                        cleaned_cls[ck_low] = None
                else:
                    cleaned_cls[ck_low] = None
        data["classes"] = cleaned_cls

    for field_name in ("starting_class", "target_class"):
        val = data.get(field_name)
        if isinstance(val, str):
            v_low = val.strip().lower()
            if v_low not in VALID_CLASSES or not re.search(rf"\b{re.escape(v_low)}\b", q_low):
                data[field_name] = None

    return data


def _apply_ontology_linker(
    question: str,
    data: Dict[str, Any],
    allow_override_task: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Non-destructive Ontology Entity Linker (for `hybrid` mode and `regex_only` ablation).

    Preserves valid grounded LLM fields, fills empty slots with verbatim KB entities,
    and records every fill / disagreement in `audit` for transparent error analysis.
    """
    audit: Dict[str, Any] = {"fills": [], "disagreements": []}
    data = _prune_only_hallucinations(question, dict(data))
    q_low = question.lower()

    # 1. Abilities: fill only abilities the LLM omitted that appear explicitly in text
    abilities = dict(data.get("abilities") or {})
    for ab, iv in _find_explicit_abilities(q_low).items():
        if abilities.get(ab) is None:
            abilities[ab] = iv
            audit["fills"].append(f"abilities.{ab}={iv}")
        elif abilities[ab] != iv:
            audit["disagreements"].append(f"abilities.{ab}:llm={abilities[ab]},text={iv}")
            abilities[ab] = iv
    data["abilities"] = abilities

    # 2. Classes & levels: NEVER erase valid LLM levels; only fix obvious ability-score collisions or fill nulls
    explicit_cls_lvls = _find_class_levels_in_text(q_low)
    classes = dict(data.get("classes") or {})
    for ck, lvl in explicit_cls_lvls.items():
        if ck not in classes or classes[ck] is None:
            classes[ck] = lvl
            audit["fills"].append(f"classes.{ck}={lvl}")
        elif classes[ck] != lvl:
            audit["disagreements"].append(f"classes.{ck}:llm={classes[ck]},text={lvl}")
            classes[ck] = lvl
    data["classes"] = classes

    # Starting / target class
    m_target = re.search(r"multiclass(?:ing|ed)?\s+(?:into|to|ke)\s+(?:a\s+)?([a-z]+)", q_low)
    if m_target and m_target.group(1) in VALID_CLASSES:
        if any(w in q_low for w in ("want", "decide", "ingin", "mau", "can ", "legal")):
            tc = m_target.group(1)
            if not data.get("target_class"):
                data["target_class"] = tc
                audit["fills"].append(f"target_class={tc}")
            if data.get("target_class") in data["classes"] and data["target_class"] not in explicit_cls_lvls:
                del data["classes"][data["target_class"]]

    m_start = re.search(r"started\s+(?:at\s+level\s+1\s+)?as\s+(?:a\s+)?([a-z]+)", q_low)
    if m_start and m_start.group(1) in VALID_CLASSES and not data.get("starting_class"):
        data["starting_class"] = m_start.group(1)
        audit["fills"].append(f"starting_class={m_start.group(1)}")

    if re.search(r"not specified which class|without stating which class|level 1.*not specified|tidak disebutkan kelas awal", q_low):
        if data.get("starting_class") is not None:
            audit["disagreements"].append(f"starting_class:llm={data['starting_class']},text=null")
        data["starting_class"] = None

    # 3. Armor & Spells (with Shield spell-vs-equipment disambiguation)
    kb_armor = _find_kb_armor(q_low)
    kb_spells = _find_kb_spells_in_order(q_low)
    valid_armor_keys = set(ARMOR_ALIASES.values())

    armor = data.get("armor")
    if isinstance(armor, str) and armor.strip():
        norm_a = ARMOR_ALIASES.get(armor.strip().lower(), armor.strip().lower().replace(" ", "_"))
        if norm_a not in valid_armor_keys or (norm_a == "shield" and _is_shield_used_as_spell(q_low)) or not _entity_in_text(norm_a, ARMOR_ALIASES, q_low):
            data["armor"] = kb_armor
        else:
            data["armor"] = norm_a
    elif kb_armor is not None:
        data["armor"] = kb_armor
        audit["fills"].append(f"armor={kb_armor}")

    for sp_field in ("spell", "first_spell", "second_spell"):
        sp = data.get(sp_field)
        if isinstance(sp, str) and sp.strip():
            norm_s = SPELL_ALIASES.get(sp.strip().lower(), sp.strip().lower().replace(" ", "_"))
            if not _entity_in_text(norm_s, SPELL_ALIASES, q_low):
                data[sp_field] = None

    # 4. Task type: compute ontology-inferred task_type; only override if missing or allow_override_task=True
    has_cast_verb = bool(re.search(r"\bcast(?:s|ing)?\b|\bmerapal\b|\bspell\b", q_low))
    has_learn_verb = bool(re.search(r"\blearn(?:s|ing)?\b|\bprepar(?:e|es|ed|ing)\b|\bmempelajari\b|\bmenyiapkan\b", q_low))
    has_same_turn = bool(re.search(r"\bsame\s+turn\b|\bgiliran\s+yang\s+sama\b|\bon\s+(?:my|their|one|the)\s+turn\b", q_low))
    has_diff_turn = bool(re.search(r"\bnext\s+turn\b|\bdifferent\s+turns?\b|\bgiliran\s+berikutnya\b", q_low))

    inferred_task: Optional[str] = None
    if data.get("armor") is not None:
        inferred_task = "cast_in_armor" if has_cast_verb else "wear_armor"
    elif "concentrat" in q_low or "konsentrasi" in q_low:
        inferred_task = "concentration"
    elif (has_same_turn or "bonus action" in q_low) and len(kb_spells) >= 2:
        inferred_task = "bonus_action_spell"
    elif "extra attack" in q_low or "attack action" in q_low:
        inferred_task = "extra_attack"
    elif "multiclass" in q_low and ("prerequisite" in q_low or "syarat" in q_low or data.get("target_class") is not None):
        inferred_task = "multiclass_prereq"
    elif has_learn_verb and kb_spells:
        inferred_task = "learn_or_prepare_spell"

    llm_task = data.get("task_type")
    if llm_task is None:
        data["task_type"] = inferred_task or "multiclass_prereq"
        audit["fills"].append(f"task_type={data['task_type']}")
    elif inferred_task and llm_task != inferred_task:
        audit["disagreements"].append(f"task_type:llm={llm_task},inferred={inferred_task}")
        if allow_override_task:
            data["task_type"] = inferred_task

    task = data.get("task_type")

    # Set same_turn ONLY when explicitly indicated in text (never fabricate True when unstated!)
    if task == "bonus_action_spell":
        if data.get("same_turn") is None:
            if has_same_turn:
                data["same_turn"] = True
                audit["fills"].append("same_turn=True")
            elif has_diff_turn:
                data["same_turn"] = False
                audit["fills"].append("same_turn=False")
    elif task == "concentration" and has_diff_turn and data.get("same_turn") is None:
        data["same_turn"] = False

    # Fill omitted verbatim KB spells
    if task in ("bonus_action_spell", "concentration") and len(kb_spells) >= 2:
        if not data.get("first_spell"):
            data["first_spell"] = kb_spells[0]
            audit["fills"].append(f"first_spell={kb_spells[0]}")
        if not data.get("second_spell"):
            data["second_spell"] = kb_spells[1]
            audit["fills"].append(f"second_spell={kb_spells[1]}")
    elif task == "learn_or_prepare_spell" and kb_spells:
        if not data.get("spell"):
            data["spell"] = kb_spells[0]
            audit["fills"].append(f"spell={kb_spells[0]}")

    if task == "extra_attack" and data.get("claimed_attacks") is None:
        m_atk = re.search(r"make\s+(\d+)\s+attacks?|(\d+)\s+attacks?\s+(?:per|in|with)", q_low)
        if m_atk:
            val = int(m_atk.group(1) or m_atk.group(2))
            data["claimed_attacks"] = val
            audit["fills"].append(f"claimed_attacks={val}")

    if task in ("cast_in_armor", "wear_armor") and not data["classes"] and not data.get("starting_class"):
        mentioned = [cls for cls in sorted(VALID_CLASSES) if re.search(rf"\b{cls}\b", q_low)]
        if len(mentioned) == 1:
            data["starting_class"] = mentioned[0]
            data["classes"][mentioned[0]] = None
            audit["fills"].append(f"starting_class={mentioned[0]}")
        elif len(mentioned) > 1:
            for cls in mentioned:
                data["classes"][cls] = None
                audit["fills"].append(f"classes.{cls}=null")

    if task == "multiclass_prereq" and not data.get("starting_class") and not data["classes"]:
        target = data.get("target_class")
        for cls in sorted(VALID_CLASSES):
            if cls != target and re.search(rf"\b{cls}\b", q_low):
                pos_cls = q_low.find(cls)
                pos_mc = q_low.find("multiclass")
                if pos_cls != -1 and (pos_mc == -1 or pos_cls < pos_mc):
                    data["starting_class"] = cls
                    data["classes"][cls] = None
                    audit["fills"].append(f"starting_class={cls}")
                    break

    return data, audit


def _prune_hallucinated_numbers(question: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Backwards-compatible alias for pure anti-hallucination pruning."""
    return _prune_only_hallucinations(question, data)


def extract_facts_regex_only(question: str) -> Tuple[Optional[ExtractedFacts], Dict[str, Any], Optional[str]]:
    """Rule-based baseline extractor (for extraction ablation only, zero LLM calls)."""
    data, audit = _apply_ontology_linker(question, {}, allow_override_task=True)
    try:
        return ExtractedFacts.model_validate(data), audit, None
    except Exception as exc:
        return None, audit, f"regex_validation_error:{exc}"


def extract_facts_with_llm(
    client: Qwen3Client,
    question: str,
    greedy: bool = False,
    seed: Optional[int] = None,
    mode: ExtractionMode = "hybrid",
) -> Tuple[Optional[ExtractedFacts], GenerationOutput, Optional[str], Dict[str, Any]]:
    """Stage 1 extractor supporting `llm_only`, `hybrid` (non-destructive), and `regex_only` ablation modes."""
    if mode == "regex_only":
        dummy_gen = GenerationOutput(text="", raw_text="", num_tokens=0, hit_max_tokens=False, prompt_tokens=0)
        facts, audit, err = extract_facts_regex_only(question)
        return facts, dummy_gen, err, audit

    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    gen = client.generate_chat(
        messages=messages,
        max_new_tokens=EXTRACTION_MAX_NEW_TOKENS,
        greedy=greedy,
        seed=seed,
        enable_thinking=False,
    )

    raw_obj = _extract_first_json_object(gen.text)
    if raw_obj is None:
        return None, gen, "json_parse_error", {"fills": [], "disagreements": []}

    if mode == "llm_only":
        cleaned = _prune_only_hallucinations(question, dict(raw_obj))
        audit = {"fills": [], "disagreements": [], "mode": "llm_only"}
    else:
        # Hybrid mode: non-destructive slot filling + ontology validation (does NOT override valid LLM task_type unless null)
        cleaned, audit = _apply_ontology_linker(question, raw_obj, allow_override_task=False)
        audit["mode"] = "hybrid"

    try:
        facts = ExtractedFacts.model_validate(cleaned)
        return facts, gen, None, audit
    except Exception as exc:
        return None, gen, f"schema_validation_error:{exc}", audit
