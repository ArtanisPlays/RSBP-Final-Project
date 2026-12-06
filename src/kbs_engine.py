from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, List, Optional

from .kb_loader import KBData, load_ontology, to_prolog_facts
from .schemas import ExtractedFacts, KBSResult


def _configure_swipl_environment() -> None:
    """Ensure SWI-Prolog binaries and DLLs are discoverable on Windows before importing pyswip."""
    candidates = [
        os.environ.get("SWI_HOME_DIR"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "swipl"),
        r"C:\Program Files\swipl",
        r"C:\Program Files (x86)\swipl",
    ]
    for home in candidates:
        if not home:
            continue
        home_path = Path(home)
        bin_path = home_path / "bin"
        if (bin_path / "libswipl.dll").exists():
            os.environ.setdefault("SWI_HOME_DIR", str(home_path))
            os.environ.setdefault("LIBSWIPL_PATH", str(bin_path / "libswipl.dll"))
            if str(bin_path) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{bin_path}{os.pathsep}{os.environ.get('PATH', '')}"
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(bin_path))
                except OSError:
                    pass
            break


def _atom(val: Optional[str]) -> str:
    if val is None:
        return "null"
    cleaned = re.sub(r"[^a-z0-9_]", "_", str(val).strip().lower())
    if not cleaned:
        return "null"
    return f"'{cleaned}'"


def _decode_pl_list(val: Any) -> List[str]:
    if not val:
        return []
    out: List[str] = []
    for item in val:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return out


class DnDKBSEngine:
    """Neuro-symbolic KBS inference engine backed by RDF/OWL (rdflib) + SWI-Prolog (pyswip)."""

    _prolog_initialized: bool = False
    _shared_prolog: Any = None
    _shared_kb: Optional[KBData] = None

    def __init__(
        self,
        ttl_path: str | Path | None = None,
        rules_path: str | Path | None = None,
    ) -> None:
        root = Path(__file__).resolve().parent.parent
        self.ttl_path = Path(ttl_path) if ttl_path else root / "kb" / "dnd5e_srd.ttl"
        self.rules_path = Path(rules_path) if rules_path else root / "kb" / "rules.pl"

        _configure_swipl_environment()
        from pyswip import Prolog  # imported after DLL path configuration

        if not DnDKBSEngine._prolog_initialized:
            prolog = Prolog()
            rules_posix = self.rules_path.resolve().as_posix()
            prolog.consult(rules_posix)
            list(prolog.query("dnd5e_rules:reset_kb"))
            kb = load_ontology(self.ttl_path)
            for fact in to_prolog_facts(kb):
                prolog.assertz(fact)
            DnDKBSEngine._shared_prolog = prolog
            DnDKBSEngine._shared_kb = kb
            DnDKBSEngine._prolog_initialized = True

        self.prolog = DnDKBSEngine._shared_prolog
        self.kb: KBData = DnDKBSEngine._shared_kb  # type: ignore[assignment]

    def _query_one(self, query_str: str) -> dict:
        results = list(self.prolog.query(query_str, maxresult=1))
        if not results:
            raise RuntimeError(f"Prolog query returned no solution: {query_str}")
        return results[0]

    def evaluate(self, facts: ExtractedFacts) -> KBSResult:
        """Dispatch extracted structured facts to the appropriate Prolog rule group R1-R7."""
        t = facts.task_type

        if t == "multiclass_prereq":
            return self._eval_r1(facts)
        if t == "cast_in_armor":
            return self._eval_r2_r3(facts)
        if t == "wear_armor":
            return self._eval_wear_armor_r7(facts)
        if t == "learn_or_prepare_spell":
            return self._eval_r4(facts)
        if t == "bonus_action_spell":
            return self._eval_r5(facts)
        if t == "concentration":
            return self._eval_r6(facts)
        if t == "extra_attack":
            return self._eval_r7_extra_attack(facts)

        raise ValueError(f"Unsupported task_type: {t}")

    def _eval_r1(self, facts: ExtractedFacts) -> KBSResult:
        cur_classes: List[str] = []
        if facts.starting_class:
            cur_classes.append(facts.starting_class)
        for c, lvl in facts.classes.items():
            if c in cur_classes:
                continue
            # Keep target_class in cur_classes if the character explicitly owns levels in it
            if c == facts.target_class and lvl is None and len(facts.classes) > 1:
                continue
            cur_classes.append(c)

        cur_pl = "[" + ", ".join(_atom(c) for c in cur_classes) + "]"
        target_pl = _atom(facts.target_class)

        score_terms = []
        for ab, val in facts.abilities.items():
            if val is not None:
                score_terms.append(f"score({_atom(ab)}, {int(val)})")
        scores_pl = "[" + ", ".join(score_terms) + "]"

        q = f"dnd5e_rules:check_multiclass_r1({cur_pl}, {target_pl}, {scores_pl}, Verdict, Missing, Trace, Cits)"
        res = self._query_one(q)
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=[],
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=["R1"],
            extracted_facts=facts,
        )

    def _split_starting_and_multiclass(self, facts: ExtractedFacts) -> tuple[str, str]:
        if facts.starting_class:
            mc = [c for c in facts.classes.keys() if c != facts.starting_class]
            return _atom(facts.starting_class), "[" + ", ".join(_atom(c) for c in mc) + "]"
        # Starting class not stated: pass null and put all classes in MulticlassList for 3-valued check
        all_c = list(facts.classes.keys())
        if len(all_c) == 1:
            # Single-class character implicitly started in that class
            return _atom(all_c[0]), "[]"
        return "null", "[" + ", ".join(_atom(c) for c in all_c) + "]"

    def _eval_r2_r3(self, facts: ExtractedFacts) -> KBSResult:
        start_pl, mc_pl = self._split_starting_and_multiclass(facts)
        armor_pl = _atom(facts.armor)
        str_val = facts.abilities.get("str")
        str_pl = str(int(str_val)) if str_val is not None else "null"

        q = (
            f"dnd5e_rules:check_cast_in_armor_r2_r3("
            f"{start_pl}, {mc_pl}, {armor_pl}, {str_pl}, "
            f"Verdict, Missing, SideEffects, Trace, Cits)"
        )
        res = self._query_one(q)
        rules = ["R2", "R3"]
        if facts.starting_class == "druid" or "druid" in facts.classes:
            rules.append("R7_druid_metal")
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=_decode_pl_list(res["SideEffects"]),
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=rules,
            extracted_facts=facts,
        )

    def _eval_wear_armor_r7(self, facts: ExtractedFacts) -> KBSResult:
        start_pl, mc_pl = self._split_starting_and_multiclass(facts)
        armor_pl = _atom(facts.armor)
        str_val = facts.abilities.get("str")
        str_pl = str(int(str_val)) if str_val is not None else "null"

        q = (
            f"dnd5e_rules:check_wear_armor_r7("
            f"{start_pl}, {mc_pl}, {armor_pl}, {str_pl}, "
            f"Verdict, Missing, SideEffects, Trace, Cits)"
        )
        res = self._query_one(q)
        rules = ["R7_druid_metal"] if (facts.starting_class == "druid" or "druid" in facts.classes) else ["R2"]
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=_decode_pl_list(res["SideEffects"]),
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=rules,
            extracted_facts=facts,
        )

    def _eval_r4(self, facts: ExtractedFacts) -> KBSResult:
        cl_terms = []
        for c, lvl in facts.classes.items():
            lvl_pl = str(int(lvl)) if lvl is not None else "null"
            cl_terms.append(f"cls_lvl({_atom(c)}, {lvl_pl})")
        if not cl_terms and facts.starting_class:
            cl_terms.append(f"cls_lvl({_atom(facts.starting_class)}, null)")
        cl_pl = "[" + ", ".join(cl_terms) + "]"
        spell_pl = _atom(facts.spell or facts.first_spell)
        target_pl = _atom(facts.target_class)

        q = (
            f"dnd5e_rules:check_learn_or_prepare_spell_r4("
            f"{cl_pl}, {spell_pl}, {target_pl}, "
            f"Verdict, Missing, SideEffects, Trace, Cits)"
        )
        res = self._query_one(q)
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=_decode_pl_list(res["SideEffects"]),
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=["R4"],
            extracted_facts=facts,
        )

    def _eval_r5(self, facts: ExtractedFacts) -> KBSResult:
        s1 = _atom(facts.first_spell)
        s2 = _atom(facts.second_spell)
        if facts.same_turn is True:
            same_turn = "true"
        elif facts.same_turn is False:
            same_turn = "false"
        else:
            same_turn = "null"

        q = (
            f"dnd5e_rules:check_bonus_action_spell_r5("
            f"{s1}, {s2}, {same_turn}, "
            f"Verdict, Missing, SideEffects, Trace, Cits)"
        )
        res = self._query_one(q)
        side_effects = _decode_pl_list(res["SideEffects"])
        rules = ["R5"] + (["R6"] if any("concentration" in se for se in side_effects) else [])
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=side_effects,
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=rules,
            extracted_facts=facts,
        )

    def _eval_r6(self, facts: ExtractedFacts) -> KBSResult:
        active = _atom(facts.first_spell)
        new_sp = _atom(facts.second_spell or facts.spell)

        q = (
            f"dnd5e_rules:check_concentration_r6("
            f"{active}, {new_sp}, "
            f"Verdict, Missing, SideEffects, Trace, Cits)"
        )
        res = self._query_one(q)
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=_decode_pl_list(res["SideEffects"]),
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=["R6"],
            extracted_facts=facts,
        )

    def _eval_r7_extra_attack(self, facts: ExtractedFacts) -> KBSResult:
        cl_terms = []
        for c, lvl in facts.classes.items():
            lvl_pl = str(int(lvl)) if lvl is not None else "null"
            cl_terms.append(f"cls_lvl({_atom(c)}, {lvl_pl})")
        cl_pl = "[" + ", ".join(cl_terms) + "]"
        claimed_pl = str(int(facts.claimed_attacks)) if facts.claimed_attacks is not None else "null"

        q = (
            f"dnd5e_rules:check_extra_attack_r7("
            f"{cl_pl}, {claimed_pl}, "
            f"Verdict, Missing, SideEffects, Trace, Cits)"
        )
        res = self._query_one(q)
        return KBSResult(
            verdict=str(res["Verdict"]),  # type: ignore[arg-type]
            missing_fields=_decode_pl_list(res["Missing"]),
            side_effects=_decode_pl_list(res["SideEffects"]),
            proof_trace=_decode_pl_list(res["Trace"]),
            srd_citations=_decode_pl_list(res["Cits"]),
            rules_fired=["R7_extra_attack"],
            extracted_facts=facts,
        )
