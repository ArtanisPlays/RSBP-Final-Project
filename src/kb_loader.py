from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rdflib import Graph, Namespace, RDF, RDFS

DND = Namespace("http://its.ac.id/rsbp/dnd5e-srd#")


@dataclass
class KBData:
    """In-memory structured view of kb/dnd5e_srd.ttl ready to assert into SWI-Prolog."""

    classes: List[str] = field(default_factory=list)
    caster_progressions: Dict[str, str] = field(default_factory=dict)
    forbids_metal: Dict[str, bool] = field(default_factory=dict)
    starting_proficiencies: List[Tuple[str, str]] = field(default_factory=list)
    multiclass_proficiencies: List[Tuple[str, str]] = field(default_factory=list)
    multiclass_prereqs: Dict[str, Tuple[str, List[Tuple[str, int]]]] = field(default_factory=dict)
    extra_attack_grants: List[Tuple[str, int, int]] = field(default_factory=list)
    armors: Dict[str, Tuple[str, Optional[bool], Optional[int]]] = field(default_factory=dict)
    spells: Dict[str, Tuple[int, str, bool]] = field(default_factory=dict)
    spell_classes: List[Tuple[str, str]] = field(default_factory=list)
    caster_slots: Dict[int, List[int]] = field(default_factory=dict)
    rule_refs: Dict[str, str] = field(default_factory=dict)
    triple_count: int = 0
    instance_count: int = 0


def _get_canonical_key(g: Graph, node) -> Optional[str]:
    val = g.value(node, DND.canonicalKey)
    return str(val) if val is not None else None


def load_ontology(ttl_path: str | Path) -> KBData:
    """Load the D&D 5e SRD 5.1 Turtle ontology with rdflib and extract Prolog facts."""
    path = Path(ttl_path)
    g = Graph()
    g.parse(str(path), format="turtle")

    kb = KBData(triple_count=len(g))

    # Count named instances across domain classes
    instance_types = {
        DND.Class, DND.Spell, DND.LightArmor, DND.MediumArmor, DND.HeavyArmor,
        DND.Shield, DND.ArmorCategory, DND.AbilityScore, DND.ClassFeature,
        DND.RuleReference, DND.CasterSlotRow,
    }
    named_instances = set()
    for t in instance_types:
        for s in g.subjects(RDF.type, t):
            named_instances.add(s)
    kb.instance_count = len(named_instances)

    # Rule references
    for ref in g.subjects(RDF.type, DND.RuleReference):
        key = _get_canonical_key(g, ref)
        srd = g.value(ref, DND.tracesToSRD)
        if key and srd:
            kb.rule_refs[key] = str(srd)

    # Classes
    for cls_node in g.subjects(RDF.type, DND.Class):
        ckey = _get_canonical_key(g, cls_node)
        if not ckey:
            continue
        kb.classes.append(ckey)

        prog = g.value(cls_node, DND.hasCasterProgression)
        kb.caster_progressions[ckey] = str(prog) if prog else "none"

        forbids = g.value(cls_node, DND.forbidsMetalArmor)
        kb.forbids_metal[ckey] = bool(forbids.toPython()) if forbids is not None else False

        for prof_cat in g.objects(cls_node, DND.grantsStartingProficiency):
            p_key = _get_canonical_key(g, prof_cat)
            if p_key:
                kb.starting_proficiencies.append((ckey, p_key))

        for prof_cat in g.objects(cls_node, DND.grantsMulticlassProficiency):
            p_key = _get_canonical_key(g, prof_cat)
            if p_key:
                kb.multiclass_proficiencies.append((ckey, p_key))

        req_group = g.value(cls_node, DND.requiresMinAbility)
        if req_group is not None:
            comb = str(g.value(req_group, DND.combinator) or "and")
            reqs: List[Tuple[str, int]] = []
            for req_node in g.objects(req_group, DND.hasRequirement):
                ab_node = g.value(req_node, DND.ability)
                min_s = g.value(req_node, DND.minScore)
                ab_key = _get_canonical_key(g, ab_node) if ab_node else None
                if ab_key and min_s is not None:
                    reqs.append((ab_key, int(min_s.toPython())))
            reqs.sort()
            kb.multiclass_prereqs[ckey] = (comb, reqs)

        for grant in g.objects(cls_node, DND.hasFeatureGrant):
            feat = g.value(grant, DND.grantsFeature)
            feat_key = _get_canonical_key(g, feat) if feat else None
            if feat_key == "extra_attack":
                lvl = int(g.value(grant, DND.atClassLevel).toPython())
                atks = int(g.value(grant, DND.attackCount).toPython())
                kb.extra_attack_grants.append((ckey, lvl, atks))

    # Armors (LightArmor, MediumArmor, HeavyArmor, Shield)
    armor_subclasses = [DND.LightArmor, DND.MediumArmor, DND.HeavyArmor, DND.Shield]
    for sub in armor_subclasses:
        for armor_node in g.subjects(RDF.type, sub):
            akey = _get_canonical_key(g, armor_node)
            if not akey:
                continue
            cat_node = g.value(armor_node, DND.armorCategory)
            cat_key = _get_canonical_key(g, cat_node) if cat_node else "unknown"
            metal_val = g.value(armor_node, DND.isMadeOfMetal)
            is_metal = bool(metal_val.toPython()) if metal_val is not None else None
            min_str_val = g.value(armor_node, DND.minStrength)
            min_str = int(min_str_val.toPython()) if min_str_val is not None else None
            kb.armors[akey] = (cat_key, is_metal, min_str)

    # Spells
    for sp_node in g.subjects(RDF.type, DND.Spell):
        skey = _get_canonical_key(g, sp_node)
        if not skey:
            continue
        lvl = int(g.value(sp_node, DND.spellLevel).toPython())
        ct = str(g.value(sp_node, DND.castingTime))
        conc = bool(g.value(sp_node, DND.requiresConcentration).toPython())
        kb.spells[skey] = (lvl, ct, conc)
        for cls_node in g.objects(sp_node, DND.availableToClass):
            ckey = _get_canonical_key(g, cls_node)
            if ckey:
                kb.spell_classes.append((skey, ckey))

    # Multiclass Caster Slot Table
    slot_preds = [
        DND.slotsL1, DND.slotsL2, DND.slotsL3, DND.slotsL4, DND.slotsL5,
        DND.slotsL6, DND.slotsL7, DND.slotsL8, DND.slotsL9,
    ]
    for row in g.subjects(RDF.type, DND.CasterSlotRow):
        cl = int(g.value(row, DND.casterLevel).toPython())
        slots = [int(g.value(row, p).toPython()) for p in slot_preds]
        kb.caster_slots[cl] = slots

    kb.classes.sort()
    kb.starting_proficiencies.sort()
    kb.multiclass_proficiencies.sort()
    kb.extra_attack_grants.sort()
    kb.spell_classes.sort()
    return kb


def to_prolog_facts(kb: KBData) -> List[str]:
    """Serialize KBData into Prolog fact strings (without trailing periods) for assertz."""
    facts: List[str] = []

    for rule_key, srd in sorted(kb.rule_refs.items()):
        esc_srd = srd.replace("'", "\\'")
        facts.append(f"dnd5e_rules:rule_ref('{rule_key}', '{esc_srd}')")

    for c in kb.classes:
        facts.append(f"dnd5e_rules:class_def({c})")
        facts.append(f"dnd5e_rules:class_caster_progression({c}, {kb.caster_progressions[c]})")
        fm = "true" if kb.forbids_metal[c] else "false"
        facts.append(f"dnd5e_rules:class_forbids_metal({c}, {fm})")

    for c, cat in kb.starting_proficiencies:
        facts.append(f"dnd5e_rules:starting_armor_prof({c}, {cat})")

    for c, cat in kb.multiclass_proficiencies:
        facts.append(f"dnd5e_rules:multiclass_armor_prof({c}, {cat})")

    for c, (comb, reqs) in sorted(kb.multiclass_prereqs.items()):
        req_terms = ", ".join(f"req({ab}, {ms})" for ab, ms in reqs)
        facts.append(f"dnd5e_rules:multiclass_prereq_group({c}, {comb}, [{req_terms}])")

    for c, lvl, atks in kb.extra_attack_grants:
        facts.append(f"dnd5e_rules:extra_attack_grant({c}, {lvl}, {atks})")

    for akey, (cat, is_metal, min_str) in sorted(kb.armors.items()):
        m_atom = "unknown" if is_metal is None else ("true" if is_metal else "false")
        s_term = "none" if min_str is None else str(min_str)
        facts.append(f"dnd5e_rules:armor_item({akey}, {cat}, {m_atom}, {s_term})")

    for skey, (lvl, ct, conc) in sorted(kb.spells.items()):
        c_atom = "true" if conc else "false"
        facts.append(f"dnd5e_rules:spell_info({skey}, {lvl}, '{ct}', {c_atom})")

    for skey, c in kb.spell_classes:
        facts.append(f"dnd5e_rules:spell_class({skey}, {c})")

    for cl, slots in sorted(kb.caster_slots.items()):
        slots_str = ", ".join(str(x) for x in slots)
        facts.append(f"dnd5e_rules:caster_slots({cl}, [{slots_str}])")

    return facts
