# Project Audit — RSBP Final Project (Qwen3-0.6B + D&D 5e SRD 5.1 KBS)

**Reviewers:** Claude (Opus 5.5) and Codex (GPT 6.2 Astra), working independently
**Date:** 2026-12-01
**Scope:** The `Final Project/` folder only (`.venv/`, `.pytest_cache/` and `__pycache__/` excluded)
**Changes made:** None. This audit is read-only.

---

## Summary

The rules engine and the knowledge base are solid. The main problem is the benchmark. As it stands, it cannot show that the Qwen model is doing the work, and some of the scoring choices favour the proposed system over the baselines.

- All **67 tests pass** (`pytest -q`).
- The full model benchmark (`scripts/evaluate.py`) **has not been run**: there is no `results/` folder. The effect of these findings on the real scores is therefore unmeasured.

Severity labels: **High** = can change the headline results or a core claim. **Medium** = wrong output for some inputs. **Low** = housekeeping.

---

## What checks out

- **The knowledge base matches SRD 5.1.** The following were checked against the SRD:
  - starting and multiclass armor proficiencies for all 12 classes
  - multiclass ability requirements (including Fighter STR *or* DEX, and the two-score requirements for Monk, Paladin and Ranger)
  - Extra Attack levels (Fighter 5/11/20; Barbarian, Monk, Paladin and Ranger at 5)
  - all 15 armors (category, metal or not, Strength requirement)
  - the multiclass spell slot table for caster levels 1–20
  - all 28 spells (level, casting time, concentration, which classes get them)
- **The README numbers are correct.** 95 named instances, 1,057 triples, 36 test cases (6 per question group), and the 192- and 200-token caps all match the code and data.
- **There is no Prolog injection risk.** `_atom()` in `src/kbs_engine.py:38` reduces every value to `[a-z0-9_]` and quotes it before it reaches a Prolog query.
- **The three-valued logic is correct in R1.** In the multiclass rule, a false result outweighs an unknown one under AND, and a true result outweighs an unknown one under OR.

---

## High severity

### H1. The model isn't needed to pass the benchmark
*Found by Claude; reproduced.*

The cleanup step in `src/extractor.py` (`_prune_hallucinated_numbers`) re-extracts almost every field with regular expressions and overrides what the model produced: abilities, class levels, starting class, target class, armor, spells and task type.

**Experiment.** The model's output was replaced with a placeholder object containing only a task type: `{"task_type": "multiclass_prereq"}`. Only the regex cleanup then ran before the rules engine. The result was **36 / 36 correct**.

The regexes follow how the 36 questions happen to be worded ("wants to multiclass into", "Wizard 3", "learn "). Slightly reworded questions fail:

| Question | Expected | Regex cleanup + rules engine |
|---|---|---|
| "Can a **level 11 fighter** make 3 attacks with the Attack action?" | LEGAL | INSUFFICIENT_DATA |
| "Wizard **level 5** wants to learn Fireball." | LEGAL | INSUFFICIENT_DATA |
| "A Wizard 5 **learns** Fireball. OK?" | LEGAL | treated as a multiclass question → INSUFFICIENT_DATA |
| "On my turn I cast Misty Step as a bonus action and then Fireball with my action. Legal?" (no "same turn") | ILLEGAL | INSUFFICIENT_DATA |

**Impact.** The README and proposal say that Stage 1 is "Qwen3-0.6B extraction". On this benchmark, the regex does the extracting. The proposed system's accuracy reflects regexes matched to the test wording, not the model.

**Fix.** Report the regex cleanup honestly, as a rule-based extractor or as a hybrid of model and rules. Then add an ablation (see I1) and a held-out set of reworded questions (see I2).

### H2. The cleanup step throws away correct model output and overrides the task type
*Found by Claude (class levels, "casts"); Codex (Shield).*

**1. Correct class levels are erased.** In `src/extractor.py:180-185`, a class level from the model is kept only if the question literally says "<Class> <N>".

| Question | Model output (simulated, correct) | After cleanup | Verdict |
|---|---|---|---|
| "Can a level 11 fighter make 3 attacks…?" | `{"fighter": 11}` | `{"fighter": null}` | INSUFFICIENT_DATA (should be LEGAL) |
| "A 5th-level wizard wants to learn Fireball." | `{"wizard": 5}` | `{"wizard": null}` | INSUFFICIENT_DATA (should be LEGAL) |

**2. The task type is overridden by keyword matching** (`src/extractor.py:238-255`):
- `"cast "` has a trailing space, so it misses "casts". For example, "A wizard with Strength 8 wears plate armor and **casts** Shield. Legal?" becomes a `wear_armor` question and gets **LEGAL**. It should be **ILLEGAL**, because a Wizard has no heavy armor proficiency. This is exactly the kind of rule violation the project claims to prevent.
- `"learn "` / `"prepare "` miss "learns", "learning" and "prepared".
- Because armor is checked first, the bare word "Shield" counts as armor unless it directly follows "cast(s)". In "casts Healing Word and Shield on the same turn", the armor branch runs instead of the same-turn (bonus action) rule. *(Codex: found by reading the code; how often this happens with real model output is unmeasured.)*

**Fix.**
- Only fill fields the model left empty; don't override fields it filled.
- If the regex has to override, check model and regex against each other and record any disagreement.
- Use word-boundary patterns such as `\bcast(s|ing)?\b`.

### H3. The proposed system always shows a 0% loop rate
*Found independently by both reviewers.*

`scripts/evaluate.py:121` hardcodes `"loop_detected": False` for the proposed pipeline. Loops in the raw model output are recorded separately in `raw_llm_loop_detected` and only appear in the diagnostics section. The baselines pass their detector result straight into the headline metric.

The loop detector also produces false positives for the baselines (`src/guardrail.py:23-50`):
- Reaching the 256-token limit (`hit_max_tokens`) counts as a loop, even if the answer is just long.
- Any 3- to 5-word phrase that appears 3 times counts as a loop. Normal answers do this, for example repeating "level 3 spell" or "spell slot level". Only three phrases are exempt.

**Impact.** Baseline loop rates are inflated, while the proposed system gets a guaranteed 0%.

**Fix.** Apply the same detector to every configuration at two points: the raw model generation, and the final text shown to the user. Report both. Tighten the detector so it looks for consecutive repetition, not phrases that merely recur.

### H4. The verdict parser and guardrail get negation wrong
*Found by Codex; confirmed by Claude from the code.*

- **The parser reads "not legal" as LEGAL.** `extract_verdict_from_text` (`src/guardrail.py:69-101`) takes the first verdict word it finds, so "This is **not legal**" parses as **LEGAL**. Phrases like "not allowed" or "cannot" are only checked when no verdict word appears at all. This can mark a correct baseline answer as wrong.
- **The guardrail accepts reversed consequences.** The concentration check (`src/guardrail.py:170-175`) only looks for the spell name plus a word like "end" or "break". With Bless ending, the output "VERDICT: LEGAL. Under the SRD, Bless does **not** end." passes the guardrail and reaches the user with the opposite consequence.

**Fix.** Make the verdict header (`VERDICT: X`) the main signal. Handle negation ("not legal", "not allowed", "isn't legal"). In the concentration check, reject outputs that put a negation ("not", "doesn't", "won't") near the termination word.

### H5. Two test-case answers are questionable
*Found by Codex.*

- **CQ6-03** (`tests/test_cases.json`, around line 513) expects `INSUFFICIENT_DATA`. The question is a Fighter 1 / Wizard 3 in plate casting **Fireball**, with no stated starting class. A Wizard 3 can only learn spells up to 2nd level, and the multiclass caster level of 3 gives no 3rd-level slots. Fireball is impossible whichever class came first, so the answer should be **ILLEGAL**. Alternatively, keep `INSUFFICIENT_DATA` and change the spell to one the character can cast (e.g. Magic Missile) or to "a spell".
- **CQ4-06** (around line 371): a Cleric concentrating on Bless casts **Fireball**, which isn't on the Cleric spell list. The concentration conclusion is fine, but the question should give a legitimate source of Fireball (e.g. a Cleric/Wizard) or use a cleric spell such as Sacred Flame or Spiritual Weapon.

---

## Medium severity: rule engine (`kb/rules.pl`)

### M1. Same-turn spell rule (R5): action economy gaps
*Found by both reviewers; the reaction case was reproduced.*
- **Two reaction spells on the same turn come out LEGAL.** `check_bonus_action_spell_r5(counterspell, shield_spell, true, …)` returns **LEGAL** because it falls into the catch-all branch (`rules.pl:559-570`, "action + reaction"). A character has only one reaction per round, so this should be ILLEGAL.
- **Action Surge isn't modelled.** Two 1-action spells are always ILLEGAL (`rules.pl:553-558`), but a Fighter 2+ with Action Surge can cast both (without a bonus action spell). Either model it, or state "no Action Surge" as an assumption in the verdict.
- **Longer casting times aren't handled.** Spells taking 1 minute or more also fall into the catch-all LEGAL branch. There are none in the KB yet, but the branch will break if any are added.

### M2. `same_turn` defaults to `True`
*Found by Claude.*

`src/schemas.py:177` sets `same_turn: Optional[bool] = True`, and `src/kbs_engine.py:238` also treats `None` as `true`. When the question doesn't say whether the spells are on the same turn, the engine assumes they are, instead of returning `INSUFFICIENT_DATA` (missing field `same_turn`). This goes against the project's own three-valued logic design.

### M3. Spell rule (R4): a single-class half-caster uses the multiclass slot table
*Found by both reviewers; reproduced.*

`combined_caster_level/2` (`rules.pl:352`) always halves Paladin and Ranger levels and looks up the multiclass table. Per SRD 5.1, that table applies only when more than one class has Spellcasting. Reproduction: a single-class Paladin 5 gets the explanation "combined multiclass caster level = 2 (highest spell slot level: 1)", but a Paladin 5 actually has 2nd-level slots. The verdict (per-class preparation) is still correct; the explanation text and the "upcasting only" note are wrong.

**Fix.** Count the classes with Spellcasting (Paladin and Ranger only from level 2). If there is only one, use that class's own progression.

### M4. Extra Attack rule (R7): unknown information overrides a known answer
*Found by both reviewers; reproduced.*

`has_missing_level/1` (`rules.pl:647`) returns INSUFFICIENT_DATA if any class level is unknown. Example: Fighter 11 / Paladin (level unknown) claiming 3 attacks returns `INSUFFICIENT_DATA` (missing `class_level`). Fighter 11 alone already allows 3 attacks, and Extra Attack doesn't stack, so the unknown Paladin level cannot change the answer; the verdict should be LEGAL. Apply the same three-valued reasoning as R1: if the known classes already allow the claim, return LEGAL. (A claim above the maximum any of those classes can grant, e.g. above 2 for Paladin or 4 for Fighter, is ILLEGAL even with an unknown level.)

### M5. Minor rule issues
- **R1:** if the target class is already among the character's classes but no starting class is given, `_eval_r1` removes it from the current classes (`kbs_engine.py:125`). The result is INSUFFICIENT_DATA (`current_class`) rather than the "already has this class" ILLEGAL branch.
- **The druid metal rule ignores the ontology.** The TTL property `forbidsMetalArmor` is loaded into Prolog as `class_forbids_metal/2`, but the rules hard-code druid (`has_druid/2`, `rules.pl:159`). Using the KB fact would make the knowledge base actually drive this rule.

---

## Medium severity: evaluation methodology

### E1. The setups don't get equal resources
*Codex.*
- Each baseline gets **one call of up to 256 tokens**.
- The proposed pipeline gets **192 (extraction) + 200 (explanation) tokens**, plus a greedy extraction retry when JSON parsing fails (`src/pipeline.py:53`). That is up to 584 tokens and 3 calls.

Report calls, actual tokens used, and latency per configuration, or justify the difference in the write-up.

### E2. Explanation validity is just keyword matching
*Both reviewers.*

`check_explanation_validity` (`src/metrics.py:6`) is a substring check. A contradictory explanation containing the right keywords passes; a faithful paraphrase can fail. Also, the proposed system's fallback template is built from the proof trace, so it almost always contains the keywords. Add a small blinded human check (e.g. 20–30 sampled explanations) or a check of whether the explanation actually follows from the proof trace.

### E3. The rule violation rate rewards abstaining
*Codex.*

The rule violation rate counts only ILLEGAL cases predicted as LEGAL. A system that answers `INSUFFICIENT_DATA` (including on extraction failure, `pipeline.py:60`) scores a 0% violation rate. A failed extraction also returns `INSUFFICIENT_DATA`, so it is counted as **correct** on the four INSUFFICIENT_DATA gold cases. Report a **3×3 confusion matrix**, the INSUFFICIENT_DATA rate and the extraction-failure rate next to it, and do not give verdict credit to extraction failures.

### E4. Proposed-system consistency is close to guaranteed
*Claude.*

The final verdict always comes from the deterministic rules engine, so consistency across sampling runs only measures how stable the extraction is. Given H1, that is mostly how stable the regex is. State this in the write-up.

### E5. The test cases double as development data
*Codex.*

`tests/test_pipeline_mock.py` and the extractor's regexes use the same 36 questions that serve as the final benchmark. Whether the authors tuned on individual cases is unverified, but H1 strongly suggests the regexes fit this wording. Keep an independently written held-out set for the final comparison.

---

## Low severity / housekeeping

- **There's no `results/` folder.** The benchmark has never been run and saved, but the README points readers to `results/summary.md`. Run `python scripts/evaluate.py` before submission.
- **The rule names collide.** The README says R1–R7, but there are two R7s (`R7_druid_metal` and `R7_extra_attack`). Renaming one to R8 avoids confusion in the report.
- **The README setup is incomplete.** It doesn't say to create the virtual environment, install `requirements.txt`, or install **SWI-Prolog** (a system dependency of `pyswip`; `kbs_engine.py` searches the usual Windows install paths).
- **Nothing is committed to git yet.** The current branch is `master` while the expected main branch is `main`. `data/SRD_CC_v5.1.pdf` is in `.gitignore`, so note in the README how to get it (`build_srd_chunks.py` needs it).
- **Studded leather is marked non-metal.** This is a common reading, but it is arguable (metal rivets); mention it in the report's assumptions.
- **The druid metal rule is a design choice.** SRD wording is "druids *will not* wear…", which the project treats as ILLEGAL. Good to state explicitly in the report.

---

## Ideas that would strengthen the grade

1. **Extraction ablation (highest value).** Run the rules engine with:
   - (a) gold facts from `ground_truth_facts`
   - (b) regex cleanup only
   - (c) the model alone, without the cleanup
   - (d) the model + cleanup (the current setup)
   
   This shows exactly how much each part contributes and turns H1 from a weakness into a finding.
2. **Held-out reworded question set.** Write about 20–36 new questions, ideally in English and Indonesian (the alias tables already include Indonesian), freeze them before running, and report results on them separately.
3. **Questions where two rules interact**, e.g. casting in armor plus the same-turn rule, or multiclass prerequisites plus spell level. These test whether the system picks the deciding rule.
4. **Guardrail on/off ablation.** Show how many model explanations the guardrail rejects, for which reasons (loop, verdict mismatch, missing citation…), and how many it actually repairs.
5. **Error attribution.** For each wrong answer, label where it came from: extraction, rules engine, explanation or guardrail.
6. **Unit tests for the fixes:** the reaction + reaction case, `same_turn = null`, a single-class Paladin 5, Fighter 11 with an unknown second class level, "not legal" parsing, and "Bless does not end".
7. **Fairer metrics:** the same loop detector for all setups (raw and final), a confusion matrix, token and latency costs, and confidence intervals given the small sample (36 cases × 3 runs).

---

## Suggested priority order

1. Fix the test labels (H5) and the rule bugs (M1–M4), and add unit tests.
2. Fix the evaluation fairness issues (H3, H4, E1–E3).
3. Fix or honestly reframe the extraction cleanup (H1, H2), then run the extraction ablation and the held-out set.
4. Run the full benchmark, commit `results/`, and update the README.
