# Mitigasi Keterbatasan Qwen3-0.6B dengan Knowledge-Based System Aturan D&D 5e SRD 5.1

**Final Project — Rekayasa Sistem Berbasis Pengetahuan (RSBP C), Teknik Informatika ITS**
- Bramantya Saputra (5025241098)
- Rendy Tanuwijaya (5025241099)
- Uwais Achmad (5025241103)

## Overview

This repository implements a **4-stage neuro-symbolic Knowledge-Based System (KBS)** that mitigates multi-hop reasoning errors, rule violations, inconsistency, and repetition loops in **`Qwen/Qwen3-0.6B`** on **D&D 5e System Reference Document 5.1 (CC-BY-4.0)** legality questions:

1. **Stage 1 — Extraction (`Qwen3-0.6B` + Optional Non-Destructive Ontology Entity Linker)**:
   - Converts natural-language D&D 5e questions into strict JSON facts (capped at 192 tokens; unstated attributes remain `null`).
   - Supports explicit ablation modes: `llm_only` (pure `Qwen3-0.6B` extraction with anti-hallucination pruning only), `hybrid` (non-destructive `Qwen3-0.6B` + KB entity linking with fill/disagreement audit), and `regex_only` (rule-based baseline).
2. **Stage 2 — Symbolic Inference (RDF/OWL + SWI-Prolog)**:
   - Loads [`kb/dnd5e_srd.ttl`](kb/dnd5e_srd.ttl) (**95 named instances / 1,057 triples** via `rdflib`) into SWI-Prolog (`pyswip`).
   - Runs Horn-clause rules **R1–R7** ([`kb/rules.pl`](kb/rules.pl), with R7 split into `R7_extra_attack` and `R7_druid_metal` driven by `dnd:forbidsMetalArmor`) using **Kleene three-valued logic** (`LEGAL`, `ILLEGAL`, `INSUFFICIENT_DATA`), proof traces, and SRD 5.1 citations.
3. **Stage 3 — Verbalization (`Qwen3-0.6B`)**: Converts the deterministic proof trace into a concise explanation (capped at 200 tokens).
4. **Stage 4 — Negation-Aware Symbolic Guardrail**: Rejects LLM output if consecutive repetition loops, token exhaustion, verdict contradiction (including negated phrasings like `"not legal"`), missing `INSUFFICIENT_DATA` fields, omitted/negated concentration consequences, or missing SRD citations occur—replacing rejected text with a deterministic proof-trace template.

### Explicit Modeling Assumptions & Scope
- Grounded strictly in **SRD 5.1 (CC-BY-4.0)**. Subclasses (e.g. Life Domain Cleric heavy armor), optional feats, homebrew, Action Surge, and non-SRD books are out of scope.
- **Druid metal restriction**: SRD 5.1 states *"druids will not wear armor or use shields made of metal"*; modeled as `ILLEGAL` via ontology property `dnd:forbidsMetalArmor`.
- **Studded leather**: Modeled as non-metal (`dnd:isMadeOfMetal false`), consistent with standard SRD 5e practice.
- **Single-class vs. multiclass Spellcasting (R4)**: The multiclass spell slot table applies only when ≥2 classes grant the Spellcasting feature (Paladin/Ranger from level 2+).

## Setup & Installation

### 1. System Requirement: SWI-Prolog
Install **SWI-Prolog (x64)** so `pyswip` can load `libswipl.dll`:
- Windows (recommended): install from [swi-prolog.org](https://www.swi-prolog.org/Download.html) or `winget install SWI-Prolog.SWI-Prolog`.
- `src/kbs_engine.py` automatically checks `SWI_HOME_DIR`, `%LOCALAPPDATA%\Programs\swipl`, and `C:\Program Files\swipl`.

### 2. Python Virtual Environment & Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install CUDA PyTorch (adjust cu128 for your GPU or omit --index-url for CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 3. Official SRD 5.1 PDF & RAG Index (for Baseline 2)
`data/SRD_CC_v5.1.pdf` is git-ignored; download and rebuild chunks if needed:
```powershell
Invoke-WebRequest -Uri "https://media.wizards.com/2023/downloads/dnd/SRD_CC_v5.1.pdf" -OutFile "data\SRD_CC_v5.1.pdf"
python scripts/build_srd_chunks.py
```

## Usage

### Run Unit, 36-Case KB, 18-Case Holdout, and Audit Regression Tests
```powershell
pytest -v
```

### Run Interactive or Side-by-Side Demo
```powershell
python scripts/demo.py --compare -q "A Cleric 4 / Wizard 1 has level 3 spell slots. Can they learn Fireball?"
```

### Run Full Benchmarks & Ablations
```powershell
# Main 36-case benchmark (Baseline 1, Baseline 2 RAG, Pure Qwen3 Extractor + KBS, Hybrid + KBS)
python scripts/evaluate.py

# Include all ablations (regex-only, gold-facts, no-guardrail)
python scripts/evaluate.py --configs baseline_1_llm_only baseline_2_llm_rag proposed_llm_only_extractor proposed_hybrid_kbs ablation_regex_only ablation_gold_facts ablation_no_guardrail

# Independent 18-case paraphrased holdout (English + Indonesian)
python scripts/evaluate.py --cases tests/holdout_cases.json --dataset-name "18-Case Paraphrased Holdout" --prefix holdout_
```

Evaluation artifacts (`summary.md`, `summary.json`, `runs_detailed.json`) include:
- Verdict Accuracy (with 95% cluster-bootstrap CIs), Consistency, Rule Violation Rate, Explanation Validity, Abstention Rate, and Extraction Failure Rate (extraction failures never receive verdict credit).
- Symmetrical **Raw vs. Final Loop Rate** (separating consecutive repetition loops from `max_new_tokens` truncation) for every configuration.
- **3×3 Confusion Matrices** and **Resource Cost** (average LLM calls, generated tokens, and latency per run).
