# Evaluation Results — 18-Case Paraphrased Holdout (EN+ID)

- **Timestamp**: `2026-12-01T04:01:48`
- **Model**: `Qwen/Qwen3-0.6B` on `cuda` (`torch.bfloat16`)
- **Dataset**: `holdout_cases.json` (18 cases × 3 sampling + 1 greedy)

## 1. Overall Metrics Comparison

| Configuration                            | Acc % (95% CI)       |   Consist % |   Rule Viol % |   Expl Valid % | Final Loop % (Rep)   | Raw Loop % (Rep / Trunc)   |   Abstain % |   Ext Fail % |
|------------------------------------------|----------------------|-------------|---------------|----------------|----------------------|----------------------------|-------------|--------------|
| Baseline 1: LLM only                     | 44.44 [22.22, 66.67] |         100 |         100   |          38.89 | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |        0    |            0 |
| Baseline 2: LLM + RAG                    | 50.0 [27.78, 72.22]  |         100 |         100   |          44.44 | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |        5.56 |            0 |
| Proposed (Pure Qwen3 Extractor + KBS)    | 16.67 [0.0, 33.33]   |         100 |          25   |          16.67 | 0.0 (0.0)            | 1.39 (0.0 / 1.39)          |       83.33 |            0 |
| Proposed (Qwen3 + Ontology Linker + KBS) | 55.56 [33.33, 77.78] |         100 |          12.5 |          55.56 | 0.0 (0.0)            | 1.39 (0.0 / 1.39)          |       50    |            0 |
| Ablation: Regex Extractor + KBS          | 66.67 [44.44, 88.89] |         100 |          12.5 |          66.67 | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |       27.78 |            0 |
| Ablation: Gold Facts + KBS + Qwen3 Verb. | 100.0 [100.0, 100.0] |         100 |           0   |         100    | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |       11.11 |            0 |

## 2. Resource Budget & Cost per Run

| Configuration                            |   Avg LLM Calls |   Avg Generated Tokens |   Avg Latency (s) |
|------------------------------------------|-----------------|------------------------|-------------------|
| Baseline 1: LLM only                     |            1    |                   86.3 |              0.98 |
| Baseline 2: LLM + RAG                    |            1    |                   89.3 |              1.82 |
| Proposed (Pure Qwen3 Extractor + KBS)    |            2.01 |                  171.7 |              2.18 |
| Proposed (Qwen3 + Ontology Linker + KBS) |            2.01 |                  177.7 |              2.37 |
| Ablation: Regex Extractor + KBS          |            1    |                   68.2 |              0.85 |
| Ablation: Gold Facts + KBS + Qwen3 Verb. |            1    |                   73.6 |              0.9  |

## 3. Per-CQ Accuracy (%) Breakdown

| CQ   |   Baseline 1: LLM only |   Baseline 2: LLM + RAG |   Proposed (Pure Qwen3 Extractor + KBS) |   Proposed (Qwen3 + Ontology Linker + KBS) |   Ablation: Regex Extractor + KBS |   Ablation: Gold Facts + KBS + Qwen3 Verb. |
|------|------------------------|-------------------------|-----------------------------------------|--------------------------------------------|-----------------------------------|--------------------------------------------|
| CQ1  |                  33.33 |                   33.33 |                                    0    |                                      33.33 |                             33.33 |                                        100 |
| CQ2  |                  33.33 |                   33.33 |                                   33.33 |                                      66.67 |                             66.67 |                                        100 |
| CQ3  |                  66.67 |                   66.67 |                                    0    |                                     100    |                             66.67 |                                        100 |
| CQ4  |                  66.67 |                   66.67 |                                    0    |                                      33.33 |                            100    |                                        100 |
| CQ5  |                  33.33 |                   33.33 |                                    0    |                                      33.33 |                             66.67 |                                        100 |
| CQ6  |                  33.33 |                   66.67 |                                   66.67 |                                      66.67 |                             66.67 |                                        100 |

## 4. Confusion Matrices (Sampling Runs: Ground Truth Rows × Predicted Cols)

### Baseline 1: LLM only
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      24 |         0 |                   0 |           0 |
| ILLEGAL           |      24 |         0 |                   0 |           0 |
| INSUFFICIENT_DATA |       6 |         0 |                   0 |           0 |

### Baseline 2: LLM + RAG
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      24 |         0 |                   0 |           0 |
| ILLEGAL           |      24 |         0 |                   0 |           0 |
| INSUFFICIENT_DATA |       3 |         0 |                   3 |           0 |

### Proposed (Pure Qwen3 Extractor + KBS)
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |       3 |         0 |                  21 |           0 |
| ILLEGAL           |       6 |         0 |                  18 |           0 |
| INSUFFICIENT_DATA |       0 |         0 |                   6 |           0 |

### Proposed (Qwen3 + Ontology Linker + KBS)
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      15 |         0 |                   9 |           0 |
| ILLEGAL           |       3 |         9 |                  12 |           0 |
| INSUFFICIENT_DATA |       0 |         0 |                   6 |           0 |

### Ablation: Regex Extractor + KBS
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      21 |         0 |                   3 |           0 |
| ILLEGAL           |       3 |        12 |                   9 |           0 |
| INSUFFICIENT_DATA |       0 |         3 |                   3 |           0 |

### Ablation: Gold Facts + KBS + Qwen3 Verb.
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      24 |         0 |                   0 |           0 |
| ILLEGAL           |       0 |        24 |                   0 |           0 |
| INSUFFICIENT_DATA |       0 |         0 |                   6 |           0 |

## 5. Pipeline Diagnostics (Guardrail On vs Off & Ontology Linker)

| Configuration                            |   Guardrail Fallback % |   Task-Type Match % |   Avg Linker Fills |   Raw Verb Acc % (No Guard) | Raw Verb Expl % -> Guarded Expl %   |
|------------------------------------------|------------------------|---------------------|--------------------|-----------------------------|-------------------------------------|
| Proposed (Pure Qwen3 Extractor + KBS)    |                   0    |               61.11 |                0   |                       18.06 | 18.06 -> 18.06                      |
| Proposed (Qwen3 + Ontology Linker + KBS) |                   1.39 |               61.11 |                1.5 |                       55.56 | 55.56 -> 55.56                      |
| Ablation: Regex Extractor + KBS          |                   0    |              100    |                3.5 |                       66.67 | 66.67 -> 66.67                      |
| Ablation: Gold Facts + KBS + Qwen3 Verb. |                   0    |              100    |                0   |                      100    | 100.0 -> 100.0                      |
