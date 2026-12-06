# Evaluation Results — Main 36-Case Benchmark

- **Timestamp**: `2026-12-01T03:52:19`
- **Model**: `Qwen/Qwen3-0.6B` on `cuda` (`torch.bfloat16`)
- **Dataset**: `test_cases.json` (36 cases × 3 sampling + 1 greedy)

## 1. Overall Metrics Comparison

| Configuration                            | Acc % (95% CI)       |   Consist % |   Rule Viol % |   Expl Valid % | Final Loop % (Rep)   | Raw Loop % (Rep / Trunc)   |   Abstain % |   Ext Fail % |
|------------------------------------------|----------------------|-------------|---------------|----------------|----------------------|----------------------------|-------------|--------------|
| Baseline 1: LLM only                     | 36.11 [22.22, 52.78] |      100    |        100    |          30.56 | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |        0    |          0   |
| Baseline 2: LLM + RAG                    | 36.11 [22.22, 52.78] |      100    |        100    |          29.63 | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |        0    |          0   |
| Proposed (Pure Qwen3 Extractor + KBS)    | 30.56 [16.67, 46.3]  |       86.11 |          1.75 |          21.3  | 0.0 (0.0)            | 1.39 (0.0 / 1.39)          |       75.93 |          3.7 |
| Proposed (Qwen3 + Ontology Linker + KBS) | 68.52 [51.85, 82.41] |       91.67 |          0    |          66.67 | 0.0 (0.0)            | 1.39 (0.0 / 1.39)          |       38.89 |          3.7 |
| Ablation: Regex Extractor + KBS          | 100.0 [100.0, 100.0] |      100    |          0    |         100    | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |       11.11 |          0   |
| Ablation: Gold Facts + KBS + Qwen3 Verb. | 100.0 [100.0, 100.0] |      100    |          0    |         100    | 0.0 (0.0)            | 0.0 (0.0 / 0.0)            |       11.11 |          0   |

## 2. Resource Budget & Cost per Run

| Configuration                            |   Avg LLM Calls |   Avg Generated Tokens |   Avg Latency (s) |
|------------------------------------------|-----------------|------------------------|-------------------|
| Baseline 1: LLM only                     |            1    |                   91.8 |              0.77 |
| Baseline 2: LLM + RAG                    |            1    |                   97.8 |              1.77 |
| Proposed (Pure Qwen3 Extractor + KBS)    |            1.99 |                  174   |              1.55 |
| Proposed (Qwen3 + Ontology Linker + KBS) |            1.99 |                  186.9 |              1.72 |
| Ablation: Regex Extractor + KBS          |            1    |                   87   |              0.47 |
| Ablation: Gold Facts + KBS + Qwen3 Verb. |            1    |                   87.3 |              0.55 |

## 3. Per-CQ Accuracy (%) Breakdown

| CQ   |   Baseline 1: LLM only |   Baseline 2: LLM + RAG |   Proposed (Pure Qwen3 Extractor + KBS) |   Proposed (Qwen3 + Ontology Linker + KBS) |   Ablation: Regex Extractor + KBS |   Ablation: Gold Facts + KBS + Qwen3 Verb. |
|------|------------------------|-------------------------|-----------------------------------------|--------------------------------------------|-----------------------------------|--------------------------------------------|
| CQ1  |                  33.33 |                   33.33 |                                    0    |                                     100    |                               100 |                                        100 |
| CQ2  |                  50    |                   50    |                                   11.11 |                                      11.11 |                               100 |                                        100 |
| CQ3  |                  33.33 |                   33.33 |                                   27.78 |                                     100    |                               100 |                                        100 |
| CQ4  |                  50    |                   50    |                                   50    |                                      66.67 |                               100 |                                        100 |
| CQ5  |                  33.33 |                   33.33 |                                   27.78 |                                      50    |                               100 |                                        100 |
| CQ6  |                  16.67 |                   16.67 |                                   66.67 |                                      83.33 |                               100 |                                        100 |

## 4. Confusion Matrices (Sampling Runs: Ground Truth Rows × Predicted Cols)

### Baseline 1: LLM only
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      39 |         0 |                   0 |           0 |
| ILLEGAL           |      57 |         0 |                   0 |           0 |
| INSUFFICIENT_DATA |      12 |         0 |                   0 |           0 |

### Baseline 2: LLM + RAG
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      39 |         0 |                   0 |           0 |
| ILLEGAL           |      57 |         0 |                   0 |           0 |
| INSUFFICIENT_DATA |      12 |         0 |                   0 |           0 |

### Proposed (Pure Qwen3 Extractor + KBS)
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      10 |         0 |                  26 |           3 |
| ILLEGAL           |       1 |        11 |                  44 |           1 |
| INSUFFICIENT_DATA |       0 |         0 |                  12 |           0 |

### Proposed (Qwen3 + Ontology Linker + KBS)
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      23 |         0 |                  13 |           3 |
| ILLEGAL           |       0 |        39 |                  17 |           1 |
| INSUFFICIENT_DATA |       0 |         0 |                  12 |           0 |

### Ablation: Regex Extractor + KBS
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      39 |         0 |                   0 |           0 |
| ILLEGAL           |       0 |        57 |                   0 |           0 |
| INSUFFICIENT_DATA |       0 |         0 |                  12 |           0 |

### Ablation: Gold Facts + KBS + Qwen3 Verb.
| GT \ Pred         |   LEGAL |   ILLEGAL |   INSUFFICIENT_DATA |   FAIL/NONE |
|-------------------|---------|-----------|---------------------|-------------|
| LEGAL             |      39 |         0 |                   0 |           0 |
| ILLEGAL           |       0 |        57 |                   0 |           0 |
| INSUFFICIENT_DATA |       0 |         0 |                  12 |           0 |

## 5. Pipeline Diagnostics (Guardrail On vs Off & Ontology Linker)

| Configuration                            |   Guardrail Fallback % |   Task-Type Match % |   Avg Linker Fills |   Raw Verb Acc % (No Guard) | Raw Verb Expl % -> Guarded Expl %   |
|------------------------------------------|------------------------|---------------------|--------------------|-----------------------------|-------------------------------------|
| Proposed (Pure Qwen3 Extractor + KBS)    |                   4.17 |               65.28 |               0    |                       29.86 | 20.14 -> 20.14                      |
| Proposed (Qwen3 + Ontology Linker + KBS) |                   4.17 |               65.28 |               1.93 |                       68.06 | 65.97 -> 65.97                      |
| Ablation: Regex Extractor + KBS          |                   0    |              100    |               4.44 |                      100    | 100.0 -> 100.0                      |
| Ablation: Gold Facts + KBS + Qwen3 Verb. |                   0    |              100    |               0    |                      100    | 100.0 -> 100.0                      |
