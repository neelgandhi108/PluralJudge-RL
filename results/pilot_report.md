# PluralJudge-RL: 100-Sample Multilingual OpenRouter Pilot Report

**Pilot Scope:** 100 leakage-free Turn-1 examples stratified equally across 5 languages (English, French, Hindi, Italian, Portuguese; 20 per language), each backed by exact multi-annotator candidate-set distributions ($N \ge 3$ unique annotators per identical 4-response set) and $k=3$ non-overlapping historical support comparisons per target annotator.

**Total OpenRouter Pilot Spend:** `\$0.3726` USD across `2,300` LLM judge inferences (plus ~`\$0.015` for smoke tests & Devanagari length retries; `$2.61` of `$3.00` budget remaining).

## 1. Full Community Alignment Dataset Audit (Section 9 Verification)

| Metric | Audited Value |
|---|---:|
| Raw conversations | 90,256 |
| Flattened 4-choice turn comparisons | 231,651 |
| Unique annotators | 3,603 |
| Median conversations / comparisons per annotator | 25 / 67 |
| Non-English comparisons | 65.75% |
| Comparisons with human feedback explanation | 43.83% |
| Repeated prompts ($N\ge2$) with **different** candidate sets | 3,696 / 3,927 (94.1%) |
| Exact candidate-set groups ($N\ge3$ / $N\ge10$ unique annotators) | 2,868 / 2,607 |
| Total annotations in exact candidate-set groups ($N\ge3$) | 49,506 |
| Empirical normalized Shannon entropy ($N\ge3$ groups) | Mean `0.6625`, Median `0.7177` |
| Disagreement regime breakdown ($N\ge3$ groups) | High: 1,524 | Moderate: 995 | Low: 347 |

## 2. Main Pilot Results Table (All 100 Samples)

| Model / Condition | Valid JSON | Top-1 Acc ↑ | Maj Acc ↑ | Pairwise ↑ | Brier (Ind) ↓ | Brier (Emp) ↓ | JSD (Emp) ↓ | NLL (Emp) ↓ | ECE ↓ | Worst-Lang ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Baseline: uniform_random* | 1.00 | 0.1900 | 0.1700 | 0.5000 | 0.7500 | 0.3209 | 0.2402 | 1.3863 | 0.0600 | 0.1000 |
| *Baseline: oracle_majority_one_hot* | 1.00 | 0.7300 | 1.0000 | 0.8200 | 0.5400 | 0.2155 | 0.1976 | 4.4524 | 0.2700 | 0.6000 |
| *Baseline: oracle_population_dist* | 1.00 | 0.7300 | 1.0000 | 0.8550 | 0.4138 | 0.0000 | 0.0000 | 0.7708 | 0.1058 | 0.6000 |
| **Gemini-2.5-Flash-Lite** — `majority_binary` | 1.00 | 0.6200 [0.53, 0.72] | 0.7500 | 0.7467 | 0.7600 | 0.3470 [0.26, 0.43] | 0.2692 | 5.3612 | 0.3800 | 0.5500 |
| **Gemini-2.5-Flash-Lite** — `pluralistic_dist` | 1.00 | 0.6200 [0.53, 0.72] | 0.7500 | 0.7733 | 0.5096 | 0.1012 [0.08, 0.12] | 0.1025 | 1.0173 | 0.1075 | 0.5500 |
| **Gemini-2.5-Flash-Lite** — `demographic_cond` | 1.00 | 0.6100 [0.52, 0.71] | 0.7200 | 0.7633 | 0.5614 | 0.1500 [0.12, 0.18] | 0.1346 | 1.0988 | 0.1395 | 0.5000 |
| **Gemini-2.5-Flash-Lite** — `behavioral_cond` | 1.00 | 0.6400 [0.54, 0.74] | 0.7700 | 0.7750 | 0.5390 | 0.1498 [0.13, 0.17] | 0.1358 | 1.0987 | 0.1585 | 0.5500 |
| **Gemini-2.5-Flash-Lite** — `hybrid_cond` | 1.00 | 0.6500 [0.56, 0.74] | 0.7500 | 0.7783 | 0.5564 | 0.1490 [0.12, 0.18] | 0.1343 | 1.0946 | 0.1585 | 0.5500 |
| **Qwen3-30B-A3B** — `majority_binary` | 1.00 | 0.6200 [0.52, 0.72] | 0.7400 | 0.7467 | 0.7600 | 0.3564 [0.27, 0.45] | 0.2719 | 5.4260 | 0.3800 | 0.5500 |
| **Qwen3-30B-A3B** — `pluralistic_dist` | 1.00 | 0.5900 [0.49, 0.68] | 0.6600 | 0.6250 | 0.7216 | 0.2929 [0.26, 0.33] | 0.2230 | 1.3363 | 0.3029 | 0.5000 |
| **Qwen3-30B-A3B** — `demographic_cond` | 1.00 | 0.6100 [0.51, 0.71] | 0.6600 | 0.7117 | 0.6470 | 0.2448 [0.21, 0.28] | 0.1953 | 1.2559 | 0.2100 | 0.4500 |
| **Qwen3-30B-A3B** — `behavioral_cond` | 1.00 | 0.5600 [0.46, 0.66] | 0.6500 | 0.6900 | 0.6488 | 0.2366 [0.20, 0.28] | 0.1885 | 1.2465 | 0.1530 | 0.4500 |
| **Qwen3-30B-A3B** — `hybrid_cond` | 1.00 | 0.5700 [0.47, 0.67] | 0.6800 | 0.7017 | 0.6572 | 0.2274 [0.20, 0.26] | 0.1838 | 1.2239 | 0.1495 | 0.5500 |
| **Llama-3.1-8B** — `majority_binary` | 1.00 | 0.5300 [0.44, 0.63] | 0.6100 | 0.6867 | 0.9400 | 0.5334 [0.43, 0.64] | 0.3668 | 6.6487 | 0.4700 | 0.4500 |
| **Llama-3.1-8B** — `pluralistic_dist` | 1.00 | 0.2300 [0.14, 0.32] | 0.2300 | 0.4583 | 0.7740 | 0.3523 [0.31, 0.40] | 0.2563 | 1.4532 | 0.1010 | 0.1500 |
| **Qwen3-30B-A3B** — `4-rollout_ensemble` | 1.00 | 0.4400 | 0.4800 | 0.6633 | 0.7205 | 0.2945 | 0.2236 | 1.3382 | 0.1462 | 0.2000 |
| **Llama-3.1-8B** — `4-rollout_ensemble` | 1.00 | 0.2500 | 0.2300 | 0.4467 | 0.7687 | 0.3422 | 0.2505 | 1.4324 | 0.0724 | 0.1000 |

## 3. Experiment 2: Performance Across Human Disagreement Regimes

| Model / Condition | Low (n=30) Brier↓ / JSD↓ | Moderate (n=35) Brier↓ / JSD↓ | High (n=35) Brier↓ / JSD↓ |
|---|---:|---:|---:|
| Gemini-2.5-Flash-Lite — `majority_binary` | 0.0851 / 0.0746 | 0.2533 / 0.2261 | 0.6653 / 0.4791 |
| Gemini-2.5-Flash-Lite — `pluralistic_dist` | 0.1280 / 0.1477 | 0.0840 / 0.0956 | 0.0954 / 0.0707 |
| Qwen3-30B-A3B — `majority_binary` | 0.1517 / 0.1079 | 0.2045 / 0.1928 | 0.6838 / 0.4917 |
| Qwen3-30B-A3B — `pluralistic_dist` | 0.5565 / 0.4045 | 0.2735 / 0.2188 | 0.0864 / 0.0715 |
| Llama-3.1-8B — `majority_binary` | 0.3112 / 0.1853 | 0.5419 / 0.3783 | 0.7155 / 0.5109 |
| Llama-3.1-8B — `pluralistic_dist` | 0.6747 / 0.4713 | 0.3241 / 0.2454 | 0.1041 / 0.0830 |

## 4. Position-Permutation Consistency Audit (Reward 4)

| Model | Valid Pairs | Mean $R_{\text{pos}}$ ↑ | Median $R_{\text{pos}}$ ↑ | Winner Flip Rate ↓ | Orig Slot Dist (A/B/C/D) |
|---|---:|---:|---:|---:|---|
| Gemini-2.5-Flash-Lite | 100 | 0.8655 | 0.9000 | 0.1600 | 0.05 / 0.02 / 0.06 / 0.87 |
| Qwen3-30B-A3B | 100 | 0.9205 | 0.9500 | 0.4100 | 0.35 / 0.06 / 0.07 / 0.52 |
| Llama-3.1-8B | 100 | 0.8498 | 0.8500 | 0.9300 | 0.94 / 0.00 / 0.00 / 0.06 |

## 5. GRPO Multi-Rollout Diagnostics ($K=4, T=0.9$)

| Model | Binary GRPO Active Groups ↑ | Dist GRPO (1-hot) Active ↑ | Dist GRPO (Emp) Active ↑ | Mean-of-4 Brier ↓ | Ensemble Brier ↓ | Best-of-4 Oracle Brier ↓ | RL Headroom (Δ Brier) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 43.0% | 86.0% | 87.0% | 0.2970 | 0.2945 | 0.2615 | **0.0356** |
| Llama-3.1-8B | 35.0% | 97.0% | 99.0% | 0.3473 | 0.3422 | 0.2858 | **0.0616** |

## 6. Experiment 5: Simulated Human-in-the-Loop Routing ($m=2$ Disjoint Human Votes)

Model: **Qwen3-30B-A3B** (Empirical Brier ↓ at 0%, 20%, 40%, 60%, 100% query budgets):

| Routing Policy | 0% Queries | 20% Queries | 40% Queries | 60% Queries | 100% Queries | Peak Utility ($\lambda=0.05$) |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 0.2929 | 0.2597 | 0.2251 | 0.1904 | 0.1191 | 0.8904 (@ 100%) |
| `predictive_entropy` | 0.2929 | 0.2556 | 0.2209 | 0.1845 | 0.1191 | 0.8949 (@ 90%) |
| `self_reported_review` | 0.2929 | 0.2513 | 0.2172 | 0.1852 | 0.1191 | 0.8925 (@ 90%) |
| `oracle_brier_gain` | 0.2929 | 0.2000 | 0.1463 | 0.1163 | 0.1191 | 0.9118 (@ 60%) |
| `epistemic_rollout_jsd` | 0.2929 | 0.2624 | 0.2235 | 0.1953 | 0.1191 | 0.8904 (@ 100%) |
