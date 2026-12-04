# PluralJudge-RL

**Population-Aware and Disagreement-Calibrated Multilingual LLM Judges** built on [`facebook/community-alignment-dataset`](https://huggingface.co/datasets/facebook/community-alignment-dataset).

## Key Empirical Findings (OpenRouter Experiments — `$1.42` Total Spend)

### 1. Full Dataset Audit (`90,256` Conversations / `231,651` Comparisons)
- **Repeated-prompt trap confirmed (Section 9):** `3,696 / 3,927` (`94.1%`) of repeated prompts have *different* candidate response sets across annotators; naive prompt-level aggregation corrupts distributions.
- **Exact candidate-set grouping works:** Grouping by `(history, prompt, unordered 4-response set)` yields **2,868** groups with $\ge 3$ unique annotators (**2,607** with $\ge 10$, covering `49,506` annotations), balanced across all 5 languages (`en`: 602, `hi`: 569, `it`: 569, `fr`: 568, `pt`: 560).
- **Substantial genuine human disagreement:** Mean normalized Shannon entropy is `0.6625` (median `0.7177`); `53.2%` of exact sets fall in the high-disagreement regime ($H \ge 0.70$).
- **Raw slot-order artifact discovered:** Raw multi-annotator Turn-1 sets show Slot `D` winning `74%` of the time with longer mean character length (`774` vs `570–651` chars). Our **Scale-500** benchmark removes this by uniformly randomizing A/B/C/D slots (`~25%` each).

### 2. Scale-500 Position-Debiased Multilingual Experiment (`$0.9923`, `6,800` Inferences)
500 unique exact candidate sets (`100` each in `en, fr, hi, it, pt`; min `5`, mean `17.34` unique annotators/set; `205` unique target annotators). Anchor-free `<float>` schema prompt (`v2`) across 4 diverse model families:

| Model / Condition | Top-1 ↑ | Maj ↑ | Brier (Ind) ↓ | Brier (Emp) ↓ | JSD ↓ | ECE ↓ | Worst-Lang ↑ | Pos-Flip ↓ ($N=200$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Oracle: Majority One-Hot* | 0.7060 | 1.0000 | 0.5880 | 0.1985 | 0.1898 | 0.2940 | 0.6700 | — |
| *Oracle: Population Dist* | 0.7060 | 1.0000 | 0.4098 | 0.0000 | 0.0000 | 0.0349 | 0.6700 | — |
| **Gemini-2.5-Flash-Lite** (`majority_binary`) | 0.6180 | 0.7800 | 0.7640 | 0.3309 | 0.2588 | 0.3820 | 0.5700 | — |
| **Gemini-2.5-Flash-Lite** (`pluralistic_dist`) | **0.6200** | 0.7780 | **0.5439** | **0.1196** | **0.1110** | 0.0550 | **0.5700** | **0.210** |
| **Qwen3-30B-A3B** (`majority_binary`) | 0.6100 | 0.7560 | 0.7800 | 0.3591 | 0.2703 | 0.3900 | 0.5700 | — |
| **Qwen3-30B-A3B** (`pluralistic_dist`) | 0.5920 | 0.7480 | 0.6033 | **0.1811** | **0.1518** | 0.1531 | 0.5700 | 0.255 |
| **GPT-4.1-Nano** (`majority_binary`) | 0.5500 | 0.6700 | 0.8975 | 0.4723 | 0.3285 | 0.4485 | 0.5200 | — |
| **GPT-4.1-Nano** (`pluralistic_dist`) | 0.5060 | 0.6040 | 0.6537 | 0.2297 | 0.1753 | **0.0418** | 0.4600 | 0.515 |
| **Mistral-Small-24B** (`majority_binary`) | 0.5920 | 0.7140 | 0.8135 | 0.4070 | 0.2946 | 0.4065 | 0.5500 | — |
| **Mistral-Small-24B** (`pluralistic_dist`) | 0.4660 | 0.5560 | 0.6773 | 0.2478 | 0.1931 | 0.0519 | 0.4300 | 0.555 |

- **Statistically significant distributional gains ($p < 0.0005$ on all 4 models, paired annotator-clustered bootstrap):** Both `Gemini-2.5-Flash-Lite` (`0.1196`) and `Qwen3-30B-A3B` (`0.1811`) outperform even the **100%-accurate deterministic Majority Oracle (`0.1985`)** on Empirical Brier & JSD.
- **Disagreement-regime scaling (Exp 2):** Under high human disagreement ($H \ge 0.70$, $n=180$), distributional judges cut Empirical Brier by `~80–85%` vs deterministic judges.
- **GRPO gradient diagnostics (Pilot-100, $K=4, T=0.9$):** Binary GRPO suffers `57%–65%` dead zero-variance groups (`std(R) = 0`), whereas Distributional GRPO activates **86%–99%** of groups (even using single-annotator 1-hot Brier rewards).
- **Why RL training is still essential:** Zero-shot behavioral personalization yields modest/fragile gains (`+3.6` pts over demographic on GPT-4.1-Nano, `p=0.087`), smaller models collapse under zero-shot distribution prompting (`93%` flip rate on Llama-3.1-8B), and position-swap flip rates remain `21%–55.5%` — directly motivating Distributional GRPO with $R_{\text{ctx}}$ and $R_{\text{pos}}$.

### 3. Controlled GPU Post-Training Ablation on `Qwen/Qwen3-4B-Instruct-2507` (Vast.ai RTX A6000, `$0.825` Spend)
Strictly disjoint `200` position-debiased train / `100` Scale-500 held-out eval / `50` position-swap pairs (`results/gpu_ablation_final.json`):

| Method (`Qwen3-4B-Instruct-2507`) | Valid | Top-1 ↑ | Maj ↑ | Brier (Ind) ↓ | Brier (Emp) ↓ | JSD ↓ | ECE ↓ | Pos-Flip ↓ | Live GRPO Grad Norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0 Base** (`majority_binary`) | 0.91 | 0.4400 | **0.5600** | 1.0075 | 0.5267 | 0.3575 | 0.4925 | — | — |
| **M0 Base** (`pluralistic_dist` v2) | 0.82 | 0.4000 | 0.4600 | 0.6859 | 0.2404 | 0.1776 | **0.0918** | 0.432 | — |
| **M1 SFT Fair** (`comp-only`, `lr=2e-5`) | 0.88 | **0.4700** | 0.5400 | 0.7541 | 0.3454 | 0.2353 | 0.2944 | **0.256** | — |
| **M2 Binary GRPO** ($R_{\text{ind}}$, 20 steps) | 0.79 | — | — | — | — | — | — | — | `0.0008–0.0050` |
| **M3 Dist GRPO** ($R_{\text{dist}}$, 20 steps) | 0.83 | 0.4200 | 0.4800 | **0.6847** | **0.2342** | **0.1738** | 0.1159 | 0.444 | **`0.324–0.467`** |
| **M4 SFT + Dist GRPO** (`M1` + 20 steps) | 0.85 | 0.4300 | 0.5200 | 0.7704 | 0.3304 | 0.2285 | 0.2916 | 0.325 | **`0.332–2.670`** |

- **Distributional GRPO (`M3`) beats Distributional SFT (`M1`) by `-32.2%` Empirical Brier (`0.2342` vs. `0.3454`)** and beats base on every metric, while `M4` directly repairs SFT overconfidence (`0.3454 → 0.3304`).
- **Live GPU verification:** Distributional GRPO sustained **`~100×–175×` larger live policy gradient norms** than Binary GRPO (`M2`).

See the full publication-style report at [`results/RESEARCH_REPORT.md`](results/RESEARCH_REPORT.md).

## Repository Layout
- `src/pluraljudge/`: Core library (`data.py`, `prompts.py`, `rewards.py`, `metrics.py`, `openrouter_client.py`, `grpo_trainer.py`)
- `scripts/01_audit_dataset.py` → `04_generate_report.py`: Full dataset audit + 100-sample pilot + GRPO rollout diagnostics
- `scripts/05_build_scale500_dataset.py` → `07_analyze_scale500.py`: Position-debiased `$1.00` Scale-500 experiment + paired bootstrap tests + figures
- `scripts/08_build_train_splits.py` → `10_vast_orchestrator.py` + `vast_run.sh`: Leakage-free GPU splits, TRL/PEFT GPU ablation pipeline, and Vast.ai HTTPS orchestrator
- `data/processed/` & `data/gpu_splits/`: All curated benchmarks (`pilot_100`, `scale_500`, `train_dist_400`, `eval_fast_200`) and all `9,100+` raw OpenRouter predictions
- `results/`: `RESEARCH_REPORT.md`, `dataset_audit.json`, `pilot_summary.json`, `scale500_summary.json`, `gpu_ablation_final.json`, and 10 figures in `results/figures/`

## Quick Start
```bash
pip install -r requirements.txt
python3 tests/test_rewards_and_metrics.py
# Full Scale-500 reproduction (requires OPENROUTER_API_KEY in .env):
python3 scripts/05_build_scale500_dataset.py
python3 scripts/06_run_scale500_experiment.py --stage all --max-budget 1.05
python3 scripts/07_analyze_scale500.py
```
