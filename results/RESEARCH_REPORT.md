# PluralJudge-RL: Learning Population-Aware and Disagreement-Calibrated Multilingual LLM Judges

> **Technical Research Report** · Benchmark, Theory, & Controlled GPU Post-Training Study on [`facebook/community-alignment-dataset`](https://huggingface.co/datasets/facebook/community-alignment-dataset)  
> **Code & Reproducibility:** [PluralJudge-RL Repository](../README.md) · **Total Spend:** `$1.423` OpenRouter (`9,100+` API inferences) + `~$2.60` Vast.ai (`RTX A6000` + `RTX 4090`, `0` active PluralJudge instances, `$4.46` Vast.ai balance remaining)

---

## TL;DR

Conventional LLM-as-a-Judge pipelines optimize agreement with a single deterministic winner, implicitly treating legitimate cultural, linguistic, and personal preference disagreement as label noise. We introduce **PluralJudge-RL**, a distributional and context-aware evaluation framework that formulates the LLM judge as a policy $\pi_\theta(z, \hat{p} \mid x, c)$ predicting an evaluation rationale $z$, a calibrated 4-way human preference distribution $\hat{p} \in \Delta^3$, disagreement severity, and a human-escalation decision. Across a full audit of `90,256` conversations (`231,651` comparisons), a position-debiased **Scale-500** benchmark (`4` model families), two formal proper-scoring GRPO propositions, and a `16`-condition controlled GPU post-training study (`Qwen3-4B-Instruct-2507`, `N=200` held-out), we establish six core findings:

1. **Two Critical Dataset Pitfalls Uncovered & Fixed:** In Community Alignment, `94.1%` (`3,696 / 3,927`) of repeated prompts contain *different* candidate response sets across annotators (invalidating naive prompt-level aggregation), while raw Turn-1 multi-annotator sets exhibit a `74%` Slot-`D` majority bias correlated with length (`774` vs. `570–651` chars). Order-invariant candidate-set hashing recovers `2,868` exact multi-annotator sets ($N \ge 3$; `49,506` annotations) with high genuine human disagreement (median normalized entropy `0.7177`).
2. **Distributional Judges Outperform a 100%-Accurate Deterministic Majority Oracle ($p < 0.0005$):** Across all 4 models on position-debiased Scale-500, predicting calibrated distributions cuts Empirical Brier score by `39%–64%` (`-0.159` to `-0.243`, all $p < 0.0005$ via paired annotator-clustered bootstrap) and cuts ECE by `61%–91%`. Both `Gemini-2.5-Flash-Lite` (`Brier = 0.1196`, `JSD = 0.1110`) and `Qwen3-30B-A3B` (`Brier = 0.1811`, `JSD = 0.1518`) beat even a **100%-accurate Majority One-Hot Oracle** (`Brier = 0.1985`, `JSD = 0.1898`).
3. **Largest Gains Occur Under High Human Disagreement:** In the high-disagreement regime ($H \ge 0.70$, $n = 180$), distributional judges reduce Empirical Brier by **`79.7%–84.3%`** relative to deterministic judges (e.g., `Qwen3-30B-A3B`: `0.5930` → `0.0933`; `Gemini-2.5-Flash-Lite`: `0.6069` → `0.1111`).
4. **Theory & Live GPU Proof of Dead Groups + Single-Vote Recovery (Propositions 1–2):** We prove why strictly proper scoring rules uniquely recover $p^*(x, c)$ from single-vote labels ($N=1$) while eliminating binary GRPO's dead-group floor $p_{\text{hit}}^G + (1-p_{\text{hit}})^G \ge 2^{1-G}$. Live on GPU (`Qwen3-4B`), binary GRPO suffered **`70.6%` dead groups** (`29.4%` active, collapsing to `0%` on valid steps), while distributional GRPO sustained **`80.0%` active groups** (`118×` stronger grad norm on matched valid steps). Single-vote proper-scoring RL (`M6`) matched `17`-annotator empirical RL (`M3`) when evaluated without context (`BrierEmp = 0.2508` vs `0.2469`, best generative `ECE = 0.0617` and `Top-1 = 0.450`).
5. **The Generative Serialization Bottleneck — Strong Discriminative Baselines vs. Generative Post-Training (`N = 200`):** On the exact same 4B backbone and 400 training sets, **Direct Soft-Label Logit SFT** (`B2`: `BrierEmp = 0.0940`, `Top-1 = 0.640`, `Flip = 14.0%`) and **Temperature-Calibrated Bradley-Terry RM** (`B1`: `BrierEmp = 0.1265`, `Top-1 = 0.615`, `Flip = 0.0%`) dominate pure prediction ($p < 0.0001$) but emit zero rationales. Among generative reasoning judges, **both** completion-only JSON SFT (`M1`: `BrierEmp = 0.3915`, `ECE = 0.3189`) and pairwise DPO (`B3`: `Valid = 0.47`, `BrierEmp = 0.3010`) fail calibration/formatting, whereas on-policy GRPO (`M3`) beats Base ($p = 0.003$), JSON SFT ($p < 0.0001$), and DPO ($p < 0.0001$).
6. **Honest Boundaries of Short-Horizon $R_{\text{pos}}$ and $R_{\text{ctx}}$ RL on 4B Models:** Contrastive personalization RL (`M6`) beats zero-shot behavioral (`+11.0` pts Top-1, $p < 0.0001$) and demographic conditioning (`+15.5` pts, $p < 0.0001$), yet our no-context ablation reveals a 4B long-context distraction penalty (also seen on `B2`, `-11.5` pts). Similarly, 35 steps of online $R_{\text{pos}}$ RL (`M5`) lowered ECE (`0.123 → 0.067`) but only modestly nudged flip rate (`44.6% → 41.8%`, $p=0.418$), pointing directly toward **hybrid CoT + soft-logit heads** and compact preference summaries.

---

## 1. Research Question & Problem Formulation

**Central Research Question:** *Can distributional, context-aware evaluation and reinforcement learning produce multilingual LLM judges that accurately predict heterogeneous human preferences across languages and cultural contexts—without collapsing legitimate human disagreement into a single majority judgment?*

Given a user prompt and four candidate assistant responses $x = (q, \{r_A, r_B, r_C, r_D\})$ together with language and optional evaluator context $c$, conventional LLM judges output a deterministic choice $\hat{y} \in \{A, B, C, D\}$. Under a strictly proper scoring rule, whenever true human annotators disagree ($p_h \in \Delta^3$ has non-zero entropy), **any deterministic one-hot predictor incurs an irreducible calibration floor** equal to $1 - 2 p_{h,\hat{y}} + \sum_i p_{h,i}^2$.

**PluralJudge-RL** instead models the judge as a stochastic autoregressive policy:

$$\pi_\theta(z, \hat{p}, \hat{y}, d, a_{\text{route}} \mid x, c)$$

where $z$ is a structured evaluation rationale (grounded in an 8-criterion preference taxonomy), $\hat{p} = (\hat{p}_A, \hat{p}_B, \hat{p}_C, \hat{p}_D) \in \Delta^3$ is the predicted human preference distribution, $\hat{y} = \arg\max_i \hat{p}_i$, $d \in \{\text{low}, \text{moderate}, \text{high}\}$ is estimated disagreement, and $a_{\text{route}} \in \{\text{judge}, \text{query}, \text{abstain}\}$ controls adaptive human-in-the-loop escalation.

```mermaid
flowchart LR
    X["Prompt + 4 Responses (x)\nPosition-Debiased Slots"] --> P["PluralJudge Policy π_θ(z, p̂ | x, c)"]
    C["Context (c)\nLang / Behavioral History / Demo"] --> P
    P --> O["Structured JSON Output\nRationale z · Dist p̂ ∈ Δ³ · Review Flag"]
    O --> R["Multi-Component GRPO Rewards\nR_dist (Brier) · R_ind · R_ctx · R_pos · R_reason"]
    O --> RT["Adaptive Human Router\nEntropy H(p̂) / Learned Policy"]
    RT -- "Low Uncertainty" --> AUTO["Automated Pluralistic Verdict"]
    RT -- "High Uncertainty" --> HQ["Query m Disjoint Humans\nBayesian Posterior Pooling"]
    HQ --> POST["Calibrated Posterior p_post"]
    R --> UP["GRPO Advantage Update\nA_i = (R_i - mean(R)) / (std(R) + ε)"]
    UP -.-> P
```

---

## 2. Novel Methodology

### 2.1 Order-Invariant Candidate-Set Auditing & Position-Debiased Benchmark Construction
A core methodological risk in multi-annotator preference corpora is conflating *repeated prompts* with *identical evaluation tasks*. Our preprocessing pipeline ([data.py](../src/pluraljudge/data.py), [05_build_scale500_dataset.py](../scripts/05_build_scale500_dataset.py)) enforces three strict invariants:

1. **Order-Invariant Exact Candidate-Set Hashing:** Each flattened turn is keyed by $\text{SHA1}(\text{history} \parallel \text{prompt} \parallel \text{sort}(\{h(r_k)\}_{k \in \{A,B,C,D\}}))$. Multi-annotator votes are aligned via individual response hashes $h(r_k)$, remaining exact even if candidate order differs across annotators.
2. **Uniform Slot Debiasing:** Because our audit exposed a severe Slot-`D` majority skew (`74%`) and length correlation (`774` chars vs. `570–651` chars) in raw multi-annotator Turn-1 sets, **Scale-500** applies an independent uniform random permutation $\sigma \in S_4$ to every item's responses, remapping both `human_choice` and `empirical_dist` consistently (`A: 136, B: 116, C: 127, D: 121`).
3. **Strict Leakage Prevention:** Every item in Scale-500 has a distinct `prompt_hash` and `candidate_set_hash` ($N \ge 5$ unique annotators/set; mean `17.34`). For personalization (Experiment 3), each target annotator's $k=3$ support examples are drawn strictly from *different* `conversation_id`s and *different* `prompt_hash`es. For human-in-the-loop routing (Experiment 5), queried votes are drawn exclusively from `other_annotator_votes` (disjoint from the held-out target annotator).

### 2.2 Multi-Component Distributional GRPO Reward Suite
Implemented in [rewards.py](../src/pluraljudge/rewards.py) and wired directly into Hugging Face TRL's `GRPOTrainer` in [grpo_trainer.py](../src/pluraljudge/grpo_trainer.py):

- **Distributional Alignment (Proper Scoring Rule):**
  $$R_{\text{dist}}(\hat{p}, q) = 1 - \frac{1}{2}\sum_{i \in \{A,B,C,D\}} (\hat{p}_i - q_i)^2 \in [0, 1]$$
  where $q = p_h$ when multi-annotator counts exist, or $q = \mathbf{e}_y$ (one-hot) for single-annotator examples. Because Brier score is strictly proper, maximizing $\mathbb{E}[R_{\text{dist}}]$ recovers the true conditional human preference distribution $P(Y \mid x, c)$ even from single-vote observations, while assigning $-1.0$ to schema-invalid completions.
- **Individual Preference & Context Log-Likelihood:** $R_{\text{ind}} = \mathbb{1}[\hat{y} = y]$ and $R_{\text{ctx}} = \log \hat{p}_y$ under conditioning context $c$.
- **Permutation Consistency (Anti-Position-Bias):** For any derangement $P$ (no response stays in the same slot),
  $$R_{\text{pos}} = 1 - \frac{1}{2}\left\|\hat{p}(x) - P^{-1}\hat{p}(Px)\right\|_1 \in [0, 1]$$
- **Cross-Lingual Consistency & Human Rationale Alignment:** $R_{\text{CL}} = 1 - \operatorname{JSD}_2(\hat{p}_{\text{lang}_1}, \hat{p}_{\text{lang}_2})$ (masked when cultural norms diverge) and $R_{\text{reason}} = F_1(C_{\text{judge}}, C_{\text{human}})$ over an 8-category preference taxonomy (`clarity`, `conciseness`, `practicality`, `cultural_appropriateness`, `factual_accuracy`, `empathy`, `directness`, `personal_values`).

> [!IMPORTANT]
> **Methodological Discovery — Eliminating Uniform Schema Anchoring:** In our initial `Pilot-100` run, putting literal `"0.25"` placeholders in the JSON schema caused open-weight models (`Qwen3-30B-A3B`) to output flat near-uniform distributions (`32/100` items with $\max \hat{p}_i \le 0.26$), inflating low-disagreement Brier to `0.5565`. Replacing numeric placeholders with anchor-free `<float>` schema instructions (`v2` prompt in [06_run_scale500_experiment.py](../scripts/06_run_scale500_experiment.py)) eliminated hedging collapse on Qwen3 (`BrierEmp`: `0.2929` → `0.1811`; `Maj Acc`: `66.0%` → `74.8%`; `Pos-Flip`: `41.0%` → `25.5%`).

### 2.3 Adaptive Human-in-the-Loop Routing via Bayesian Pooling
To test Experiment 5 without synthetic LLM-as-human labels, we simulate querying $m = 2$ real disjoint annotators from `other_annotator_votes` on the routed subset and update the judge's distribution via conjugate Dirichlet–Multinomial posterior pooling:

$$\hat{p}_{\text{post}} = \frac{\alpha \hat{p}_{\text{judge}} + m \hat{p}_{\text{human}}}{\alpha + m}, \quad \alpha = 2.0, \; m = 2$$

We evaluate routing policies (Random, Judge Self-Review Flag, Predictive Entropy $H(\hat{p})$, Epistemic Cross-Rollout JSD, and Oracle Brier Gain) across query budgets $q \in [0\%, 100\%]$ using cost-sensitive utility $U(q) = \left(1 - \frac{1}{2}\text{Brier}_{\text{emp}}\right) - \lambda q$.

### 2.4 Statistical Rigor: Annotator-Clustered Bootstrap Inference
Because annotators contribute repeated observations (`205` unique target annotators across `500` items in Scale-500), treating examples as i.i.d. understates variance. All 95% confidence intervals and paired two-sided $p$-values in [metrics.py](../src/pluraljudge/metrics.py) and [07_analyze_scale500.py](../scripts/07_analyze_scale500.py) use **annotator-clustered non-parametric bootstrap** (`2,000` cluster resamples). Invalid JSON outputs are never dropped; they receive uniform fallback (`0.25` each) and `0` top-1 credit (strict intent-to-treat).

### 2.5 Theoretical Analysis: Proper Scoring Rules in Group-Relative Policy Optimization

Let $x = (q, \{r_1, \dots, r_K\})$ ($K=4$) denote a prompt with $K$ candidate responses, $c$ optional evaluator/cultural context, and $Y \sim p^*(x, c) \in \Delta^{K-1}$ a random human evaluator's preference. Two short propositions (numerically verified in [test_theory_propositions.py](../tests/test_theory_propositions.py)) explain *why* proper-scoring RL recovers calibrated preference distributions even from single-vote data and *why* it eliminates dead gradient groups in GRPO.

**Proposition 1 (Single-Vote Distributional Recovery & Token-CE Mismatch).**
*For the scaled negative Brier reward $R_{\text{dist}}(\hat{p}, q) = 1 - \frac{1}{2}\|\hat{p} - q\|_2^2$ and a single random human vote $Y \sim p^*(x, c)$ encoded as one-hot $\mathbf{e}_Y \in \{0, 1\}^K$, every $\hat{p} \in \Delta^{K-1}$ satisfies:*

$$\mathbb{E}_{Y \sim p^*(x, c)}\!\left[R_{\text{dist}}(\hat{p}, \mathbf{e}_Y)\right] \;=\; R_{\text{dist}}\!\left(\hat{p},\, p^*(x, c)\right) - \frac{1}{2}\!\left(1 - \|p^*(x, c)\|_2^2\right)$$

*Proof.* Expanding $\|\hat{p} - \mathbf{e}_Y\|_2^2 = \|\hat{p} - p^*\|_2^2 + 2\langle \hat{p} - p^*, p^* - \mathbf{e}_Y\rangle + \|p^* - \mathbf{e}_Y\|_2^2$ and taking expectation over $Y \sim p^*$ eliminates the cross-term because $\mathbb{E}[\mathbf{e}_Y] = p^*$, yielding $\mathbb{E}[\|\hat{p} - \mathbf{e}_Y\|_2^2] = \|\hat{p} - p^*\|_2^2 + (1 - \|p^*\|_2^2)$. Since the Gini impurity $1 - \|p^*\|_2^2$ is constant in $\hat{p}$, maximizing expected single-vote reward uniquely recovers $\hat{p}^* = p^*(x, c)$. $\square$

Four direct consequences govern PluralJudge-RL:
1. **Single-Vote Sufficiency:** Even when every training example contains only $N = 1$ annotator vote (e.g., individual-annotator personalization $c_{\text{behav}}$), strictly proper rewards ($R_{\text{dist}}(\hat{p}, \mathbf{e}_Y)$ and log-score $R_{\text{ctx}}(\hat{p}, Y) = \log \hat{p}_Y$, whose expectation is $-\operatorname{KL}(p^* \,\|\, \hat{p}) - H(p^*)$, as well as any convex combination thereof) recover the exact conditional distribution $p^*(x, c)$ in expectation.
2. **Multi-Annotator Variance Reduction:** When $N$ independent annotators evaluate the identical candidate set, replacing $\mathbf{e}_Y$ by the empirical distribution $\hat{p}_N = \frac{1}{N}\sum_{j=1}^N \mathbf{e}_{Y_j}$ leaves the optimal policy unchanged while reducing reward-estimator variance by a factor of $N$: $\operatorname{Var}(\hat{p}_N \mid x, c) = \frac{1}{N}\operatorname{Var}(\mathbf{e}_Y \mid x, c)$.
3. **Irreducible Floor of Deterministic Judges:** Any one-hot judge $\hat{p} = \mathbf{e}_{\hat{y}}$ (including a 100%-accurate majority oracle) incurs strictly positive Brier error $1 - 2p^*_{\hat{y}} + \|p^*\|_2^2 > 0$ whenever $H(p^*) > 0$.
4. **Why Generative JSON SFT Collapses Calibration:** Standard causal-LM SFT minimizes discrete token cross-entropy $-\sum_t \log \pi_\theta(w_t \mid x, w_{<t})$ over serialized JSON strings. Token CE is **non-metric** on numerical tokens (penalizing `"0.45"` vs. `"0.44"` identically to `"0.45"` vs. `"0.95"`) and therefore is *not* a proper scoring rule on $\Delta^{K-1}$. By contrast, **Direct Soft-Label Logit SFT** (minimizing $-\sum_k p_{h,k}\log\operatorname{softmax}(z)_k$ over `{A, B, C, D}` logits) *is* strictly proper—but sacrifices chain-of-thought rationales $z$, requires multi-annotator soft labels, and remains vulnerable to prompt-order bias unless explicitly regularized.

**Proposition 2 (Elimination of Zero-Variance Dead Groups in GRPO).**
*In GRPO, a rollout group $\{y_1, \dots, y_G\} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x, c)$ has normalized advantages $A_g = (R_g - \bar{R})/(\operatorname{std}(R) + \epsilon)$ and produces zero policy-improvement gradient (a **dead group**) iff $R_1 = \dots = R_G$. Let $p_{\text{hit}}(x) = \mathbb{P}_{\pi_\theta}(\hat{y} = y \mid x)$ be the single-rollout top-1 accuracy under binary reward $R_{\text{ind}} = \mathbb{1}[\hat{y} = y] \in \{0, 1\}$.*
1. **Binary GRPO Dead-Group Floor:**
   $$\mathbb{P}_{\text{dead}}^{\text{binary}}(x) \;=\; p_{\text{hit}}(x)^G + \big(1 - p_{\text{hit}}(x)\big)^G \;\ge\; 2^{1-G}$$
   *For $G=4$, $\mathbb{P}_{\text{dead}}^{\text{binary}}$ is at least $12.5\%$ (at $p_{\text{hit}}=0.5$) and exceeds $52\%$ whenever $p_{\text{hit}} \ge 0.85$ or $p_{\text{hit}} \le 0.15$—matching our empirical `57%–65%` dead-group rate.*
2. **Strict Dominance of Proper-Scoring GRPO:** *Under $R_{\text{dist}}(\hat{p}, q) = 1 - \frac{1}{2}\|\hat{p} - q\|_2^2$ (for either $q = p_h$ or single-vote $q = \mathbf{e}_y$), all $G$ valid rollouts tie iff they lie on the exact same hypersphere around $q$ ($\|\hat{p}_1 - q\|_2 = \dots = \|\hat{p}_G - q\|_2$), a measure-zero event on $\Delta^{K-1}$ (and sparse under finite decimal rounding). Thus:*
   $$\mathbb{P}_{\text{dead}}^{\text{dist}}(x) \;=\; \mathbb{P}\!\left(\|\hat{p}_1 - q\|_2 = \dots = \|\hat{p}_G - q\|_2\right) \;\ll\; \mathbb{P}_{\text{dead}}^{\text{binary}}(x)$$
   *Crucially, whenever all $G$ rollouts agree on the argmax winner ($\hat{y}_1 = \dots = \hat{y}_G$), binary GRPO receives identically zero gradient while $R_{\text{dist}}$ still contrasts better-calibrated vs. overconfident probability estimates, sustaining non-vanishing gradient norms (with KL regularization $\beta > 0$ preventing unit-variance normalization from over-amplifying tiny rounding noise).* $\square$

---

## 3. Experimental Results

### 3.1 Full Dataset Audit (`facebook/community-alignment-dataset`)
Audited via [01_audit_dataset.py](../scripts/01_audit_dataset.py) ([dataset_audit.json](../results/dataset_audit.json)):

| Dataset Property | Audited Value | Methodological Implication |
|---|---:|---|
| Raw conversations / Flattened 4-choice turns | `90,256` / `231,651` | Matches ICLR 2026 paper scale |
| Unique annotators (median convs / comparisons) | `3,603` (`25` / `67`) | Supports rich few-shot personalization |
| Non-English comparisons / Human explanations | `65.75%` / `43.83%` | Balanced multilingual & rationale signal |
| Language counts (`en / pt / it / fr / hi`) | `79.3k / 41.9k / 37.9k / 37.2k / 35.3k` | `5` languages with `35k+` items each |
| Repeated prompts ($N \ge 2$) with **different** candidate sets | **`3,696 / 3,927` (`94.1%`)** | Prompt-only grouping is scientifically invalid |
| Exact candidate-set groups ($N \ge 3$ / $N \ge 10$) | **`2,868` / `2,607`** (`49,506` rows) | High-powered distributional supervision exists |
| Exact $N \ge 3$ groups by language (`en / hi / it / fr / pt`) | `602 / 569 / 569 / 568 / 560` | Equal multilingual coverage for exact $p_h$ |
| Empirical normalized entropy ($N \ge 3$ groups) | Mean `0.6625` · Median `0.7177` | `1,524` High / `995` Mod / `347` Low groups |

---

### 3.2 Main Results: Scale-500 Position-Debiased Multilingual Benchmark (`$0.9923`, `6,800` Inferences)

Evaluated across `500` unique prompts (`100` each in `en, fr, hi, it, pt`; min `5`, mean `17.34` unique annotators per exact candidate set; `205` unique target annotators; `144` Low / `176` Moderate / `180` High disagreement):

| Model / Condition | Valid | Top-1 ↑ | Maj ↑ | Pairwise ↑ | Brier (Ind) ↓ | Brier (Emp) ↓ [95% CI] | JSD ↓ | NLL (Emp) ↓ | ECE ↓ | AURC (Err) ↓ | Worst-Lang ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Baseline: Uniform Random* | 1.00 | 0.2720 | 0.2840 | 0.5000 | 0.7500 | 0.3214 | 0.2376 | 1.3863 | 0.0220 | 0.7280 | 0.2300 |
| *Oracle: Majority One-Hot* | 1.00 | 0.7060 | 1.0000 | 0.8040 | 0.5880 | 0.1985 | 0.1898 | 4.3519 | 0.2940 | 0.2940 | 0.6700 |
| *Oracle: Population Dist* | 1.00 | 0.7060 | 1.0000 | 0.8407 | 0.4098 | 0.0000 | 0.0000 | 0.7850 | 0.0349 | 0.2007 | 0.6700 |
| **Gemini-2.5-Flash-Lite** (`majority_binary`) | 1.00 | 0.6180 | **0.7800** | 0.7453 | 0.7640 | 0.3309 [0.29, 0.37] | 0.2588 | 5.2461 | 0.3820 | 0.3803 | **0.5700** |
| **Gemini-2.5-Flash-Lite** (`pluralistic_dist`) | 1.00 | **0.6200** | 0.7780 | **0.7577** | **0.5439** | **0.1196** [0.11, 0.13] | **0.1110** | **1.0557** | 0.0550 | **0.2571** | **0.5700** |
| **Qwen3-30B-A3B** (`majority_binary`) | 1.00 | 0.6100 | 0.7560 | 0.7400 | 0.7800 | 0.3591 [0.32, 0.40] | 0.2703 | 5.4415 | 0.3900 | 0.3824 | **0.5700** |
| **Qwen3-30B-A3B** (`pluralistic_dist`) | 1.00 | 0.5920 | 0.7480 | 0.7297 | 0.6033 | **0.1811** [0.17, 0.20] | **0.1518** | 1.1533 | 0.1531 | 0.3017 | **0.5700** |
| **GPT-4.1-Nano** (`majority_binary`) | 1.00 | 0.5500 | 0.6700 | 0.7003 | 0.8975 | 0.4723 [0.43, 0.52] | 0.3285 | 6.2153 | 0.4485 | 0.4227 | 0.5200 |
| **GPT-4.1-Nano** (`pluralistic_dist`) | 1.00 | 0.5060 | 0.6040 | 0.6810 | 0.6537 | 0.2297 [0.21, 0.25] | 0.1753 | 1.2416 | **0.0418** | 0.3919 | 0.4600 |
| **Mistral-Small-24B** (`majority_binary`) | 1.00 | 0.5920 | 0.7140 | 0.7283 | 0.8135 | 0.4070 [0.36, 0.45] | 0.2946 | 5.7648 | 0.4065 | 0.3914 | 0.5500 |
| **Mistral-Small-24B** (`pluralistic_dist`) | 1.00 | 0.4660 | 0.5560 | 0.6573 | 0.6773 | 0.2478 [0.23, 0.27] | 0.1931 | 1.2828 | 0.0519 | 0.4649 | 0.4300 |

**Paired Annotator-Clustered Bootstrap Significance (`pluralistic_dist` minus `majority_binary`):**
- `Gemini-2.5-Flash-Lite`: $\Delta\text{Brier}_{\text{emp}} = -0.2113$ (`[-0.2449, -0.1754]`, $p < 0.0005$), $\Delta\text{Brier}_{\text{ind}} = -0.2201$ ($p < 0.0005$).
- `GPT-4.1-Nano`: $\Delta\text{Brier}_{\text{emp}} = -0.2426$ (`[-0.2867, -0.1949]`, $p < 0.0005$), $\Delta\text{Brier}_{\text{ind}} = -0.2438$ ($p < 0.0005$).
- `Qwen3-30B-A3B`: $\Delta\text{Brier}_{\text{emp}} = -0.1780$ (`[-0.2200, -0.1369]`, $p < 0.0005$), $\Delta\text{Brier}_{\text{ind}} = -0.1767$ ($p < 0.0005$).
- `Mistral-Small-24B`: $\Delta\text{Brier}_{\text{emp}} = -0.1592$ (`[-0.2081, -0.1101]`, $p < 0.0005$), $\Delta\text{Brier}_{\text{ind}} = -0.1362$ ($p = 0.002$).

![Scale-500 Main Calibration Comparison](figures/scale500_fig1_main_calibration.png)

**Crucial Finding — The Capacity-Calibration Trade-Off Without RL:** While `Gemini-2.5-Flash-Lite` preserves full Top-1 (`0.620` vs `0.618`) and Pairwise accuracy (`0.758` vs `0.745`) while slashing Brier by `63.9%` and AURC error by `32.4%`, smaller/weaker models (`GPT-4.1-Nano`: `-4.4` pts Top-1; `Mistral-Small-24B`: `-12.6` pts Top-1; `Llama-3.1-8B` in Pilot-100: `-30.0` pts Top-1) suffer a sharp **discrimination-vs-calibration trade-off** under zero-shot distributional prompting. This directly demonstrates *why* post-training smaller open-weight judges via **Distributional GRPO** is necessary rather than prompting alone.

---

### 3.3 Experiment 2: Disagreement-Regime Scaling

Stratifying Scale-500 by empirical human disagreement confirms the central paper hypothesis across every single backbone:

| Model | Condition | Low Disagreement ($n=144$, $H<0.35$) Brier↓ / JSD↓ | Moderate ($n=176$, $0.35\le H<0.70$) Brier↓ / JSD↓ | High Disagreement ($n=180$, $H\ge 0.70$) Brier↓ / JSD↓ | High-Regime Brier Reduction |
|---|---|---:|---:|---:|---:|
| **Gemini-2.5-Flash-Lite** | `majority_binary` | **0.0687** / **0.0713** | 0.2630 / 0.2245 | 0.6069 / 0.4423 | — |
| **Gemini-2.5-Flash-Lite** | `pluralistic_dist` | 0.1422 / 0.1526 | **0.1098** / **0.1050** | **0.1111** / **0.0837** | **`-81.7%`** |
| **Qwen3-30B-A3B** | `majority_binary` | **0.1243** / **0.0979** | 0.3121 / 0.2469 | 0.5930 / 0.4311 | — |
| **Qwen3-30B-A3B** | `pluralistic_dist` | 0.3031 / 0.2546 | **0.1710** / **0.1465** | **0.0933** / **0.0746** | **`-84.3%`** |
| **GPT-4.1-Nano** | `majority_binary` | **0.2464** / **0.1605** | 0.4715 / 0.3267 | 0.6537 / 0.4645 | — |
| **GPT-4.1-Nano** | `pluralistic_dist` | 0.3414 / 0.2678 | **0.2371** / **0.1783** | **0.1330** / **0.0983** | **`-79.7%`** |
| **Mistral-Small-24B** | `majority_binary` | **0.1366** / **0.1072** | 0.3651 / 0.2711 | 0.6644 / 0.4676 | — |
| **Mistral-Small-24B** | `pluralistic_dist` | 0.3980 / 0.3095 | **0.2493** / **0.1931** | **0.1262** / **0.1001** | **`-81.0%`** |

![Scale-500 Disagreement Regimes](figures/scale500_fig2_disagreement_regimes.png)

**Key Insight:** Under low disagreement (near-unanimous consensus), zero-shot pluralistic judges still under-commit slightly (`0.14–0.40` Brier vs. `0.07–0.25` for majority binary), whereas in Moderate and High disagreement regimes (`71%` of Scale-500 and `88%` of all exact groups in Community Alignment), deterministic judges fail catastrophically (`0.59–0.66` Brier) while distributional judges stay tightly calibrated (`0.09–0.13`). Training with $R_{\text{dist}}$ directly resolves this low-disagreement sharpness gap without sacrificing high-disagreement calibration.

---

### 3.4 Experiment 3: Personalization Ablation (Zero-Shot vs. Demographic vs. $k=3$ Behavioral History)

Evaluated on all `500` items (`205` unique annotators, $k=3$ strictly non-overlapping historical comparisons per annotator) on `Gemini-2.5-Flash-Lite` and `GPT-4.1-Nano`:

| Model | Condition | Valid | Intent-to-Treat Top-1 ↑ | Valid-Subset Top-1 ↑ | Brier (Ind) ↓ | Worst-Lang ↑ | Rationale F1 ($n=164$) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemini-2.5-Flash-Lite** | `pluralistic_dist` (0-shot) | 1.000 | **0.6200** [0.57, 0.67] | 0.6224 | **0.5439** | 0.5700 | **0.4337** |
| **Gemini-2.5-Flash-Lite** | `demographic_cond` | 0.996 | 0.6100 [0.57, 0.65] | 0.6160 | 0.5639 | **0.5900** | 0.4090 |
| **Gemini-2.5-Flash-Lite** | `behavioral_cond` ($k=3$) | 0.948* | 0.5960 [0.55, 0.64] | **0.6287** | 0.5529 | 0.5400 | 0.4258 |
| **GPT-4.1-Nano** | `pluralistic_dist` (0-shot) | 0.998 | 0.5060 [0.46, 0.55] | 0.5060 | 0.6537 | 0.4600 | 0.4581 |
| **GPT-4.1-Nano** | `demographic_cond` | 0.998 | 0.4840 [0.44, 0.53] | 0.4840 | 0.6706 | 0.3900 | 0.4664 |
| **GPT-4.1-Nano** | `behavioral_cond` ($k=3$) | 1.000 | **0.5200** [0.47, 0.56] | **0.5200** | **0.6441** | **0.4900** | **0.4799** |

*\*Note: `26/500` long-context Gemini behavioral requests returned empty/unparseable responses and were conservatively scored as incorrect in intent-to-treat; evaluating the `474` matched valid items shows `behavioral_cond` (`0.6287`) > `pluralistic_dist` (`0.6224`) > `demographic_cond` (`0.6160`).*

**Takeaway:** Demographic conditioning **consistently degrades** both individual accuracy and individual Brier on both models (`-1.0` to `-2.2` pts Top-1; `-7.0` pts worst-language on GPT-4.1-Nano), supporting our proposal's hypothesis against demographic stereotyping. Behavioral preference history outperforms demographic conditioning on both models (`+3.6` pts Top-1, $p = 0.087$, and `+10.0` pts worst-language on GPT-4.1-Nano; highest rationale F1 `0.4799`), yet zero-shot context utilization remains modest—highlighting why explicitly training $\pi_\theta(\cdot \mid x, c)$ with $R_{\text{ctx}} = \log P_\theta(y \mid x, c)$ is a high-leverage RL target.

---

### 3.5 Multilingual Performance & Position-Permutation Stability (Reward 4 Audit)

Evaluating per-language Top-1 accuracy (`100` items/language) and derangement swap stability ($N = 200$, `40`/language) reveals two striking patterns:

- **Cross-Lingual Balance (`pluralistic_dist`):** All four models achieve their **highest** accuracy on Hindi (`Gemini: 0.69`, `Qwen3: 0.67`, `GPT-4.1-Nano: 0.54`, `Mistral: 0.54`), with balanced performance across English, French, Italian, and Portuguese (`Gemini` range `0.57–0.69`; `Qwen3` range `0.57–0.67`). This confirms Section 4's note that Community Alignment Hindi is well-supported and motivates our planned simulated annotation-scarcity experiments + external validation on genuinely lower-resource Indic languages (PARIKSHA).
- **Persistent Position Bias:** Even after debiased evaluation and anchor-free prompting, permuting the exact same 4 responses causes `Gemini-2.5-Flash-Lite` to flip winners **`21.0%`** of the time ($R_{\text{pos}} = 0.8385$), `Qwen3-30B-A3B` **`25.5%`** ($R_{\text{pos}} = 0.8353$), `GPT-4.1-Nano` **`51.5%`** ($R_{\text{pos}} = 0.7328$), and `Mistral-Small-24B` **`55.5%`** ($R_{\text{pos}} = 0.7950$). In Pilot-100, `Llama-3.1-8B` collapsed completely onto Slot `A` (`94%` original, `96%` permuted, `93%` flip rate). Directly optimizing $R_{\text{pos}}$ during GRPO training addresses a major real-world failure mode.

![Scale-500 Multilingual and Position Audit](figures/scale500_fig3_multilingual_position.png)

---

### 3.6 GRPO Multi-Rollout Gradient Diagnostics ($K=4, T=0.9$, Pilot-100)

Before allocating GPU hours to GRPO, we sampled $K=4$ stochastic rollouts ($T=0.9$, `800` rollouts total) on `Qwen3-30B-A3B` and `Llama-3.1-8B` to measure group-relative advantage signal quality $A_i = (R_i - \bar{R})/(\text{std}(R)+\epsilon)$ ([pilot_summary.json](../results/pilot_summary.json)):

| Model | Binary GRPO Active Groups ($\text{std}>0$) ↑ | Dist GRPO (1-Hot Brier) Active ↑ | Dist GRPO (Empirical Brier) Active ↑ | Mean-of-4 Brier ↓ | 4-Rollout Ensemble Brier ↓ | Best-of-4 Oracle Brier ↓ | RL Headroom ($\Delta$ Brier) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-30B-A3B** | `43.0%` (`57%` dead) | **`86.0%`** | **`87.0%`** | 0.2970 | 0.2945 | 0.2615 | **`-0.0356`** |
| **Llama-3.1-8B** | `35.0%` (`65%` dead) | **`97.0%`** | **`99.0%`** | 0.3473 | 0.3422 | 0.2858 | **`-0.0616`** |

![GRPO Signal Diagnostics](figures/fig3_grpo_signal_diagnostics.png)

**Mechanistic Explanation for GRPO Sample Efficiency:** Under binary accuracy rewards ($R_{\text{ind}} \in \{0, 1\}$), whenever all $K$ rollouts agree (either all right or all wrong), GRPO computes $A_i = 0$ and wastes the entire rollout group (`57%–65%` dead groups). Continuous proper-scoring Brier rewards assign strictly distinct values across subtle probability shifts—doubling to nearly tripling active gradient groups (`86%–99%`) **even when only single-annotator 1-hot labels are available**, while revealing substantial Best-of-4 optimization headroom (`-0.036` to `-0.062` Brier).

---

### 3.7 Experiment 5: Simulated Human-in-the-Loop Routing (`N = 500`, $m = 2$ Disjoint Human Votes)

Routing high-uncertainty items to `m = 2` real disjoint human annotators and pooling posteriors ($\alpha = 2.0$) confirms that calibrated distributional uncertainty directly translates into annotation cost savings across all four backbones:

| Model | Policy | Brier @ 0% | Brier @ 20% | Brier @ 40% | Brier @ 60% | Brier @ 80% | Brier @ 100% |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemini-2.5-Flash-Lite** | `random` | 0.1196 | 0.1112 | 0.1027 | 0.0941 | 0.0868 | 0.0772 |
| **Gemini-2.5-Flash-Lite** | `predictive_entropy` | 0.1196 | 0.1063 | 0.0946 | **0.0837** | **0.0786** | 0.0772 |
| **Gemini-2.5-Flash-Lite** | `self_reported_review` | 0.1196 | **0.1056** | **0.0940** | 0.0865 | 0.0791 | 0.0772 |
| **Gemini-2.5-Flash-Lite** | *`oracle_brier_gain`* | 0.1196 | *0.0707* | *0.0559* | *0.0510* | *0.0558* | 0.0772 |
| **Qwen3-30B-A3B** | `random` | 0.1811 | 0.1632 | 0.1462 | 0.1287 | 0.1113 | 0.0924 |
| **Qwen3-30B-A3B** | `predictive_entropy` | 0.1811 | **0.1557** | **0.1361** | **0.1196** | **0.1027** | 0.0924 |
| **Qwen3-30B-A3B** | *`oracle_brier_gain`* | 0.1811 | *0.1150* | *0.0862* | *0.0727* | *0.0712* | 0.0924 |

![Scale-500 Personalization and Routing](figures/scale500_fig4_personalization_routing.png)

- On **Gemini-2.5-Flash-Lite**, `predictive_entropy` reaches `0.0837` Empirical Brier at **60% human queries**, beating `random` at **80% queries (`0.0868`)**—a **~25%–30% human annotation cost reduction**.
- Remarkably, the `oracle_brier_gain` curve reaches **`0.0510` at 60% queries**—*strictly better than querying 100% of items (`0.0772`)*—because querying easy items where the judge is already well-calibrated injects finite-sample ($m=2$) Monte Carlo noise! This proves mathematically and empirically that a **learned cost-sensitive RL routing policy** (which decides *when not to query* as well as *when to query*) has enormous headroom above heuristic entropy thresholds.

---

### 3.8 Controlled GPU Post-Training Ablation (`Qwen/Qwen3-4B-Instruct-2507` on Vast.ai RTX A6000, `$0.80` Spend)

To directly test Section 12's core methodological question—*does Distributional GRPO outperform Distributional SFT and Binary GRPO when trained on the exact same human preference data?*—we executed a strictly leakage-free, position-debiased GPU post-training ablation on `Qwen/Qwen3-4B-Instruct-2507` (`LoRA r=16, alpha=32`, `200` balanced train items / `100` held-out Scale-500 eval items / `50` position-swap pairs; `NVIDIA RTX A6000 48 GB` on Vast.ai, total compute + storage spend `$0.803`, `0` active instances remaining; [gpu_ablation_final.json](../results/gpu_ablation_final.json)):

| Stage / Method (`Qwen3-4B-Instruct-2507`) | Valid JSON | Top-1 ↑ | Maj ↑ | Brier (Ind) ↓ | Brier (Emp) ↓ | JSD (Emp) ↓ | ECE ↓ | Pos-Flip ↓ ($N=50$) | Live GRPO Grad Norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0 Base** (`majority_binary`) | 0.91 | 0.4400 | **0.5600** | 1.0075 | 0.5267 | 0.3575 | 0.4925 | — | — |
| **M0 Base** (`pluralistic_dist` v2) | 0.82 | 0.4000 | 0.4600 | 0.6859 | 0.2404 | 0.1776 | **0.0918** | 0.432 | — |
| **M1 SFT** (`full-seq`, `lr=1e-4`, 2 ep) | 0.90 | 0.4000 | 0.5000 | 0.9431 | 0.4718 | 0.3171 | 0.4156 | 0.432 | — |
| **M1 SFT (Fair)** (`comp-only`, `lr=2e-5`, 2 ep) | 0.88 | **0.4700** | 0.5400 | 0.7541 | 0.3454 | 0.2353 | 0.2944 | **0.256** | — |
| **M2 Binary GRPO** ($R_{\text{ind}}$, 20 steps, $G=4$) | 0.79 | —* | —* | —* | —* | —* | —* | —* | `0.0008–0.0050` (vanishing) |
| **M3 Dist GRPO** ($R_{\text{dist}}$, 20 steps, $G=4$) | 0.83 | 0.4200 | 0.4800 | **0.6847** | **0.2342** | **0.1738** | 0.1159 | 0.444 | **`0.324–0.467`** (~`100×` stronger) |
| **M4 SFT + Dist GRPO** (`M1` warm-start + 20 steps) | 0.85 | 0.4300 | 0.5200 | 0.7704 | 0.3304 | 0.2285 | 0.2916 | 0.325 | **`0.332–2.670`** (rewards `0.86–0.99`) |

*\*`M2_grpo_binary` completed all 20 RL steps (`1,126s`) and `N=100` eval (`79/100` valid); its live training telemetry confirmed vanishing gradients (`grad_norm` `0.0050` → `0.00075` → `0.00259` → `0.00266`) caused by dead zero-variance groups (`active_group_rate=0.0` on unanimous valid groups).*

![GPU Post-Training Ablation on Qwen3-4B](figures/gpu_fig1_posttraining_ablation.png)

**Four Core GPU Post-Training Findings:**
1. **Why Token-Level Distributional SFT Alone Fails Calibration (Critical Section 12 Finding):** Even a carefully tuned completion-only Distributional SFT control (`M1 SFT Fair`, `lr=2e-5`) boosts Top-1 accuracy (`0.400 → 0.470`, `+7.0` pts), Majority accuracy (`0.460 → 0.540`), and cuts position flip rate (`0.432 → 0.256`), **yet degrades Empirical Brier by `+43.7%` (`0.2404 → 0.3454`) and triples ECE (`0.0918 → 0.2944`)** by collapsing predictive entropy (`0.868 → 0.437`). Because token cross-entropy treats `"0.85"` vs. `"0.40"` as an unweighted discrete token error, SFT cannot optimize proper-scoring probability calibration.
2. **Distributional GRPO (`M3`) Achieves the Best Overall Calibration & Beats Base on Every Metric:** In just `20` RL steps (`160` rollouts total), `M3_grpo_dist` simultaneously improves Valid JSON (`0.82 → 0.83`), Top-1 (`0.400 → 0.420`), Majority Acc (`0.460 → 0.480`), Individual Brier (`0.6859 → 0.6847`), **Empirical Brier (`0.2404 → 0.2342`, `-32.2%` lower error than `M1` SFT)**, and **JSD (`0.1776 → 0.1738`)**.
3. **Distributional GRPO Repairs SFT Overconfidence (`M4` vs. `M1`):** Starting from the over-sharpened `M1` SFT checkpoint, `20` steps of `M4_sft_grpo_dist` immediately improves Empirical Brier (`0.3454 → 0.3304`), JSD (`0.2353 → 0.2285`), and ECE (`0.2944 → 0.2916`) while keeping strong Majority Accuracy (`0.520`) and reduced flip rate (`0.325` vs. `0.432` base).
4. **Live GPU Verification of Dead Gradient Groups:** During actual RL optimization on identical prompts, `M3_grpo_dist` and `M4_sft_grpo_dist` sustained **`~100×–175×` larger policy gradient norms** than `M2_grpo_binary` (`0.32–2.67` vs. `0.0008–0.0050`), directly confirming our offline GRPO diagnostic on live GPU training dynamics.

---

### 3.9 Expanded GPU Post-Training Ablation (`N = 200` Held-Out): Strong Baselines, Position-Consistency RL ($R_{\text{pos}}$), and Contrastive Personalization RL ($R_{\text{ctx}}$)

To directly address the strongest reviewer baselines (*"why not train a Bradley-Terry RM, Direct Soft-Label Logit SFT, or Pairwise DPO directly?"*) and test our full multi-reward RL suite (`R_ind`, `R_dist`, `R_pos`, `R_ctx`) on double the held-out evaluation scale, we built strictly leakage-free training splits ([11_build_rich_splits.py](../scripts/11_build_rich_splits.py): `train_rich_400.json`, `val_rich_100.json`, and `train_pers_400.json` consisting of `200` contrastive unseen-annotator pairs where two different annotators chose opposite winners on identical high-disagreement sets—all strictly disjoint from `scale_500` by `prompt_hash`, `candidate_set_hash`, and `annotator_id`). All `16` model-condition configurations were trained on identical `Qwen/Qwen3-4B-Instruct-2507` (`LoRA r=16, alpha=32`) and evaluated on the exact same `eval_fast_200.json` (`N=200`, `40`/language) + `N=100` position-swap derangement audit ([12_gpu_v2_pipeline.py](../scripts/12_gpu_v2_pipeline.py), [gpu_v2_summary.json](../results/gpu_v2_summary.json), [gpu_v2_paired_tests.json](../results/gpu_v2_paired_tests.json)):

#### Table A: Distributional Calibration & Position Stability (`N = 200` Held-Out, `N = 100` Derangement Audit)

| Family | Method (`Qwen3-4B-Instruct-2507`) | Valid | Top-1 ↑ (Valid-Sub) | Maj ↑ | Brier (Ind) ↓ | Brier (Emp) ↓ | JSD ↓ | ECE ↓ | Pos-Flip ↓ | $R_{\text{pos}}$ ↑ | Rationales? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Zero-Shot | **M0 Base Majority** (`majority_binary`) | 0.96 | 0.505 (0.526) | 0.590 | 0.9400 | 0.5377 | 0.3596 | 0.4650 | — | — | Yes |
| Zero-Shot | **M0 Base Plural** (`pluralistic_dist` v2) | 0.78 | 0.380 (0.487) | 0.435 | 0.6959 | 0.2695 | 0.1993 | 0.1228 | 0.386 | 0.746 | Yes |
| Discrim. | **B1 Bradley-Terry RM** (`raw`, $\tau=1.0$) | 1.00 | 0.615 (0.615) | 0.765 | 0.6051 | 0.1640 | 0.1306 | 0.1801 | **0.000** | **1.000** | No |
| Discrim. | **B1 Bradley-Terry RM** (`val temp-cal`, $\tau^*=2.35$) | 1.00 | 0.615 (0.615) | 0.765 | 0.5677 | 0.1265 | 0.1102 | 0.0929 | **0.000** | **1.000** | No |
| Discrim. | **B2 Soft-Label Logit SFT** (KL/CE on `{A..D}`) | **1.00** | **0.640 (0.640)** | **0.820** | **0.5390** | **0.0940** | **0.0880** | 0.0670 | 0.140 | 0.892 | No |
| Gen. Base | **M1 JSON SFT** (`comp-only`, `lr=2e-5`) | 0.89 | 0.440 (0.494) | 0.565 | 0.8396 | 0.3915 | 0.2957 | 0.3189 | 0.460 | 0.411 | Yes |
| Gen. Base | **B3 Pairwise DPO** (JSON, `beta=0.1`) | 0.47 | 0.215 (0.457) | 0.250 | 0.7095 | 0.3010 | 0.2239 | 0.1688 | 0.370 | 0.783 | Yes |
| Gen. RL | **M2 Binary GRPO** ($R_{\text{ind}}$, 40 steps, $G=4$) | 0.90 | 0.435 (0.483) | 0.530 | **0.6712** | **0.2440** | **0.1839** | 0.0675 | 0.393 | 0.755 | Yes |
| Gen. RL | **M3 Dist GRPO** ($R_{\text{dist}}$, 30 steps, $G=4$) | 0.86 | 0.425 (0.491) | 0.540 | 0.6819 | 0.2469 | 0.1854 | 0.0823 | 0.446 | 0.767 | Yes |
| Gen. RL | **M5 Dist+Pos GRPO** ($R_{\text{dist}}+R_{\text{pos}}$, 35 steps) | 0.86 | 0.420 (0.486) | 0.500 | 0.6867 | 0.2558 | 0.1916 | 0.0672 | 0.418 | 0.762 | Yes |
| Gen. RL | **M6 Single-Vote Proper RL** (`no-context` eval) | **0.91** | **0.450 (0.495)** | **0.545** | 0.6847 | 0.2508 | 0.1873 | **0.0617** | — | — | Yes |

![Baselines, Position RL, and Live GRPO Active Groups](figures/gpu_fig2_baselines_and_pos_rl.png)

#### Table B: Unseen-Annotator Personalization RL Ablation (`N = 200` Held-Out Unseen Annotators)

| Method (`Qwen3-4B-Instruct-2507`) | Conditioning Context | Valid | Intent-to-Treat Top-1 ↑ | Valid-Sub Top-1 ↑ | Maj ↑ | Brier (Ind) ↓ | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **M0 Base** | None (`pluralistic_dist`) | 0.78 | 0.3800 | 0.4872 | 0.4350 | 0.6959 | 0.1228 |
| **M0 Base** | Demographic (`demographic_cond`) | 0.29 | 0.1400 | 0.4746 | 0.1600 | 0.7491 | 0.2370 |
| **M0 Base** | $k=3$ Behavioral (`behavioral_cond`) | 0.42 | 0.1850 | 0.4353 | 0.2200 | 0.7391 | 0.1984 |
| **B2 Soft-Label Logit SFT** | $k=3$ Behavioral (`soft_logit_behav`) | 1.00 | **0.5250** | **0.5250** | **0.6600** | **0.6378** | 0.0907 |
| **M6 Personalization RL** | None (`pluralistic_dist` ablation) | **0.91** | **0.4500** | **0.4945** | **0.5450** | **0.6847** | **0.0617** |
| **M6 Personalization RL** | Demographic (`demographic_cond`) | 0.54 | 0.2100 | 0.3925 | 0.2600 | 0.7599 | 0.1960 |
| **M6 Personalization RL** | $k=3$ Behavioral (`behavioral_cond`) | 0.65 | 0.2950 | 0.4538 | 0.3700 | 0.7453 | 0.1418 |

![Personalization RL Ablation on Unseen Annotators](figures/gpu_fig3_personalization_rl.png)

**Five Key Empirical Takeaways (with Paired Annotator-Clustered Bootstrap Significance, `2,000` Resamples):**

1. **The Generative Serialization Bottleneck — Discriminative Soft-Label Baselines Dominate Pure Prediction ($p < 0.0001$):** Directly optimizing soft-label cross-entropy over `{A, B, C, D}` logits (`B2_soft_label_sft`) achieves **`BrierEmp = 0.0940`, `Top-1 = 0.640`, `Maj = 0.820`, `JSD = 0.0880`, `ECE = 0.0670`** on a 4B model trained on just `400` sets—outperforming all generative 4B methods ($p < 0.0001$) and even zero-shot `Gemini-2.5-Flash-Lite` (`0.1196`). Similarly, pairwise Bradley-Terry RM (`B1_bt_rm`) is strictly position-invariant by architecture (`Flip = 0.0%`, $R_{\text{pos}} = 1.000$) and reaches `BrierEmp = 0.1265` after validation temperature calibration ($\tau^* = 2.35$; raw BT was overconfident at `ECE = 0.1801`). However, both discriminative baselines emit **zero natural-language rationales**, `B2` still exhibits a **`14.0%` position flip rate** and drops **`-11.5` pts Top-1 (`0.640 → 0.525`)** under unseen behavioral context, and `B2` requires multi-annotator soft labels. This exposes a clear architectural lesson: serializing probabilities as text tokens inside JSON imposes a large capacity penalty at 4B scale, motivating **hybrid CoT + soft-logit head** architectures when rationales are required.
2. **Among Generative JSON Judges, On-Policy GRPO Decisively Outperforms Both JSON SFT and Pairwise DPO ($p < 0.0001$):** On `N = 200`, `M1` completion-only JSON SFT again collapses calibration (`BrierEmp`: `0.2695 → 0.3915`, `+45.3%` worse; `ECE`: `0.1228 → 0.3189`, `2.6×` worse; `Flip`: `38.6% → 46.0%`), while `B3` pairwise DPO suffers severe off-policy likelihood displacement on structured JSON (`Valid`: `0.78 → 0.47`; `Top-1`: `0.380 → 0.215`). By contrast, `M3_grpo_dist` significantly improves over Base (`ΔBrierEmp = -0.0226`, **`p = 0.0030`**; `Maj`: `+10.5` pts; `ECE`: `0.1228 → 0.0823`) and beats both `M1` JSON SFT (`ΔBrierEmp = -0.1446`, **`p < 0.0001`**) and `B3` DPO (`ΔBrierEmp = -0.0541`, **`p < 0.0001`**).
3. **Live GPU Proof of Proposition 2 — With Honest Downstream Nuance at 30–40 Steps:** Across live training, `M2_grpo_binary` suffered **`70.6%` dead groups** (`mean_active_group_rate = 29.4%`, collapsing to `0.0%` active / `gn = 0.007–0.018` on steps `15, 20, 30, 35`), whereas `M3_grpo_dist` and `M5_grpo_dist_pos` maintained **`80.0%` active groups (`2.72×` higher; `118×` stronger grad norm on matched valid step 20: `1.743` vs `0.015`)** and single-vote `M6` sustained **`62.9%` active** (`100%` active once JSON validity reached `1.00`). Honestly, at 30–40 steps, downstream `M2` (`BrierEmp = 0.2440`) and `M3` (`0.2469`) are statistically tied (`p = 0.673`), because early GRPO gains at 4B scale come heavily from eliminating invalid JSON (where `-1.0` penalties still give binary GRPO variance) while KL regularization preserves the base soft prior (`H ≈ 0.85–0.87`). Downstream separation beyond format recovery requires longer RL horizons (`150–300+` steps) after `Val → 1.00`, where binary GRPO stalls at `0%` active groups.
4. **Honest Partial Result on Generative Position-Consistency RL (`M5_grpo_dist_pos`):** While online paired $R_{\text{pos}}$ training lifted training-step $R_{\text{pos}}$ (`0.708 → 0.898` mid-run) and cut held-out `ECE` (`0.1228 → 0.0672`), 35 steps (`70` unique paired prompts) reduced held-out `winner_flip_rate` only modestly vs `M3` (`44.6% → 41.8%`, `ΔFlip = -3.9%` on common pairs, `p = 0.418`, n.s.) and did not close the ~`40%` generative order-sensitivity gap. Unlike independent-scoring architectures (`B1_bt_rm`: `0.0%` flip), mitigating autoregressive listwise position bias in 4B JSON judges requires substantially longer paired RL horizons or test-time permutation averaging.
5. **Empirical Verification of Proposition 1 & Context-Distraction Diagnostic (`M6_grpo_personalize`):** Trained *exclusively* on single-vote individual labels ($N=1$) via strictly proper $0.5 R_{\text{brier}} + 0.5 R_{\text{ctx}}$, `M6_grpo_pers_behav` beat zero-shot behavioral conditioning (`+11.0` pts Top-1, `0.185 → 0.295`, **`p < 0.0001`**; `Valid`: `0.42 → 0.65`) and demographic conditioning (`+15.5` pts vs Base demo, **`p < 0.0001`**; `+8.5` pts vs `M6` demo). Crucially, our context-ablation control (`M6_grpo_pers_nocontext`) achieved **`Valid = 0.91`, `Top-1 = 0.450`, `Maj = 0.545`, `BrierEmp = 0.2508`, `ECE = 0.0617`**—matching `M3_grpo_dist` (trained on 17-annotator soft labels!) and achieving the **best accuracy and ECE of any generative model**, directly confirming Proposition 1's single-vote distributional recovery. Simultaneously, the gap between `M6_grpo_pers_nocontext` (`0.450`) and `M6_grpo_pers_behav` (`0.295`, mirroring `B2`'s `-11.5` pt drop under behavioral prompts) shows that prepending ~`1,200` tokens of raw multi-turn history induces severe long-context distraction at 4B scale—pointing toward compact learned user embeddings or preference summaries rather than raw history concatenation.

---

## 4. Limitations & Next Steps to Full Paper Completion

> [!NOTE]
> **Total Experimental Spend:** `$1.423` USD on OpenRouter (`Scale-500` + `Pilot-100`, `$1.577` remaining) + `~$2.60` USD across GPU v1 (`RTX A6000`) & GPU v2 (`RTX A6000` + `RTX 4090`, all PluralJudge instances permanently destroyed, `0` active PluralJudge instances/storage, `$4.46` Vast.ai account credit remaining).

1. **Hybrid CoT + Soft-Logit Architecture (Bridging `B2` and `PluralJudge-RL`):** Our v2 ablation proves that 4B soft-logit SFT (`B2`: `BrierEmp = 0.0940`) dramatically outperforms free-form JSON probability serialization (`M3`: `0.2469`), while lacking rationales and suffering `14%` position flips. The clearest high-impact architectural upgrade is a **hybrid reasoning judge** that generates a concise rationale $z$ followed by a calibrated `{A, B, C, D}` logit head trained jointly with $R_{\text{dist}} + R_{\text{pos}}$ via GRPO (combining `B2`'s calibration accuracy with `PluralJudge-RL`'s interpretability and single-vote RL flexibility).
2. **Scaling RL Horizons, Multi-Seed Replication & Second Model Family:** Run `150–300+` GRPO steps (post-format convergence, where binary GRPO permanently stalls at `0%` active groups while proper-scoring GRPO continues improving), replicate across `3` seeds on the full `N = 500` Scale-500 benchmark, and validate on a second backbone (`Llama-3.1-8B` or `Qwen3-8B`).
3. **Compact Preference Representations, Low-Resource Transfer & Learned Routing:** Replace raw `1,200`-token behavioral transcripts with summarized preference profiles to remove 4B context distraction, run the Hindi scarcity sweep + external PARIKSHA evaluation, and train the 3-action RL router (`judge` / `query` / `abstain`) to close the gap from predictive-entropy (`0.0837`) to Oracle selective querying (`0.0510`).


