#!/usr/bin/env python3
"""Step 14: Statistical analysis (paired annotator-clustered bootstrap) and publication figures
for the GPU v2 Baselines + Position-RL + Personalization-RL experiments.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.metrics import brier_score, nll_score
from pluraljudge.rewards import LABELS, normalized_jsd, one_hot_dist, reward_position_consistency


def paired_clustered_bootstrap(
    preds_a: Sequence[Dict[str, Any]],
    preds_b: Sequence[Dict[str, Any]],
    item_score_fn: Callable[[Dict[str, Any]], float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired two-sided annotator-clustered bootstrap test for (A - B)."""
    by_idx_b = {r["sample_idx"]: r for r in preds_b}
    clusters: Dict[Any, List[float]] = defaultdict(list)
    diffs: List[float] = []
    for ra in preds_a:
        rb = by_idx_b.get(ra["sample_idx"])
        if rb is None:
            continue
        d = item_score_fn(ra) - item_score_fn(rb)
        diffs.append(d)
        clusters[ra["annotator_id"]].append(d)

    point = float(np.mean(diffs))
    c_list = list(clusters.values())
    m = len(c_list)
    if m < 2:
        return {"diff": round(point, 4), "ci_low": round(point, 4), "ci_high": round(point, 4), "p_value": 1.0, "n_clusters": m}

    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idxs = rng.integers(0, m, size=m)
        vals = [x for idx in idxs for x in c_list[int(idx)]]
        boot[b] = float(np.mean(vals))

    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_le = float(np.mean(boot <= 0.0))
    p_ge = float(np.mean(boot >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "diff": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(p_val, 4),
        "n_clusters": m,
        "n_items": len(diffs),
    }


def _eff_dist(r: Dict[str, Any]) -> Dict[str, float]:
    if r.get("valid"):
        return r.get("pred_dist") or one_hot_dist(r["pred_choice"])
    return {k: 0.25 for k in LABELS}


def _item_brier_emp(r: Dict[str, Any]) -> float:
    return brier_score(_eff_dist(r), r["empirical_dist"])


def _item_brier_ind(r: Dict[str, Any]) -> float:
    return brier_score(_eff_dist(r), one_hot_dist(r["human_choice"]))


def _item_nll_ind(r: Dict[str, Any]) -> float:
    return nll_score(_eff_dist(r), one_hot_dist(r["human_choice"]))


def _item_jsd(r: Dict[str, Any]) -> float:
    return normalized_jsd(_eff_dist(r), r["empirical_dist"])


def _item_top1(r: Dict[str, Any]) -> float:
    return 1.0 if (r.get("valid") and r.get("pred_choice") == r["human_choice"]) else 0.0


def paired_flip_bootstrap(
    res_a: Dict[str, Any],
    res_b: Dict[str, Any],
    perm_map_by_idx: Dict[int, Dict[str, str]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired clustered bootstrap for position winner-flip rate (A - B) and R_pos (A - B)."""
    def _pair_records(res: Dict[str, Any]) -> Dict[int, Tuple[Any, float, float]]:
        orig = {r["sample_idx"]: r for r in res.get("compact_preds", [])}
        out: Dict[int, Tuple[Any, float, float]] = {}
        for pp in res.get("compact_perm_preds", []):
            idx = pp["sample_idx"]
            po = orig.get(idx)
            pmap = perm_map_by_idx.get(idx)
            if not (po and pmap):
                continue
            if po.get("valid") and pp.get("valid") and po.get("pred_dist") and pp.get("pred_dist"):
                fl = 0.0 if pmap.get(pp["pred_choice"]) == po["pred_choice"] else 1.0
                rp = reward_position_consistency(po["pred_dist"], pp["pred_dist"], pmap)
                out[idx] = (po["annotator_id"], fl, rp)
        return out

    pa = _pair_records(res_a)
    pb = _pair_records(res_b)
    common = sorted(set(pa.keys()) & set(pb.keys()))
    if len(common) < 2:
        return {"n_common_pairs": len(common)}

    c_fl: Dict[Any, List[float]] = defaultdict(list)
    c_rp: Dict[Any, List[float]] = defaultdict(list)
    for idx in common:
        aid, fa, ra = pa[idx]
        _, fb, rb = pb[idx]
        c_fl[aid].append(fa - fb)
        c_rp[aid].append(ra - rb)

    def _boot(cdict: Dict[Any, List[float]]) -> Dict[str, float]:
        all_v = [v for vs in cdict.values() for v in vs]
        pt = float(np.mean(all_v))
        cl = list(cdict.values())
        m = len(cl)
        rng = np.random.default_rng(seed)
        boots = np.array([np.mean([v for i in rng.integers(0, m, size=m) for v in cl[int(i)]]) for _ in range(n_bootstrap)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = min(1.0, 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0))))
        return {"diff": round(pt, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "p_value": round(p, 4)}

    return {"n_common_pairs": len(common), "flip_diff": _boot(c_fl), "rpos_diff": _boot(c_rp)}


def make_figures(data: Dict[str, Any], fig_dirs: Sequence[Path]) -> None:
    methods = data["methods"]
    diags = data.get("diagnostics", {})

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # ---------------- Figure 2: Baselines + Distributional & Position RL ----------------
    order_main = [
        ("M0_base_majority", "Base\nMajority", "#94a3b8"),
        ("M0_base_plural", "Base\nPlural", "#64748b"),
        ("B1_bt_rm_raw", "BT RM\n(raw)", "#d97706"),
        ("B1_bt_rm_tempcal", "BT RM\n(temp-cal)", "#f59e0b"),
        ("B2_soft_label_sft", "Soft-Label\nLogit SFT", "#0ea5e9"),
        ("B3_dpo_judge", "Pairwise\nDPO", "#8b5cf6"),
        ("M1_sft_dist_fair", "JSON SFT\n(comp-only)", "#ef4444"),
        ("M2_grpo_binary", "Binary\nGRPO", "#f97316"),
        ("M3_grpo_dist", "Dist GRPO\n(R_dist)", "#10b981"),
        ("M5_grpo_dist_pos", "PluralJudge-RL\n(R_dist+R_pos)", "#047857"),
    ]
    present = [(k, lbl, col) for k, lbl, col in order_main if k in methods]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180)

    # Panel A: Empirical Brier & ECE
    ax = axes[0]
    x = np.arange(len(present))
    briers = [methods[k]["metrics"]["brier_empirical"] for k, _, _ in present]
    b_lo = [methods[k]["metrics"]["brier_empirical"] - methods[k]["brier_empirical_95ci"]["ci_low"] for k, _, _ in present]
    b_hi = [methods[k]["brier_empirical_95ci"]["ci_high"] - methods[k]["metrics"]["brier_empirical"] for k, _, _ in present]
    cols = [c for _, _, c in present]
    bars = ax.bar(x, briers, yerr=[b_lo, b_hi], color=cols, alpha=0.9, capsize=2.5, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in present], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Empirical Brier Score ↓ (95% Clustered CI)")
    ax.set_title("A. Distributional Calibration (N=200 Held-Out)", fontweight="bold")
    for bar, v, hi in zip(bars, briers, b_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, max(v + hi for v, hi in zip(briers, b_hi)) * 1.12)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Position-Swap Winner Flip Rate (%)
    ax = axes[1]
    pos_items = [(k, lbl, col) for k, lbl, col in present if methods[k].get("position_consistency", {}).get("winner_flip_rate") is not None]
    xp = np.arange(len(pos_items))
    flips = [100.0 * methods[k]["position_consistency"]["winner_flip_rate"] for k, _, _ in pos_items]
    bars_p = ax.bar(xp, flips, color=[c for _, _, c in pos_items], alpha=0.9, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l, _ in pos_items], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Position-Swap Winner Flip Rate (%) ↓")
    ax.set_title("B. Position Bias Under Derangement (N=100)", fontweight="bold")
    for bar, v in zip(bars_p, flips):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, max(flips + [45]) * 1.18)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Live GRPO Active Group Rate & Grad Norm (Prop. 2 Verification)
    ax = axes[2]
    for dkey, label, col, ls in [
        ("M2_grpo_binary", "M2 Binary GRPO (R_ind)", "#f97316", "--"),
        ("M3_grpo_dist", "M3 Dist GRPO (R_dist)", "#10b981", "-"),
        ("M5_grpo_dist_pos", "M5 Dist+Pos GRPO (R_dist+R_pos)", "#047857", "-"),
    ]:
        logs = diags.get(dkey, {}).get("step_logs", [])
        if not logs:
            continue
        steps = [r["step"] for r in logs]
        acts = [100.0 * r["active_group_rate"] for r in logs]
        # 5-step moving average for smooth visualization
        win = 5
        sm = np.convolve(acts, np.ones(win) / win, mode="valid")
        ax.plot(steps[win - 1 :], sm, label=f"{label} (mean {np.mean(acts):.0f}%)", color=col, linestyle=ls, linewidth=2.2)
    ax.set_xlabel("GRPO Training Step")
    ax.set_ylabel("Active Group Rate (% std(R)>0, 5-step MA) ↑")
    ax.set_title("C. Live GRPO Active Groups (Prop. 2 Proof)", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", fontsize=8, loc="center right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    for d in fig_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "gpu_fig2_baselines_and_pos_rl.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 3: Personalization RL Ablation ----------------
    order_pers = [
        ("M0_base_plural", "Base\n(No Context)", "#64748b"),
        ("M0_base_demo", "Base\n(Demographic)", "#ef4444"),
        ("M0_base_behav", "Base\n(k=3 Behav)", "#f59e0b"),
        ("B2_soft_label_sft_behav", "Soft-Label SFT\n(k=3 Behav)", "#0ea5e9"),
        ("M6_grpo_pers_nocontext", "M6 Pers-RL\n(No Context)", "#94a3b8"),
        ("M6_grpo_pers_demo", "M6 Pers-RL\n(Demographic)", "#a855f7"),
        ("M6_grpo_pers_behav", "M6 Pers-RL\n(k=3 Behav)", "#059669"),
    ]
    pres_p = [(k, l, c) for k, l, c in order_pers if k in methods]
    if pres_p:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
        xp = np.arange(len(pres_p))
        top1s = [100.0 * methods[k]["metrics"]["top1_accuracy"] for k, _, _ in pres_p]
        br_inds = [methods[k]["metrics"]["brier_individual"] for k, _, _ in pres_p]
        cols_p = [c for _, _, c in pres_p]

        ax = axes[0]
        bars1 = ax.bar(xp, top1s, color=cols_p, alpha=0.9, edgecolor="#1e293b", linewidth=0.6)
        ax.set_xticks(xp)
        ax.set_xticklabels([l for _, l, _ in pres_p], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel("Individual Top-1 Accuracy (%) ↑")
        ax.set_title("A. Unseen-Annotator Personalization Accuracy (N=200)", fontweight="bold")
        for bar, v in zip(bars1, top1s):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_ylim(0, max(top1s + [55]) * 1.16)
        ax.grid(axis="y", alpha=0.25)

        ax = axes[1]
        bars2 = ax.bar(xp, br_inds, color=cols_p, alpha=0.9, edgecolor="#1e293b", linewidth=0.6)
        ax.set_xticks(xp)
        ax.set_xticklabels([l for _, l, _ in pres_p], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel("Individual Brier Score ↓ (Proper Scoring Rule)")
        ax.set_title("B. Individual Probability Calibration (N=200)", fontweight="bold")
        for bar, v in zip(bars2, br_inds):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_ylim(0, max(br_inds + [0.8]) * 1.15)
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()
        for d in fig_dirs:
            fig.savefig(d / "gpu_fig3_personalization_rl.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    res_path = ROOT / "results" / "gpu_v2_results.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Missing {res_path}")
    data = json.load(open(res_path, encoding="utf-8"))
    eval_samples = json.load(open(ROOT / "data" / "gpu_splits" / "eval_fast_200.json", encoding="utf-8"))["samples"]
    perm_map_by_idx = {s["sample_idx"]: s["perm_new_to_orig"] for s in eval_samples}

    methods = data["methods"]

    # Run paired annotator-clustered bootstrap hypothesis tests
    pairs_to_test = [
        ("M3_grpo_dist", "M0_base_plural"),
        ("M3_grpo_dist", "M1_sft_dist_fair"),
        ("M3_grpo_dist", "M2_grpo_binary"),
        ("M3_grpo_dist", "B1_bt_rm_raw"),
        ("M3_grpo_dist", "B1_bt_rm_tempcal"),
        ("M3_grpo_dist", "B2_soft_label_sft"),
        ("M3_grpo_dist", "B3_dpo_judge"),
        ("M5_grpo_dist_pos", "M0_base_plural"),
        ("M5_grpo_dist_pos", "M3_grpo_dist"),
        ("M5_grpo_dist_pos", "M1_sft_dist_fair"),
        ("M5_grpo_dist_pos", "B2_soft_label_sft"),
        ("M6_grpo_pers_behav", "M0_base_behav"),
        ("M6_grpo_pers_behav", "M0_base_demo"),
        ("M6_grpo_pers_behav", "M0_base_plural"),
        ("M6_grpo_pers_behav", "M6_grpo_pers_nocontext"),
        ("M6_grpo_pers_behav", "B2_soft_label_sft_behav"),
    ]

    paired_tests: Dict[str, Any] = {}
    for a, b in pairs_to_test:
        if a not in methods or b not in methods:
            continue
        pa = methods[a].get("compact_preds")
        pb = methods[b].get("compact_preds")
        if not (pa and pb):
            continue
        entry: Dict[str, Any] = {
            "brier_emp": paired_clustered_bootstrap(pa, pb, _item_brier_emp),
            "brier_ind": paired_clustered_bootstrap(pa, pb, _item_brier_ind),
            "nll_ind": paired_clustered_bootstrap(pa, pb, _item_nll_ind),
            "jsd_emp": paired_clustered_bootstrap(pa, pb, _item_jsd),
            "top1": paired_clustered_bootstrap(pa, pb, _item_top1),
        }
        if methods[a].get("compact_perm_preds") and methods[b].get("compact_perm_preds"):
            entry["position"] = paired_flip_bootstrap(methods[a], methods[b], perm_map_by_idx)
        paired_tests[f"{a}__vs__{b}"] = entry

    out_analysis = ROOT / "results" / "gpu_v2_paired_tests.json"
    with open(out_analysis, "w", encoding="utf-8") as f:
        json.dump(paired_tests, f, indent=2, ensure_ascii=False)
    print(f"Saved paired clustered bootstrap tests -> {out_analysis}")

    for k, v in paired_tests.items():
        be = v["brier_emp"]
        bi = v["brier_ind"]
        t1 = v["top1"]
        pos_s = ""
        if "position" in v and "flip_diff" in v["position"]:
            fd = v["position"]["flip_diff"]
            pos_s = f" | dFlip={fd['diff']:+.3f} (p={fd['p_value']:.4f})"
        print(
            f"  {k:44s} | dBrEmp={be['diff']:+.4f} (p={be['p_value']:.4f}) | "
            f"dBrInd={bi['diff']:+.4f} (p={bi['p_value']:.4f}) | dTop1={t1['diff']:+.4f} (p={t1['p_value']:.4f}){pos_s}"
        )

    art_fig_dir = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
        "3bca71f4-9831-432c-a58b-7f6850df2485/figures"
    )
    make_figures(data, [ROOT / "results" / "figures", art_fig_dir])
    print("Generated gpu_fig2_baselines_and_pos_rl.png and gpu_fig3_personalization_rl.png!")


if __name__ == "__main__":
    main()
