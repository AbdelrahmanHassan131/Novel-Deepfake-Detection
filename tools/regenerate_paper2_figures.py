# -*- coding: utf-8 -*-
"""Regenerate Paper 2 (ASEJ) Figures 2, 3, 5 from verified JSON metrics and
standardize labels on Figures 4 and 6 (Wolter2021_128, StyleGAN1, Held-Out Phase-2).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = REPO_ROOT / "manuscript" / "paper2_asej" / "artifacts" / "metrics"
OUT_DIRS = [
    REPO_ROOT / "manuscript" / "paper2_asej" / "artifacts" / "figures",
    REPO_ROOT / "manuscript" / "paper2_asej" / "overleaf_ready" / "figures",
]

report = json.loads((METRICS_DIR / "paper2_asej_4seed_6domain_report.json").read_text(encoding="utf-8"))
pfl = json.loads((METRICS_DIR / "paper2_perturb_fairness_latency.json").read_text(encoding="utf-8"))

standalone = report["standalone"]
ablation_runs = report["ablation_runs"]
perturb_results = pfl["perturbations"]

DOMAIN_KEYS = ["LDM", "SDXL_Refine", "DiffFace", "Midjourney", "Imagic", "StyleGAN"]
DOMAIN_LABELS = ["LDM", "SDXL_Refine", "DiffFace", "Midjourney", "Imagic", "StyleGAN1"]

plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})


def save_both(fig, filename: str):
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    li = report["layer_importance"]
    blks = [f"Block {k}\n(Layer {int(k)+1}/24)" for k in sorted(li.keys(), key=int)]
    vals = [li[k] * 100.0 for k in sorted(li.keys(), key=int)]
    colors = ["#64748b", "#1d4ed8", "#2563eb", "#94a3b8"]
    bars = ax1.bar(blks, vals, color=colors, edgecolor="#0f172a", linewidth=0.9, width=0.58)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax1.set_ylim(0, max(vals) + 10)
    ax1.set_ylabel("Learned Softmax Layer Weight (%)")
    ax1.set_title("(a) EFFORT_128 CLIP ViT-L/14 Block Importance")
    ax1.grid(axis="y", alpha=0.3)

    for label, col in [
        ("MHA_128 (TokenAttn)", "#1d4ed8"),
        ("GatedFusion (Sample)", "#15803d"),
        ("ConcatMatched (MLP)", "#d97706"),
    ]:
        h = report["histories_seed42"][label]
        ep = range(1, len(h["dev_loss"]) + 1)
        ax2.plot(ep, h["dev_loss"], label=f"{label} (Dev)", color=col, linewidth=1.8)
        ax2.plot(ep, h["train_loss"], linestyle="--", color=col, alpha=0.45, linewidth=1.2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("BCE Loss (Solid: Clean Dev | Dashed: Aug Train)")
    ax2.set_title("(b) Held-Out Phase-2 Convergence (Seed 42)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    save_both(fig, "fig2_layer_weights_and_convergence.png")


def make_fig3():
    fig, ax = plt.subplots(figsize=(12.2, 4.6), dpi=300)
    x = np.arange(len(DOMAIN_KEYS))
    w = 0.145
    plot_models = [
        ("UniversalFakeDetect (1L)", lambda g: standalone["UniversalFakeDetect (1L)"]["unseen_q85"][g]["accuracy"] * 100.0, "#94a3b8"),
        ("Wolter2021_128 (Freq)",    lambda g: standalone["WolterWavelet_128 (Freq)"]["unseen_q85"][g]["accuracy"] * 100.0, "#f59e0b"),
        ("EFFORT_128 (4L CLIP)",     lambda g: standalone["EFFORT_128 (4L CLIP)"]["unseen_q85"][g]["accuracy"] * 100.0, "#3b82f6"),
        ("LateEnsemble (0.5)",       lambda g: standalone["LateEnsemble (0.5/0.5)"]["unseen_q85"][g]["accuracy"] * 100.0, "#8b5cf6"),
        ("GatedFusion (42K)",        lambda g: np.mean([r["eval"]["unseen_q85"][g]["accuracy"] * 100.0 for r in ablation_runs["GatedFusion (Sample)"]]), "#10b981"),
        ("MHA_128 (TokenAttn)",      lambda g: np.mean([r["eval"]["unseen_q85"][g]["accuracy"] * 100.0 for r in ablation_runs["MHA_128 (TokenAttn)"]]), "#1e3a8a"),
    ]
    for idx, (lbl, fn, col) in enumerate(plot_models):
        ys = [fn(g) for g in DOMAIN_KEYS]
        ax.bar(x + (idx - 2.5) * w, ys, width=w, label=lbl, color=col, edgecolor="#1e293b", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAIN_LABELS, fontweight="bold")
    ax.set_ylim(45, 105)
    ax.set_ylabel("Zero-Tuning Accuracy @ 0.5 (%)")
    ax.set_title("Six-Domain Zero-Shot Cross-Paradigm Generalization (LFW Camera Reals vs. 6 Held-Out/Unseen Generators, JPEG Q=85)")
    ax.legend(ncol=3, fontsize=8.3, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_both(fig, "fig3_6domain_unseen_comparison.png")


def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300)
    doms_keys = ["LFW_Real"] + DOMAIN_KEYS
    doms_lbls = ["LFW_Real"] + DOMAIN_LABELS
    g_attn = ablation_runs["GatedFusion (Sample)"][0]["eval"]["attn_q85"]
    rgb_w = [g_attn[d]["rgb_weight_mean"] * 100.0 for d in doms_keys]
    wav_w = [g_attn[d]["wav_weight_mean"] * 100.0 for d in doms_keys]
    xd = np.arange(len(doms_keys))
    ax1.bar(xd - 0.18, rgb_w, width=0.35, label="EFFORT_128 (CLIP RGB)", color="#2563eb")
    ax1.bar(xd + 0.18, wav_w, width=0.35, label="Wolter2021_128 (Freq)", color="#f59e0b")
    ax1.set_xticks(xd)
    ax1.set_xticklabels(doms_lbls, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Mean Gate Modality Weight (%)")
    ax1.set_title("(a) Per-Domain Sample-Dependent Modality Weighting")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    p_conds = ["Clean RAW", "JPEG q=90", "JPEG q=70", "JPEG q=50", "JPEG q=30", "Blur s=1.0", "Blur s=2.0", "Downscale 0.5x", "Noise s=10"]
    xp = np.arange(len(p_conds))
    for key, disp_lbl, col, mk in [
        ("EFFORT_128",    "EFFORT_128",     "#3b82f6", "o"),
        ("WolterWavelet", "Wolter2021_128", "#f59e0b", "s"),
        ("GatedFusion",   "GatedFusion",    "#10b981", "^"),
        ("MHA_128",       "MHA_128",        "#1e3a8a", "D"),
    ]:
        ax2.plot(xp, [perturb_results[c][key]["accuracy"] * 100.0 for c in p_conds], marker=mk, ms=5, lw=1.8, label=disp_lbl, color=col)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["RAW", "Q90", "Q70", "Q50", "Q30", "B1.0", "B2.0", "0.5x", "N10"], fontsize=8.5)
    ax2.set_ylabel("Accuracy @ 0.5 (%)")
    ax2.set_title("(b) Unseen LFW vs. LDM Perturbation Resilience")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    save_both(fig, "fig5_dynamic_weights_and_perturbations.png")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig5()
    # Print dimensions of fig4 and fig6 for precise label inspection
    for fn in ("fig4_roc_pr_reliability_6domain.png", "fig6_tsne_6domain_separability.png"):
        im = Image.open(OUT_DIRS[0] / fn)
        print(fn, im.size)
