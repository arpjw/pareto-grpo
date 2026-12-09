#!/usr/bin/env python3
"""Render publication-grade static PNG figures and a 45s 1080p MP4 explainer video from real JSONL logs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/home/ubuntu/repos/pareto-grpo/results")
ASSETS_DIR = Path("/home/ubuntu/repos/pareto-grpo/assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

BG = "#f4f4f1"
CARD = "#fbfbf8"
INK = "#1b1b1a"
MUTED = "#686864"
GRID = "#e6e6df"
BORDER = "#c9c9c1"

C_A0 = "#286f78"   # teal (alpha 0.0)
C_A5 = "#365f9a"   # slate blue (alpha 0.5)
C_A1 = "#a4523e"   # rust (alpha 1.0)
C_BASE = "#8e8d87"
C_FIXED = "#686864"
EFFORTS = ["low", "medium", "high"]
MARKERS = {"low": "o", "medium": "s", "high": "^"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
})


def load_run(name: str) -> dict[str, Any]:
    rdir = RESULTS_DIR / name
    evals = [json.loads(l) for l in (rdir / "evals.jsonl").read_text().splitlines() if l.strip()]
    metrics = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    return {"evals": evals, "metrics": metrics}


def load_all() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    baseline = json.loads((RESULTS_DIR / "baseline_pi0.json").read_text())
    names = [
        "fixed_lambda", "alpha_0.0", "alpha_0.5", "alpha_1.0",
        "stab_alpha_0.0", "stab_alpha_0.5", "stab_alpha_1.0",
        "isolated_alpha_0.5", "drgrpo_alpha_0.0", "drgrpo_alpha_0.5", "drgrpo_alpha_1.0",
    ]
    return baseline, {n: load_run(n) for n in names}


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(CARD)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 310)
    ax.set_ylim(0, 62)
    ax.set_xlabel("Mean completion tokens", fontsize=11, color=MUTED, labelpad=6)
    ax.set_ylabel("GSM8K solve rate (%)", fontsize=11, color=MUTED, labelpad=6)
    ax.tick_params(labelsize=10)


def plot_frontier(
    ax: plt.Axes,
    ev: dict[str, Any],
    color: str,
    label: str | None = None,
    lw: float = 2.4,
    ls: str = "-",
    alpha: float = 1.0,
    zorder: int = 3,
    ms: float = 7.0,
) -> None:
    xs = [ev["efforts"][e]["mean_tokens"] for e in EFFORTS]
    ys = [ev["efforts"][e]["solve_rate"] * 100 for e in EFFORTS]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, alpha=alpha, label=label, zorder=zorder)
    for e, x, y in zip(EFFORTS, xs, ys):
        ax.scatter(
            [x], [y], color=color if ls == "-" else CARD,
            edgecolors=color if ls != "-" else "#ffffff",
            linewidths=1.3, s=ms**2, marker=MARKERS[e], alpha=alpha, zorder=zorder + 1,
        )


def render_fig1(baseline: dict[str, Any], runs: dict[str, dict[str, Any]]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.6), dpi=200)
    fig.patch.set_facecolor(BG)

    fig.suptitle(
        "Adaptive-λ Pareto Steering on Qwen2.5-0.5B-Instruct (GSM8K, Step 35)",
        fontsize=15.5, fontweight="bold", x=0.055, ha="left", y=0.955, color=INK,
    )
    fig.text(
        0.055, 0.895,
        "Same mirror-descent dual (η = 0.45, EMA = 0.6, seed = 42, single 16 GB T4). Markers: ● low, ■ medium, ▲ high.",
        fontsize=10.5, color=MUTED,
    )

    for ax, title, kl_note, rnames in [
        (ax1, "Standard GRPO (broken fan)", "End KL: 0.16–0.40", ["alpha_0.0", "alpha_0.5", "alpha_1.0"]),
        (ax2, "Dr. GRPO (monotonic fan)", "End KL: 0.006–0.042", ["drgrpo_alpha_0.0", "drgrpo_alpha_0.5", "drgrpo_alpha_1.0"]),
    ]:
        style_ax(ax)
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=10, color=INK)
        ax.text(305, 59.5, kl_note, ha="right", va="top", fontsize=9.5, family="monospace", color=MUTED)
        plot_frontier(ax, baseline, C_BASE, label="Base π₀", lw=1.6, ls="--", zorder=2, ms=5.5)

        colors = [C_A0, C_A5, C_A1]
        labels = ["α = 0.0 (cost)", "α = 0.5 (balanced)", "α = 1.0 (accuracy)"]
        for rn, c, lbl in zip(rnames, colors, labels):
            plot_frontier(ax, runs[rn]["evals"][-1], c, label=lbl, lw=2.5, zorder=4, ms=7.2)

    ax1.annotate(
        "All α collapse into\nshort-CoT hysteresis",
        xy=(70, 20), xytext=(115, 10),
        fontsize=9.5, color=MUTED,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0),
    )
    ax2.annotate("α = 1.0: +12.8 pts\nmean solve (−1% tok)", xy=(269.4, 55.0), xytext=(78, 51.5),
                 fontsize=9.2, color=C_A1, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_A1, lw=1.1))
    ax2.annotate("α = 0.0: −51.4% tok", xy=(176, 42.5), xytext=(12, 43.5),
                 fontsize=9.2, color=C_A0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_A0, lw=1.1))

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.015))
    plt.tight_layout(rect=[0.02, 0.07, 0.98, 0.87])
    out = ASSETS_DIR / "fig1_std_vs_drgrpo.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def render_fig2(baseline: dict[str, Any], runs: dict[str, dict[str, Any]]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=200)
    fig.patch.set_facecolor(BG)

    fig.suptitle(
        "Causal Mechanism Proofs: Isolating Why Standard GRPO Breaks Adaptive-λ",
        fontsize=15, fontweight="bold", x=0.055, ha="left", y=0.955, color=INK,
    )
    fig.text(
        0.055, 0.892,
        "Each panel holds the exact same aggressive dual fixed (η = 0.45, EMA = 0.6, seed = 42) and changes one variable.",
        fontsize=10.5, color=MUTED,
    )

    x = np.arange(3)
    w = 0.34

    # Left: alpha_0.5 shared vs per-effort LoRA
    ax1.set_facecolor(CARD)
    ax1.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    s_shared = [runs["alpha_0.5"]["evals"][-1]["efforts"][e]["solve_rate"] * 100 for e in EFFORTS]
    s_iso = [runs["isolated_alpha_0.5"]["evals"][-1]["efforts"][e]["solve_rate"] * 100 for e in EFFORTS]
    b1 = ax1.bar(x - w/2, s_shared, w, color="#c8c6be", label="Shared LoRA (α = 0.5)", zorder=3)
    b2 = ax1.bar(x + w/2, s_iso, w, color=C_A0, label="Per-effort LoRA (α = 0.5)", zorder=3)
    for bar, v in zip(b1, s_shared):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9.2, color=MUTED)
    for bar, v in zip(b2, s_iso):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9.2, color=C_A0, fontweight="bold")
    ax1.set_xticks(x, ["Low", "Medium", "High"], fontsize=10.5)
    ax1.set_ylim(0, 65)
    ax1.set_ylabel("Held-out GSM8K solve rate (%)", fontsize=10.5, color=MUTED)
    ax1.set_title("1. Cross-effort collapse contagion", loc="left", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax1.text(2.18, 49, "+23.3 pts\non high", ha="center", fontsize=9.2, color=C_A0, fontweight="bold")

    # Right: alpha_1.0 std GRPO vs stab dual vs Dr. GRPO
    ax2.set_facecolor(CARD)
    ax2.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    w3 = 0.25
    s_std = [runs["alpha_1.0"]["evals"][-1]["efforts"][e]["solve_rate"] * 100 for e in EFFORTS]
    s_stab = [runs["stab_alpha_1.0"]["evals"][-1]["efforts"][e]["solve_rate"] * 100 for e in EFFORTS]
    s_dr = [runs["drgrpo_alpha_1.0"]["evals"][-1]["efforts"][e]["solve_rate"] * 100 for e in EFFORTS]
    r1 = ax2.bar(x - w3, s_std, w3, color="#c8c6be", label="Std GRPO (α = 1.0)", zorder=3)
    r2 = ax2.bar(x, s_stab, w3, color="#9a9890", label="Std GRPO + damped dual", zorder=3)
    r3 = ax2.bar(x + w3, s_dr, w3, color=C_A1, label="Dr. GRPO (α = 1.0)", zorder=3)
    for bar, v in zip(r1, s_std):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.1, f"{v:.0f}%", ha="center", fontsize=8.5, color=MUTED)
    for bar, v in zip(r2, s_stab):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.1, f"{v:.0f}%", ha="center", fontsize=8.5, color=MUTED)
    for bar, v in zip(r3, s_dr):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.1, f"{v:.1f}%", ha="center", fontsize=9.0, color=C_A1, fontweight="bold")
    ax2.set_xticks(x, ["Low", "Medium", "High"], fontsize=10.5)
    ax2.set_ylim(0, 65)
    ax2.set_title("2. Short-CoT ratchet from 1/L normalization", loc="left", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.2)

    plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.87])
    out = ASSETS_DIR / "fig2_causal_proofs.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def interp_eval(evals: list[dict[str, Any]], t: float) -> dict[str, Any]:
    """Interpolate linearly between eval snapshots for smooth animation (t in [0, len(evals)-1])."""
    n = len(evals)
    t = max(0.0, min(float(n - 1), t))
    i0 = int(np.floor(t))
    i1 = min(n - 1, i0 + 1)
    frac = t - i0
    out: dict[str, Any] = {"step": evals[i0]["step"] * (1 - frac) + evals[i1]["step"] * frac, "efforts": {}}
    for e in EFFORTS:
        p0 = evals[i0]["efforts"][e]
        p1 = evals[i1]["efforts"][e]
        out["efforts"][e] = {
            "mean_tokens": p0["mean_tokens"] * (1 - frac) + p1["mean_tokens"] * frac,
            "solve_rate": p0["solve_rate"] * (1 - frac) + p1["solve_rate"] * frac,
        }
    return out


def render_video(baseline: dict[str, Any], runs: dict[str, dict[str, Any]]) -> Path:
    """Render a crisp 36-second 1080p 30fps explainer animation directly from the real logs."""
    fps = 30
    total_frames = 36 * fps  # 1080 frames
    out_mp4 = ASSETS_DIR / "pareto_grpo_explainer.mp4"

    # Pipe raw RGB frames directly into ffmpeg (fast, zero temp files)
    W, H = 1920, 1080
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    fig = plt.figure(figsize=(16, 9), dpi=120)  # 1920 x 1080 exact
    fig.patch.set_facecolor(BG)

    std_names = ["alpha_0.0", "alpha_0.5", "alpha_1.0"]
    dr_names = ["drgrpo_alpha_0.0", "drgrpo_alpha_0.5", "drgrpo_alpha_1.0"]
    colors = [C_A0, C_A5, C_A1]
    labels = ["α = 0.0 (cost)", "α = 0.5 (balanced)", "α = 1.0 (accuracy)"]

    for frame in range(total_frames):
        sec = frame / fps
        fig.clf()
        fig.patch.set_facecolor(BG)

        # Act 1 (0-5s): Title & Base pi_0 setup
        # Act 2 (5-17s): Standard GRPO animates step 0 -> 35 (collapses!)
        # Act 3 (17-31s): Dr. GRPO animates step 0 -> 35 (textbook monotonic fan!)
        # Act 4 (31-36s): Hold final comparison + summary banner
        if sec < 5.0:
            t_std = 0.0
            t_dr = 0.0
            step_label = "Base policy π₀ (Step 0 / 35)"
            headline = "Testing Adaptive-λ Pareto Steering on Qwen2.5-0.5B-Instruct"
            sub = "Same mirror-descent dual from Anish Lakkapragada's SWE-2 extension · GSM8K (N = 60) · Single 16 GB T4"
        elif sec < 17.0:
            p = min(1.0, (sec - 5.0) / 10.0)
            t_std = p * 5.0
            t_dr = 0.0
            step_num = int(round(p * 35))
            step_label = f"Standard GRPO · Step {step_num:2d} / 35"
            headline = "Under Standard GRPO, Adaptive-λ Collapses Across Every α"
            sub = "1/L token normalization + shared LoRA weights trigger a short-CoT ratchet even when λ → 0"
        elif sec < 31.0:
            p = min(1.0, (sec - 17.0) / 11.0)
            t_std = 5.0
            t_dr = p * 5.0
            step_num = int(round(p * 35))
            step_label = f"Dr. GRPO · Step {step_num:2d} / 35"
            headline = "Removing 1/L Normalization (Dr. GRPO) Restores a Monotonic Fan"
            sub = "Exact same dual update (η = 0.45, EMA = 0.6): every effort level fans out monotonically in α"
        else:
            t_std = 5.0
            t_dr = 5.0
            step_label = "Final Held-Out Eval · Step 35 / 35"
            headline = "Same Dual Update. Completely Different Dynamics on a Real LLM."
            sub = "Full interactive writeup & single-T4 code: aryasomu.com · github.com/arpjw/pareto-grpo"

        fig.text(0.055, 0.925, headline, fontsize=22, fontweight="bold", color=INK)
        fig.text(0.055, 0.882, sub, fontsize=13.5, color=MUTED)
        fig.text(0.945, 0.928, step_label, fontsize=13, family="monospace", color=C_A0, ha="right", fontweight="bold")

        ax1 = fig.add_axes([0.065, 0.14, 0.40, 0.66])
        ax2 = fig.add_axes([0.545, 0.14, 0.40, 0.66])

        for ax, title, kl_txt, rnames, t_cur, is_active in [
            (ax1, "Standard GRPO", "End KL: 0.16–0.40", std_names, t_std, sec >= 5.0),
            (ax2, "Dr. GRPO (no 1/L length bias)", "End KL: 0.006–0.042", dr_names, t_dr, sec >= 17.0),
        ]:
            style_ax(ax)
            ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=12, color=INK)
            if is_active and t_cur >= 4.99:
                ax.text(305, 59.5, kl_txt, ha="right", va="top", fontsize=11, family="monospace", color=MUTED)
            plot_frontier(ax, baseline, C_BASE, label="Base π₀", lw=1.8, ls="--", zorder=2, ms=6.5)

            if is_active:
                for rn, c, lbl in zip(rnames, colors, labels):
                    evs = runs[rn]["evals"]
                    # Trail up to t_cur
                    k_max = int(np.floor(t_cur))
                    cur = interp_eval(evs, t_cur)
                    for e in EFFORTS:
                        tx = [evs[k]["efforts"][e]["mean_tokens"] for k in range(k_max + 1)] + [cur["efforts"][e]["mean_tokens"]]
                        ty = [evs[k]["efforts"][e]["solve_rate"] * 100 for k in range(k_max + 1)] + [cur["efforts"][e]["solve_rate"] * 100]
                        ax.plot(tx, ty, color=c, lw=1.4, alpha=0.28, zorder=3)
                    plot_frontier(ax, cur, c, label=lbl, lw=2.8, zorder=5, ms=8.5)

        if t_std >= 4.99:
            ax1.text(145, 11, "Collapse hysteresis:\n11%–25% mean solve\n40–74 mean tokens", fontsize=11.5, color=MUTED,
                     bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=BORDER, lw=0.9))
        if t_dr >= 4.99:
            ax2.text(10, 51, "α=1.0: 46.7% (+12.8 pts) @ −1% tok\nα=0.5: 36.7% (+2.8 pts) @ −26% tok\nα=0.0: 28.9% @ −51% tok",
                     fontsize=11, color=INK, family="monospace",
                     bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=BORDER, lw=0.9))

        # Shared legend at bottom
        legend_items = [
            plt.Line2D([0], [0], color=C_BASE, lw=1.8, ls="--", label="Base π₀"),
            plt.Line2D([0], [0], color=C_A0, lw=2.8, label="α = 0.0 (cost)"),
            plt.Line2D([0], [0], color=C_A5, lw=2.8, label="α = 0.5 (balanced)"),
            plt.Line2D([0], [0], color=C_A1, lw=2.8, label="α = 1.0 (accuracy)"),
        ]
        fig.legend(handles=legend_items, loc="lower center", ncol=4, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 0.025))

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        proc.stdin.write(buf.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with {ret}")
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size:,} bytes)")
    return out_mp4


def main() -> None:
    baseline, runs = load_all()
    render_fig1(baseline, runs)
    render_fig2(baseline, runs)
    render_video(baseline, runs)


if __name__ == "__main__":
    main()
