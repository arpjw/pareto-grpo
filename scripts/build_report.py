#!/usr/bin/env python3
"""Build a self-contained interactive HTML Pareto-trajectory & rollout explorer across all suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

RUN_SPECS = [
    ("fixed_lambda", "Fixed λ (SWE-2)", "#6b7280"),
    ("alpha_0.0", "α = 0.0 (std GRPO)", "#0ea5e9"),
    ("alpha_0.5", "α = 0.5 (std GRPO)", "#8b5cf6"),
    ("alpha_1.0", "α = 1.0 (std GRPO)", "#f97316"),
    ("stab_alpha_0.0", "α = 0.0 (stabilized dual)", "#0284c7"),
    ("stab_alpha_0.5", "α = 0.5 (stabilized dual)", "#7c3aed"),
    ("stab_alpha_1.0", "α = 1.0 (stabilized dual)", "#ea580c"),
    ("isolated_alpha_0.5", "α = 0.5 + Per-Effort LoRA", "#10b981"),
    ("drgrpo_alpha_0.0", "α = 0.0 + Dr. GRPO", "#06b6d4"),
    ("drgrpo_alpha_0.5", "α = 0.5 + Dr. GRPO", "#a855f7"),
    ("drgrpo_alpha_1.0", "α = 1.0 + Dr. GRPO", "#e11d48"),
]

SUITES = [
    {
        "id": "drgrpo_fan",
        "label": "Dr. GRPO Steering Fan (α = 0, 0.5, 1)",
        "desc": "Removing 1/L length normalization and advantage std-scaling restores textbook monotonic α-steering across all three effort levels (KL = 0.006–0.042).",
        "runs": ["fixed_lambda", "drgrpo_alpha_0.0", "drgrpo_alpha_0.5", "drgrpo_alpha_1.0"],
    },
    {
        "id": "naive",
        "label": "Std GRPO (Broken Fan)",
        "desc": "SWE-2 fixed λ vs. the exact same mirror-descent adaptive-λ (η=0.45, ema=0.6) under standard GRPO — all α collapse into short-CoT hysteresis.",
        "runs": ["fixed_lambda", "alpha_0.0", "alpha_0.5", "alpha_1.0"],
    },
    {
        "id": "causal",
        "label": "Causal Mechanism Proofs",
        "desc": "Direct head-to-head proof of collapse contagion (shared vs. per-effort LoRA on α=0.5) and the short-CoT ratchet (standard GRPO vs. Dr. GRPO on α=1.0).",
        "runs": ["fixed_lambda", "alpha_0.5", "isolated_alpha_0.5", "alpha_1.0", "drgrpo_alpha_1.0"],
    },
    {
        "id": "stabilized",
        "label": "Stabilized Dual (Std GRPO)",
        "desc": "Damped & clipped dual (η=0.10, |Δlog λ|≤0.15, ema=0.8, max λ=1.0) under standard GRPO — helps partially but cannot prevent late-stage collapse.",
        "runs": ["fixed_lambda", "stab_alpha_0.0", "stab_alpha_0.5", "stab_alpha_1.0"],
    },
    {
        "id": "all",
        "label": "All 11 Runs",
        "desc": "Every seed-matched condition overlaid together.",
        "runs": [r[0] for r in RUN_SPECS],
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect_data(results_dir: Path) -> dict[str, Any]:
    baseline = json.loads((results_dir / "baseline_pi0.json").read_text())
    runs: dict[str, Any] = {}
    for run_id, label, color in RUN_SPECS:
        rdir = results_dir / run_id
        if not rdir.exists():
            continue
        runs[run_id] = {
            "id": run_id,
            "label": label,
            "color": color,
            "config": json.loads((rdir / "config.json").read_text()) if (rdir / "config.json").exists() else {},
            "evals": load_jsonl(rdir / "evals.jsonl"),
            "metrics": load_jsonl(rdir / "metrics.jsonl"),
            "rollouts": load_jsonl(rdir / "rollouts.jsonl"),
        }
    suites = [
        {**s, "runs": [rid for rid in s["runs"] if rid in runs]}
        for s in SUITES
    ]
    return {"baseline": baseline, "runs": runs, "suites": suites}


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Adaptive-λ Pareto Steering on Qwen2.5-0.5B (LoRA GRPO)</title>
<style>
  :root {
    --bg: #fafafa;
    --card: #ffffff;
    --ink: #111827;
    --muted: #6b7280;
    --border: #e5e7eb;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 28px 20px 64px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 1140px; margin: 0 auto; }
  header { margin-bottom: 18px; }
  h1 { font-size: 25px; font-weight: 700; margin: 0 0 6px; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 13.5px; margin: 0; }
  .suite-bar {
    display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 6px;
  }
  .suite-desc { font-size: 13px; color: var(--muted); margin: 0 0 16px; }
  .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; margin-bottom: 18px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }
  .card h2 { font-size: 15px; font-weight: 650; margin: 0 0 4px; }
  .card .desc { font-size: 12.5px; color: var(--muted); margin: 0 0 14px; }
  .controls {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin-bottom: 14px; font-size: 13px;
  }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border);
    background: #fff; cursor: pointer; font-size: 12px; font-weight: 500;
    transition: opacity 0.15s;
  }
  .pill.off { opacity: 0.3; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  button.btn {
    padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: #111827; color: #fff; font-size: 12.5px; font-weight: 500; cursor: pointer;
  }
  button.btn.secondary { background: #fff; color: var(--ink); }
  button.btn.active { background: #111827; color: #fff; border-color: #111827; }
  .slider-row {
    display: flex; align-items: center; gap: 12px; margin-top: 8px; font-size: 13px;
  }
  input[type=range] { flex: 1; accent-color: #111827; }
  svg { width: 100%; height: auto; display: block; overflow: visible; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 7px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { font-weight: 600; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; }
  .num { font-variant-numeric: tabular-nums; text-align: right; }
  .good { color: #059669; font-weight: 600; }
  .bad { color: #dc2626; font-weight: 600; }
  .tabs { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
  .rollout-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; }
  .rollout-box {
    border: 1px solid var(--border); border-radius: 8px; padding: 12px; background: #fcfcfd;
    font-size: 12px;
  }
  .rollout-box pre {
    white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; max-height: 240px; overflow-y: auto; margin: 8px 0 0;
    background: #fff; padding: 8px; border-radius: 6px; border: 1px solid #f0f0f0;
  }
  .badge {
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }
  .badge.ok { background: #dcfce7; color: #166534; }
  .badge.no { background: #fee2e2; color: #991b1b; }
  select { padding: 5px 8px; border-radius: 6px; border: 1px solid var(--border); font-size: 12.5px; background: #fff; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Adaptive-λ Pareto Frontier Steering on Qwen2.5-0.5B-Instruct (LoRA GRPO)</h1>
    <p class="subtitle">
      11 seed-matched single-T4 runs on GSM8K (held-out eval N = <span id="eval-n"></span>, 3 effort levels, 35 GRPO steps each):
      testing SWE-2's fixed slope penalty vs. mirror-descent adaptive-λ, stabilized duals, per-effort LoRA isolation, and Dr. GRPO.
    </p>
    <div class="suite-bar" id="suite-bar"></div>
    <p class="suite-desc" id="suite-desc"></p>
  </header>

  <div class="card">
    <div class="controls" id="run-pills"></div>
    <div class="grid-2" style="margin-bottom:0">
      <div>
        <h2>Pareto Frontier Across Training</h2>
        <p class="desc">Solve rate vs. mean completion tokens across low (●), medium (■), and high (▲) effort. Dashed gray: base policy π₀.</p>
        <svg id="pareto-svg" viewBox="0 0 540 340"></svg>
        <div class="slider-row">
          <button class="btn" id="play-btn">▶ Play</button>
          <input type="range" id="step-slider" min="0" max="1" value="1" />
          <span id="step-label" style="min-width:90px;text-align:right;font-variant-numeric:tabular-nums">Step 0</span>
        </div>
      </div>
      <div>
        <h2>Relative Steering Trajectories</h2>
        <p class="desc">Relative token cost change (← cheaper) vs. relative solve gain (↑ better) from π₀.</p>
        <div class="tabs" id="effort-tabs"></div>
        <svg id="steer-svg" viewBox="0 0 460 310"></svg>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Final Held-Out Eval Summary (Step 35 vs. Base Policy π₀)</h2>
    <p class="desc">Held-out GSM8K solve rate, mean completion tokens, relative deltas (u = Δs/s₀, v = −Δc/c₀), and final λ⁽ᵉ⁾.</p>
    <div style="overflow-x:auto"><table id="summary-table"></table></div>
  </div>

  <div class="card">
    <h2>Dual Penalty λ⁽ᵉ⁾(t) &amp; RLVR Diagnostics</h2>
    <p class="desc">Per-step training telemetry across all 35 GRPO updates.</p>
    <div class="tabs" id="diag-tabs"></div>
    <svg id="diag-svg" viewBox="0 0 1040 280"></svg>
  </div>

  <div class="card">
    <h2>Side-by-Side Rollout Inspector (Final Eval Step)</h2>
    <p class="desc">Compare actual held-out completions across active conditions on the exact same GSM8K problem.</p>
    <div class="controls">
      <label>Effort: <select id="rollout-effort"><option value="low">low</option><option value="medium" selected>medium</option><option value="high">high</option></select></label>
      <label>Problem: <select id="rollout-prob"></select></label>
    </div>
    <div id="rollout-question" style="font-size:13px;background:#f9fafb;padding:10px 12px;border-radius:8px;border:1px solid var(--border);margin-bottom:12px"></div>
    <div class="rollout-grid" id="rollout-grid"></div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
const EFFORTS = ["low", "medium", "high"];
let currentSuite = DATA.suites[0];
let suiteRunIds = [...currentSuite.runs];
let activeRuns = new Set(suiteRunIds);
let currentIdx = 0;
let playing = false;
let playTimer = null;
let steerEffort = "mean";
let diagMode = "lambda_medium";

document.getElementById("eval-n").textContent = DATA.baseline.eval_size;

const firstRun = DATA.runs[Object.keys(DATA.runs)[0]];
const evalSteps = firstRun ? firstRun.evals.map(e => e.step) : [0];
currentIdx = evalSteps.length - 1;

const slider = document.getElementById("step-slider");
slider.max = Math.max(0, evalSteps.length - 1);
slider.value = currentIdx;

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== null) n.textContent = text;
  return n;
}

// Suite switcher
const suiteBar = document.getElementById("suite-bar");
function renderSuiteBar() {
  suiteBar.innerHTML = "";
  DATA.suites.forEach(s => {
    const b = document.createElement("button");
    b.className = "btn secondary" + (s.id === currentSuite.id ? " active" : "");
    b.textContent = s.label;
    b.onclick = () => {
      currentSuite = s;
      suiteRunIds = [...s.runs];
      activeRuns = new Set(suiteRunIds);
      renderSuiteBar();
      renderPills();
      renderAll();
      renderRollouts();
    };
    suiteBar.appendChild(b);
  });
  document.getElementById("suite-desc").textContent = currentSuite.desc;
}

const pillsEl = document.getElementById("run-pills");
function renderPills() {
  pillsEl.innerHTML = "";
  suiteRunIds.forEach(rid => {
    const r = DATA.runs[rid];
    const p = document.createElement("button");
    p.className = "pill" + (activeRuns.has(rid) ? "" : " off");
    p.innerHTML = `<span class="dot" style="background:${r.color}"></span>${r.label}`;
    p.onclick = () => {
      if (activeRuns.has(rid)) activeRuns.delete(rid); else activeRuns.add(rid);
      p.classList.toggle("off", !activeRuns.has(rid));
      renderAll();
      renderRollouts();
    };
    pillsEl.appendChild(p);
  });
}

// Effort tabs for steering chart
const effTabs = document.getElementById("effort-tabs");
[["mean", "Mean (3 efforts)"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]].forEach(([k, lbl]) => {
  const b = document.createElement("button");
  b.className = "btn secondary" + (k === steerEffort ? " active" : "");
  b.textContent = lbl;
  b.onclick = () => {
    steerEffort = k;
    [...effTabs.children].forEach(c => c.classList.remove("active"));
    b.classList.add("active");
    renderSteer();
  };
  effTabs.appendChild(b);
});

// Diagnostic tabs
const diagTabs = document.getElementById("diag-tabs");
[
  ["lambda_low", "λ (low)"],
  ["lambda_medium", "λ (medium)"],
  ["lambda_high", "λ (high)"],
  ["entropy", "Policy Entropy"],
  ["kl", "KL Divergence"],
  ["zero_var_group_frac", "Zero-Var Group Frac"],
].forEach(([k, lbl]) => {
  const b = document.createElement("button");
  b.className = "btn secondary" + (k === diagMode ? " active" : "");
  b.textContent = lbl;
  b.onclick = () => {
    diagMode = k;
    [...diagTabs.children].forEach(c => c.classList.remove("active"));
    b.classList.add("active");
    renderDiag();
  };
  diagTabs.appendChild(b);
});

function renderPareto() {
  const svg = document.getElementById("pareto-svg");
  svg.innerHTML = "";
  const W = 540, H = 340, pad = {l: 52, r: 20, t: 18, b: 42};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  suiteRunIds.forEach(rid => {
    DATA.runs[rid].evals.forEach(ev => {
      EFFORTS.forEach(e => {
        const pt = ev.efforts[e];
        minX = Math.min(minX, pt.mean_tokens);
        maxX = Math.max(maxX, pt.mean_tokens);
        minY = Math.min(minY, pt.solve_rate);
        maxY = Math.max(maxY, pt.solve_rate);
      });
    });
  });
  minX = Math.max(0, Math.floor((minX - 20) / 20) * 20);
  maxX = Math.ceil((maxX + 20) / 20) * 20;
  minY = Math.max(0, Math.floor((minY - 0.05) * 20) / 20);
  maxY = Math.min(1, Math.ceil((maxY + 0.05) * 20) / 20);

  const sx = x => pad.l + ((x - minX) / Math.max(maxX - minX, 1)) * pw;
  const sy = y => pad.t + ph - ((y - minY) / Math.max(maxY - minY, 0.01)) * ph;

  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * (i / 4);
    const y = sy(yv);
    svg.appendChild(el("line", {x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#f3f4f6"}));
    svg.appendChild(el("text", {x: pad.l - 8, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#6b7280"}, `${(yv*100).toFixed(0)}%`));
  }
  for (let i = 0; i <= 4; i++) {
    const xv = minX + (maxX - minX) * (i / 4);
    const x = sx(xv);
    svg.appendChild(el("line", {x1: x, x2: x, y1: pad.t, y2: H - pad.b, stroke: "#f3f4f6"}));
    svg.appendChild(el("text", {x, y: H - pad.b + 16, "text-anchor": "middle", "font-size": 11, fill: "#6b7280"}, `${Math.round(xv)}`));
  }
  svg.appendChild(el("text", {x: pad.l + pw/2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: "#374151"}, "Mean Completion Tokens"));
  svg.appendChild(el("text", {x: 14, y: pad.t + ph/2, transform: `rotate(-90 14 ${pad.t + ph/2})`, "text-anchor": "middle", "font-size": 12, fill: "#374151"}, "GSM8K Solve Rate"));

  const basePts = EFFORTS.map(e => `${sx(DATA.baseline.efforts[e].mean_tokens)},${sy(DATA.baseline.efforts[e].solve_rate)}`).join(" ");
  svg.appendChild(el("polyline", {points: basePts, fill: "none", stroke: "#9ca3af", "stroke-width": 1.6, "stroke-dasharray": "5 4"}));
  EFFORTS.forEach(e => {
    const b = DATA.baseline.efforts[e];
    svg.appendChild(el("circle", {cx: sx(b.mean_tokens), cy: sy(b.solve_rate), r: 3.5, fill: "#fff", stroke: "#9ca3af", "stroke-width": 1.5}));
  });

  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    const r = DATA.runs[rid];
    const maxI = Math.min(currentIdx, r.evals.length - 1);

    EFFORTS.forEach(e => {
      const trail = [];
      for (let i = 0; i <= maxI; i++) {
        const pt = r.evals[i].efforts[e];
        trail.push(`${sx(pt.mean_tokens)},${sy(pt.solve_rate)}`);
      }
      svg.appendChild(el("polyline", {points: trail.join(" "), fill: "none", stroke: r.color, "stroke-width": 1.4, opacity: 0.35}));
    });

    const cur = r.evals[maxI];
    const fPts = EFFORTS.map(e => `${sx(cur.efforts[e].mean_tokens)},${sy(cur.efforts[e].solve_rate)}`).join(" ");
    svg.appendChild(el("polyline", {points: fPts, fill: "none", stroke: r.color, "stroke-width": 2.5}));

    EFFORTS.forEach(e => {
      const pt = cur.efforts[e];
      const cx = sx(pt.mean_tokens), cy = sy(pt.solve_rate);
      let m;
      if (e === "low") m = el("circle", {cx, cy, r: 5, fill: r.color, stroke: "#fff", "stroke-width": 1.4});
      else if (e === "medium") m = el("rect", {x: cx - 4.5, y: cy - 4.5, width: 9, height: 9, fill: r.color, stroke: "#fff", "stroke-width": 1.4});
      else m = el("polygon", {points: `${cx},${cy-6} ${cx-5.5},${cy+4.5} ${cx+5.5},${cy+4.5}`, fill: r.color, stroke: "#fff", "stroke-width": 1.4});
      m.appendChild(el("title", {}, `${r.label} (${e}, step ${cur.step}): ${(pt.solve_rate*100).toFixed(1)}% @ ${pt.mean_tokens.toFixed(1)} tok`));
      svg.appendChild(m);
    });
  });

  document.getElementById("step-label").textContent = `Step ${evalSteps[currentIdx]} / ${evalSteps[evalSteps.length - 1]}`;
}

function relDelta(ev, eff) {
  if (eff === "mean") {
    let du = 0, dc = 0;
    EFFORTS.forEach(e => {
      const b = DATA.baseline.efforts[e];
      const p = ev.efforts[e];
      du += (p.solve_rate - b.solve_rate) / b.solve_rate;
      dc += (p.mean_tokens - b.mean_tokens) / b.mean_tokens;
    });
    return {dx: dc / 3, dy: du / 3};
  }
  const b = DATA.baseline.efforts[eff];
  const p = ev.efforts[eff];
  return {
    dx: (p.mean_tokens - b.mean_tokens) / b.mean_tokens,
    dy: (p.solve_rate - b.solve_rate) / b.solve_rate,
  };
}

function renderSteer() {
  const svg = document.getElementById("steer-svg");
  svg.innerHTML = "";
  const W = 460, H = 310, pad = {l: 52, r: 18, t: 18, b: 42};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  let maxAbsX = 0.2, maxAbsY = 0.2;
  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    DATA.runs[rid].evals.forEach(ev => {
      const d = relDelta(ev, steerEffort);
      maxAbsX = Math.max(maxAbsX, Math.abs(d.dx) * 1.15);
      maxAbsY = Math.max(maxAbsY, Math.abs(d.dy) * 1.15);
    });
  });

  const sx = x => pad.l + ((x + maxAbsX) / (2 * maxAbsX)) * pw;
  const sy = y => pad.t + ph - ((y + maxAbsY) / (2 * maxAbsY)) * ph;

  svg.appendChild(el("rect", {
    x: pad.l, y: pad.t, width: sx(0) - pad.l, height: sy(0) - pad.t,
    fill: "#ecfdf5", opacity: 0.7
  }));
  svg.appendChild(el("text", {x: pad.l + 6, y: pad.t + 14, "font-size": 10.5, fill: "#059669", "font-weight": 600}, "Strictly dominates π₀"));

  svg.appendChild(el("line", {x1: pad.l, x2: W - pad.r, y1: sy(0), y2: sy(0), stroke: "#d1d5db", "stroke-dasharray": "4 3"}));
  svg.appendChild(el("line", {x1: sx(0), x2: sx(0), y1: pad.t, y2: H - pad.b, stroke: "#d1d5db", "stroke-dasharray": "4 3"}));

  [-maxAbsX, 0, maxAbsX].forEach(v => {
    svg.appendChild(el("text", {x: sx(v), y: H - pad.b + 16, "text-anchor": "middle", "font-size": 11, fill: "#6b7280"}, `${(v*100).toFixed(0)}%`));
  });
  [-maxAbsY, 0, maxAbsY].forEach(v => {
    svg.appendChild(el("text", {x: pad.l - 8, y: sy(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#6b7280"}, `${(v*100).toFixed(0)}%`));
  });
  svg.appendChild(el("text", {x: pad.l + pw/2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: "#374151"}, "Relative Token Cost Change (← cheaper)"));
  svg.appendChild(el("text", {x: 14, y: pad.t + ph/2, transform: `rotate(-90 14 ${pad.t + ph/2})`, "text-anchor": "middle", "font-size": 12, fill: "#374151"}, "Relative Solve Gain (↑ better)"));

  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    const r = DATA.runs[rid];
    const pts = r.evals.map(ev => {
      const d = relDelta(ev, steerEffort);
      return [sx(d.dx), sy(d.dy), ev.step, d];
    });
    svg.appendChild(el("polyline", {
      points: pts.map(p => `${p[0]},${p[1]}`).join(" "),
      fill: "none", stroke: r.color, "stroke-width": 2.2
    }));
    const last = pts[pts.length - 1];
    const c = el("circle", {cx: last[0], cy: last[1], r: 5.5, fill: r.color, stroke: "#fff", "stroke-width": 1.5});
    c.appendChild(el("title", {}, `${r.label} (step ${last[2]}): cost ${(last[3].dx*100).toFixed(1)}%, solve ${(last[3].dy*100).toFixed(1)}%`));
    svg.appendChild(c);
  });
}

function renderSummary() {
  const tbl = document.getElementById("summary-table");
  let html = `<thead><tr>
    <th>Condition</th><th>Effort</th><th class="num">Solve Rate</th><th class="num">Δ Solve (u)</th>
    <th class="num">Mean Tokens</th><th class="num">Cost Red. (v)</th><th class="num">Final λ</th>
  </tr></thead><tbody>`;
  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    const r = DATA.runs[rid];
    const last = r.evals[r.evals.length - 1];
    EFFORTS.forEach((e, idx) => {
      const b = DATA.baseline.efforts[e];
      const p = last.efforts[e];
      const u = (p.solve_rate - b.solve_rate) / b.solve_rate;
      const v = (b.mean_tokens - p.mean_tokens) / b.mean_tokens;
      const lam = last.lambdas ? last.lambdas[e] : b.init_lambda;
      html += `<tr>
        <td>${idx === 0 ? `<span class="dot" style="background:${r.color};margin-right:6px"></span><strong>${r.label}</strong>` : ""}</td>
        <td>${e}</td>
        <td class="num">${(p.solve_rate*100).toFixed(1)}%</td>
        <td class="num ${u >= 0 ? 'good' : 'bad'}">${u >= 0 ? '+' : ''}${(u*100).toFixed(1)}%</td>
        <td class="num">${p.mean_tokens.toFixed(1)}</td>
        <td class="num ${v >= 0 ? 'good' : 'bad'}">${v >= 0 ? '+' : ''}${(v*100).toFixed(1)}%</td>
        <td class="num">${lam.toFixed(4)}</td>
      </tr>`;
    });
  });
  html += "</tbody>";
  tbl.innerHTML = html;
}

function renderDiag() {
  const svg = document.getElementById("diag-svg");
  svg.innerHTML = "";
  const W = 1040, H = 280, pad = {l: 60, r: 24, t: 16, b: 36};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  const getVal = m => {
    if (diagMode.startsWith("lambda_")) {
      const e = diagMode.split("_")[1];
      return m.efforts[e].lambda_after;
    }
    return m[diagMode];
  };

  let maxStep = 1, minY = Infinity, maxY = -Infinity;
  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    DATA.runs[rid].metrics.forEach(m => {
      maxStep = Math.max(maxStep, m.step);
      const v = getVal(m);
      minY = Math.min(minY, v);
      maxY = Math.max(maxY, v);
    });
  });
  if (!isFinite(minY)) return;
  if (Math.abs(maxY - minY) < 1e-6) { minY -= 0.05; maxY += 0.05; }
  const margin = (maxY - minY) * 0.1;
  minY = Math.max(0, minY - margin);
  maxY = maxY + margin;

  const sx = s => pad.l + ((s - 1) / Math.max(maxStep - 1, 1)) * pw;
  const sy = y => pad.t + ph - ((y - minY) / Math.max(maxY - minY, 1e-6)) * ph;

  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * (i / 4);
    const y = sy(yv);
    svg.appendChild(el("line", {x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#f3f4f6"}));
    svg.appendChild(el("text", {x: pad.l - 8, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#6b7280"}, yv.toFixed(3)));
  }
  for (let s = 1; s <= maxStep; s += Math.max(1, Math.floor(maxStep / 7))) {
    svg.appendChild(el("text", {x: sx(s), y: H - pad.b + 16, "text-anchor": "middle", "font-size": 11, fill: "#6b7280"}, `Step ${s}`));
  }

  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    const r = DATA.runs[rid];
    const pts = r.metrics.map(m => `${sx(m.step)},${sy(getVal(m))}`).join(" ");
    svg.appendChild(el("polyline", {points: pts, fill: "none", stroke: r.color, "stroke-width": 2.2}));
  });
}

function initRollouts() {
  const probSel = document.getElementById("rollout-prob");
  const effSel = document.getElementById("rollout-effort");
  if (!firstRun || !firstRun.rollouts.length) return;
  const lastRoll = firstRun.rollouts[firstRun.rollouts.length - 1];
  const samples = lastRoll.samples["medium"] || [];
  probSel.innerHTML = "";
  samples.forEach((s, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = `${s.problem_id} (gold: ${s.gold})`;
    probSel.appendChild(opt);
  });
  probSel.onchange = renderRollouts;
  effSel.onchange = renderRollouts;
  renderRollouts();
}

function renderRollouts() {
  const eff = document.getElementById("rollout-effort").value;
  const idx = parseInt(document.getElementById("rollout-prob").value || "0", 10);
  const grid = document.getElementById("rollout-grid");
  grid.innerHTML = "";
  let qText = "";
  suiteRunIds.forEach(rid => {
    if (!activeRuns.has(rid)) return;
    const r = DATA.runs[rid];
    if (!r.rollouts.length) return;
    const last = r.rollouts[r.rollouts.length - 1];
    const s = (last.samples[eff] || [])[idx];
    if (!s) return;
    qText = `<strong>${s.problem_id}</strong> (gold = <code>${s.gold}</code>): ${s.question}`;
    const box = document.createElement("div");
    box.className = "rollout-box";
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
        <span><span class="dot" style="background:${r.color};margin-right:5px"></span><strong>${r.label}</strong></span>
        <span class="badge ${s.correct ? 'ok' : 'no'}">${s.correct ? 'PASS' : 'FAIL'} · ${s.num_tokens} tok</span>
      </div>
      <div style="color:#6b7280;margin-top:4px;font-size:11.5px">Extracted: <code>${s.extracted ?? 'none'}</code>${s.truncated ? ' · truncated' : ''}</div>
      <pre></pre>
    `;
    box.querySelector("pre").textContent = s.completion;
    grid.appendChild(box);
  });
  document.getElementById("rollout-question").innerHTML = qText;
}

function renderAll() {
  renderPareto();
  renderSteer();
  renderSummary();
  renderDiag();
}

slider.oninput = () => {
  currentIdx = parseInt(slider.value, 10);
  renderPareto();
};

document.getElementById("play-btn").onclick = () => {
  playing = !playing;
  document.getElementById("play-btn").textContent = playing ? "⏸ Pause" : "▶ Play";
  if (playing) {
    if (currentIdx >= evalSteps.length - 1) currentIdx = 0;
    playTimer = setInterval(() => {
      currentIdx = (currentIdx + 1) % evalSteps.length;
      slider.value = currentIdx;
      renderPareto();
    }, 850);
  } else {
    clearInterval(playTimer);
  }
};

renderSuiteBar();
renderPills();
renderAll();
initRollouts();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="results/pareto_grpo_report.html")
    args = parser.parse_args()

    data = collect_data(Path(args.results_dir))
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    print(f"Wrote interactive report to {out_path} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
