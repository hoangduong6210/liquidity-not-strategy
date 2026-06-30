#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate publication figures for the workshop paper. Clean print style, no text overlap."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#444", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "figure.dpi": 150,
})
RED, GREEN, SLATE, BLUE, AMBER = "#d64550", "#2e8b57", "#5b6b7d", "#2b6cb0", "#d9893a"


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name), bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)
    print("  wrote", name)


# --- Fig 1: peak-multiple distribution (thin tail) ---
def fig_tail():
    bins = ["0–1×", "1–2×", "2–5×", "5–10×", "10–20×"]
    counts = [230, 120, 51, 4, 3]   # total 408; >=5x = 7 (1.7%)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    colors = [SLATE, SLATE, BLUE, AMBER, RED]
    bars = ax.bar(bins, counts, color=colors, width=0.66, edgecolor="white", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(0.6, 400)
    ax.set_ylabel("Tokens (log scale)")
    ax.set_xlabel("Peak price multiple reached")
    ax.set_title("Memecoin peak-multiple distribution: the fat tail is absent", fontsize=10.5, pad=8)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c * 1.12, str(c),
                ha="center", va="bottom", fontsize=8.5, color="#333")
    ax.annotate("only 1.7% reach ≥5×\nmax observed 16.5×",
                xy=(3.0, 4.6), xytext=(3.0, 110), fontsize=8.6, color=RED,
                ha="center", va="top",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))
    save(fig, "fig1_tail.png")


# --- Fig 2: exit-strategy EV (all negative) ---
def fig_exit():
    labels = ["1.5× cap\n(eat-early)", "convex\ntrail 30%", "convex\ntrail 50%", "hybrid\n2×+trail"]
    ev = [-1.91, -1.42, -1.82, -1.56]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    bars = ax.bar(labels, ev, color=RED, width=0.6, edgecolor="white", linewidth=0.6, alpha=0.9)
    ax.axhline(0, color="#222", lw=1.0)
    ax.text(3.45, 0.06, "break-even", ha="right", va="bottom", fontsize=8, color="#222")
    ax.set_ylim(-2.3, 0.45)
    ax.set_ylabel("Expectancy  (per trade, units of R)")
    ax.set_title("No exit strategy escapes negative expectancy", fontsize=10.5, pad=8)
    for b, v in zip(bars, ev):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.08, f"{v:.2f}R",
                ha="center", va="top", fontsize=8.8, color="#7a1f25", fontweight="bold")
    save(fig, "fig2_exit.png")


# --- Fig 3: illiquidity caps upside (paper vs realizable) ---
def fig_illiq():
    import numpy as np
    x = np.linspace(1, 12, 200)
    risk = 10.0
    paper = (x - 1.0) * risk                       # naive linear paper PnL
    cap = 0.5 * risk * 2.2                          # pool-cap ceiling (illustrative)
    realized = np.minimum(paper, cap)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(x, paper, color=BLUE, lw=2.0, label="paper PnL (uncapped, naive)")
    ax.plot(x, realized, color=GREEN, lw=2.2, label="realizable PnL (pool-capped)")
    ax.axhline(cap, color=SLATE, ls="--", lw=1.0)
    ax.text(8.6, cap + 1.7, "pool liquidity cap", ha="center", va="bottom",
            fontsize=8.4, color=SLATE)
    ax.fill_between(x, realized, paper, color=RED, alpha=0.10)
    ax.annotate("unrealizable\n(drained pool)", xy=(9, (cap + paper[-1]) / 2 * 0.0 + cap + 25),
                xytext=(6.2, 70), fontsize=8.4, color=RED, ha="center")
    ax.set_xlim(1, 12)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Exit price multiple (let-it-ride)")
    ax.set_ylabel("PnL  (USD, per $10 risk)")
    ax.set_title("Illiquidity caps upside: longer holds cannot extract more", fontsize=10.5, pad=8)
    ax.legend(loc="upper left", fontsize=8.4, framealpha=0.95)
    save(fig, "fig3_illiq.png")


# --- Fig 4: OOS selection EV with bootstrap CI ---
def fig_oos():
    labels = ["always-buy", "sentinel-proxy", "learned scorer"]
    ev = [-0.97, -3.57, -0.04]
    # CI only for scorer
    lo, hi = -2.43, 2.23
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    colors = [SLATE, RED, GREEN]
    bars = ax.bar(labels, ev, color=colors, width=0.55, edgecolor="white", linewidth=0.6, alpha=0.9)
    # CI error bar on scorer (index 2)
    ax.errorbar(2, ev[2], yerr=[[ev[2] - lo], [hi - ev[2]]], fmt="none",
                ecolor="#1f4d33", elinewidth=1.6, capsize=6, capthick=1.6)
    ax.axhline(0, color="#222", lw=1.0)
    ax.text(0.0, 0.12, "break-even", ha="center", va="bottom", fontsize=8, color="#222")
    ax.set_ylim(-4.0, 2.8)
    ax.set_ylabel("Expectancy  (per trade, units of R)")
    ax.set_title("Out-of-sample selection: improvement, but no clean edge", fontsize=10.5, pad=8)
    for b, v in zip(bars, ev):
        off = 0.12 if v >= 0 else -0.12
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.2f}R",
                ha="center", va=va, fontsize=8.8, color="#222", fontweight="bold")
    ax.text(2, hi + 0.15, "95% CI spans 0", ha="center", va="bottom", fontsize=8.2, color="#1f4d33")
    save(fig, "fig4_oos.png")


if __name__ == "__main__":
    fig_tail()
    fig_exit()
    fig_illiq()
    fig_oos()
    print("figures done ->", FIGS)
