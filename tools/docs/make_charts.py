#!/usr/bin/env python3
"""Generate publication-grade light & dark PNG charts for README.md.

Usage:
    python3 tools/docs/make_charts.py

Outputs light and dark 200-DPI PNGs into docs/charts/ for GitHub <picture> embedding:
    - multi_stream_scaling-{light,dark}.png   (1 vs 4 vs 8 concurrent streams, all 6 packs)
    - depth_scaling-{light,dark}.png          (prompt processing & plain decode vs context depth)
    - session_speed-{light,dark}.png          (single-stream real coding session replay)
    - quality_eval-{light,dark}.png           (HumanEval-164, GSM8K-100, Agent-Tool-20)
"""
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-osmos")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "charts"

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "fg": "#1F2328",
        "muted": "#57606A",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "s1": "#3B82F6",       # Blue
        "s4": "#10B981",       # Emerald
        "s8": "#F59E0B",       # Amber
        "he": "#2563EB",       # Royal Blue
        "gsm": "#059669",      # Emerald
        "tool": "#D97706",     # Amber
        "models": {
            "osmos1.7b":  "#7C3AED",  # Violet
            "Ink2-Mini":  "#0284C7",  # Sky Blue
            "Qwen3.8":    "#059669",  # Emerald
            "DeepSeek":   "#EA580C",  # Orange
            "Hy4-flash":  "#DB2777",  # Rose
            "Ink2-Small": "#4F46E5",  # Indigo
        },
        "sess_bar": ["#7C3AED", "#0284C7", "#059669", "#EA580C", "#DB2777", "#4F46E5"],
    },
    "dark": {
        "bg": "#0D1117",
        "panel": "#131922",
        "fg": "#E6EDF3",
        "muted": "#8B949E",
        "grid": "#242C38",
        "spine": "#30363D",
        "s1": "#60A5FA",       # Bright Blue
        "s4": "#34D399",       # Bright Emerald
        "s8": "#FBBF24",       # Bright Amber
        "he": "#60A5FA",
        "gsm": "#34D399",
        "tool": "#FBBF24",
        "models": {
            "osmos1.7b":  "#C084FC",  # Soft Violet
            "Ink2-Mini":  "#38BDF8",  # Sky Cyan
            "Qwen3.8":    "#34D399",  # Mint Emerald
            "DeepSeek":   "#FB923C",  # Bright Orange
            "Hy4-flash":  "#F472B6",  # Bright Rose
            "Ink2-Small": "#818CF8",  # Soft Indigo
        },
        "sess_bar": ["#C084FC", "#38BDF8", "#34D399", "#FB923C", "#F472B6", "#818CF8"],
    },
}


def setup_rc(t):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "axes.edgecolor": t["spine"],
        "axes.facecolor": t["panel"],
        "figure.facecolor": t["bg"],
        "text.color": t["fg"],
        "axes.labelcolor": t["fg"],
        "xtick.color": t["fg"],
        "ytick.color": t["muted"],
        "grid.color": t["grid"],
        "grid.linewidth": 0.8,
        "axes.linewidth": 0.9,
    })


def style_ax(ax, t, grid_axis="y"):
    ax.set_facecolor(t["panel"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["spine"])
    ax.spines["bottom"].set_color(t["spine"])
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Chart 1: Multi-Stream Decode Scaling (1 vs 4 vs 8 concurrent streams)
# ---------------------------------------------------------------------------
def make_multi_stream(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig = plt.figure(figsize=(12.2, 5.1), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[4.8, 1.35], wspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Frontier MoE models (drafted decode_bench.py, bit-exact across 1/4/8 streams)
    labels_f = [
        "Qwen3.8\n177B · 32K*",
        "Ink2-Mini\n26B · 1M",
        "DeepSeek\n768B · 32K",
        "Hy4-flash\n220B · 1M",
        "Ink2-Small\n512K q8",
    ]
    s1_f = [40.1, 35.5, 26.5, 18.4, 14.7]
    s4_f = [78.1, 73.1, 50.6, 44.2, 26.9]
    s8_f = [109.6, 97.9, 63.5, 52.1, 19.9]

    x = np.arange(len(labels_f))
    w = 0.255
    b1 = ax1.bar(x - w, s1_f, width=w, color=t["s1"], label="1 stream", zorder=3, edgecolor="none")
    b4 = ax1.bar(x,     s4_f, width=w, color=t["s4"], label="4 streams", zorder=3, edgecolor="none")
    b8 = ax1.bar(x + w, s8_f, width=w, color=t["s8"], label="8 streams", zorder=3, edgecolor="none")

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_f, fontsize=9.5, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=10, fontweight="semibold", labelpad=8)
    ax1.set_ylim(0, 128)
    ax1.set_title("Frontier MoE Models (Speculative Drafted)", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (b1, b4, b8):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=8.0, fontweight="semibold", color=t["fg"],
            )

    # Compact helper (osmos1.7b plain decode_bench.py)
    x2 = np.array([0.0])
    w2 = 0.255
    c1 = ax2.bar(x2 - w2, [101.0], width=w2, color=t["s1"], zorder=3)
    c4 = ax2.bar(x2,      [360.8], width=w2, color=t["s4"], zorder=3)
    c8 = ax2.bar(x2 + w2, [544.6], width=w2, color=t["s8"], zorder=3)

    style_ax(ax2, t, "y")
    ax2.set_xticks([0.0])
    ax2.set_xticklabels(["osmos1.7b\n1.7B · plain"], fontsize=9.5, fontweight="medium")
    ax2.set_xlim(-0.55, 0.55)
    ax2.set_ylim(0, 635)
    ax2.set_title("Compact Helper", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (c1, c4, c8):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 9,
                f"{h:.0f}", ha="center", va="bottom",
                fontsize=8.3, fontweight="semibold", color=t["fg"],
            )

    fig.suptitle(
        "Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=[b1, b4, b8],
        labels=["1 stream", "4 streams", "8 streams"],
        loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=3, frameon=False, fontsize=9.8, handlelength=1.4, columnspacing=2.0,
    )
    fig.text(
        0.5, 0.015,
        "AMD Strix Halo 128 GB (performance) · decode_bench.py (2K prompt / 128 decode, 0 hash diffs)  ·  "
        "*Qwen3.8 @ 512K S=4 reaches 84.1 tok/s; Ink2-Small peaks at S=4 due to SSD streaming",
        ha="center", va="bottom", fontsize=7.8, color=t["muted"],
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.145)
    fig.savefig(OUT_DIR / f"multi_stream_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 2: Prompt Processing & Decode Speed Across Context Depth (4K -> 1M)
# ---------------------------------------------------------------------------
def make_depth_scaling(mode):
    t = THEMES[mode]
    setup_rc(t)

    # Uniform v0.22.0 depth sweep (4K, 16K, 32K, 64K, 128K; +250K for osmos1.7b)
    d_base = [4, 16, 32, 64, 128]  # K tokens

    pp_v22 = {
        "osmos1.7b":  ([4, 16, 32, 64, 128, 250], [6962.4, 4719.2, 4426.6, 4268.5, 4138.6, 3983.8]),
        "Ink2-Mini":  (d_base, [1390.2, 1350.7, 1299.1, 1203.3, 1034.3]),
        "Qwen3.8":    (d_base, [939.1,  878.9,  856.0,  830.4,  791.2]),
        "Hy4-flash":  (d_base, [411.3,  517.9,  537.8,  545.0,  538.1]),
        "DeepSeek":   (d_base, [166.2,  372.0,  467.7,  536.3,  539.4]),
        "Ink2-Small": (d_base, [352.4,  353.2,  336.6,  312.0,  288.4]),
    }

    # Existing measured full-prompt 0->D endpoints (ink2_engine / multi-needle at performance)
    pp_ext = {
        "Ink2-Mini":  ([128, 256, 512], [1034.3, 776.1, 522.9]),
        "Qwen3.8":    ([128, 508],      [791.2,  639.4]),
        "Hy4-flash":  ([128, 1014],     [538.1,  406.6]),
        "DeepSeek":   ([128, 1013],     [539.4,  285.4]),
        "Ink2-Small": ([128, 256],      [288.4,  235.8]),
    }

    # Uniform v0.22.0 plain single-stream decode vs depth (zero draft-text acceptance noise)
    dec_v22 = {
        "osmos1.7b":  ([4, 16, 32, 64, 128, 250], [97.90, 90.53, 89.85, 89.02, 86.01, 83.11]),
        "Qwen3.8":    (d_base, [30.20, 29.85, 29.40, 28.66, 27.36]),
        "Ink2-Mini":  (d_base, [28.76, 27.56, 26.25, 23.73, 19.89]),
        "Ink2-Small": (d_base, [22.64, 22.06, 21.15, 19.67, 17.23]),
        "DeepSeek":   (d_base, [20.25, 19.96, 19.83, 19.66, 19.52]),
        "Hy4-flash":  (d_base, [17.84, 17.67, 17.62, 17.49, 17.23]),
    }

    fig = plt.figure(figsize=(13.6, 5.7), dpi=200)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.20)

    # Left panel: Prompt Processing (4K -> 1M, log y)
    ax_pp = fig.add_subplot(outer[0])
    style_ax(ax_pp, t, "both")
    ax_pp.set_xscale("log", base=2)
    ax_pp.set_yscale("log")

    order = ["osmos1.7b", "Ink2-Mini", "Qwen3.8", "Hy4-flash", "DeepSeek", "Ink2-Small"]
    markers = {
        "osmos1.7b": "o", "Ink2-Mini": "s", "Qwen3.8": "^",
        "Hy4-flash": "D", "DeepSeek": "v", "Ink2-Small": "P",
    }

    handles = []
    for name in order:
        col = t["models"][name]
        xs, ys = pp_v22[name]
        ln, = ax_pp.plot(
            xs, ys, color=col, linewidth=2.3, marker=markers[name], markersize=5.8,
            label=name, zorder=4,
        )
        handles.append(ln)
        if name in pp_ext:
            ex, ey = pp_ext[name]
            ax_pp.plot(
                ex, ey, color=col, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3,
            )
            ax_pp.plot(
                ex[1:], ey[1:], color=col, linestyle="none",
                marker=markers[name], markersize=5.8,
                markerfacecolor=t["panel"], markeredgewidth=1.7, zorder=4,
            )

    # End-of-line value tags on left panel (hand-tuned offsets for zero collisions)
    pp_tags = {
        "osmos1.7b":  (250,  3983.8, "3,984", (6, 2)),
        "Ink2-Mini":  (512,  522.9,  "523",   (6, -1)),
        "Qwen3.8":    (508,  639.4,  "639",   (6, 2)),
        "Hy4-flash":  (1014, 406.6,  "407",   (6, 0)),
        "DeepSeek":   (1013, 285.4,  "285",   (6, -1)),
        "Ink2-Small": (256,  235.8,  "236",   (6, -2)),
    }
    for name, (px, py, txt, (dx, dy)) in pp_tags.items():
        ax_pp.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center",
        )

    ax_pp.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_pp.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_pp.xaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_xlim(3.3, 1850)

    yt = [150, 250, 400, 600, 1000, 2000, 4000, 7000]
    ax_pp.set_yticks(yt)
    ax_pp.set_yticklabels(["150", "250", "400", "600", "1K", "2K", "4K", "7K"], fontsize=8.8)
    ax_pp.yaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_ylim(130, 9600)
    ax_pp.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_ylabel("Prompt Prefill Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_title("Prompt Processing vs Context Depth (0 → D)", fontsize=10.8, fontweight="semibold", pad=10)

    # Subtle callout for cold 4K SSD Engram warmup on DeepSeek
    ax_pp.annotate(
        "cold 4K SSD\nEngram warmup",
        xy=(4, 166.2), xytext=(11, 168),
        fontsize=7.4, color=t["muted"], va="center",
        arrowprops=dict(arrowstyle="->", color=t["muted"], lw=0.8, shrinkA=2, shrinkB=4),
    )

    # Right panel: Broken-axis Plain Decode Speed vs Context Depth (4K -> 250K)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.0, 3.0], hspace=0.10)
    ax_top = fig.add_subplot(right_gs[0])
    ax_bot = fig.add_subplot(right_gs[1], sharex=ax_top)

    style_ax(ax_top, t, "both")
    style_ax(ax_bot, t, "both")
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    ax_top.set_xscale("log", base=2)
    ax_bot.set_xscale("log", base=2)

    # Top strip: osmos1.7b
    ox, oy = dec_v22["osmos1.7b"]
    ax_top.plot(ox, oy, color=t["models"]["osmos1.7b"], linewidth=2.3, marker="o", markersize=5.8, zorder=4)
    ax_top.annotate(
        "97.9", xy=(4, 97.90), xytext=(0, 6), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["osmos1.7b"], ha="center",
    )
    ax_top.annotate(
        "83.1", xy=(250, 83.11), xytext=(6, 0), textcoords="offset points",
        fontsize=8.2, fontweight="semibold", color=t["models"]["osmos1.7b"], va="center",
    )
    ax_top.set_ylim(77, 112)
    ax_top.set_yticks([80, 90, 100])
    ax_top.set_yticklabels(["80", "90", "100"], fontsize=8.8)
    ax_top.set_title("Single-Stream Plain Decode vs Context Depth", fontsize=10.8, fontweight="semibold", pad=10)

    # Bottom main panel: 5 frontier MoE models (14 -> 33 tok/s)
    for name in ["Qwen3.8", "Ink2-Mini", "Ink2-Small", "DeepSeek", "Hy4-flash"]:
        col = t["models"][name]
        xs, ys = dec_v22[name]
        ax_bot.plot(xs, ys, color=col, linewidth=2.3, marker=markers[name], markersize=5.8, zorder=4)

    # Clean non-overlapping right-side annotations at 128K
    dec_tags = {
        "Qwen3.8":    (128, 27.36, "27.4  (−9%)",  (7,  0)),
        "Ink2-Mini":  (128, 19.89, "19.9  (−31%)", (7,  6)),
        "DeepSeek":   (128, 19.52, "19.5  (−4%)",  (7, -6)),
        "Ink2-Small": (128, 17.23, "17.2  (−24%)", (7,  5)),
        "Hy4-flash":  (128, 17.23, "17.2  (−3%)",  (7, -6)),
    }
    for name, (px, py, txt, (dx, dy)) in dec_tags.items():
        ax_bot.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center",
        )

    ax_bot.set_ylim(14.5, 32.8)
    ax_bot.set_yticks([15, 18, 21, 24, 27, 30])
    ax_bot.set_yticklabels(["15", "18", "21", "24", "27", "30"], fontsize=8.8)
    ax_bot.set_xticks([4, 16, 32, 64, 128, 256])
    ax_bot.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K"], fontsize=8.8)
    ax_bot.xaxis.set_minor_locator(ticker.NullLocator())
    ax_top.set_xlim(3.3, 440)
    ax_bot.set_xlim(3.3, 440)
    ax_bot.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_bot.set_ylabel("Plain Decode Speed (tok/s)", fontsize=9.8, fontweight="semibold", labelpad=6)

    # Crisp diagonal axis-break ticks between ax_top and ax_bot
    d = 0.015
    kw = dict(transform=ax_top.transAxes, color=t["spine"], clip_on=False, lw=1.2)
    ax_top.plot((-d, +d), (-d * 2.5, +d * 2.5), **kw)
    kw["transform"] = ax_bot.transAxes
    ax_bot.plot((-d, +d), (1 - d * 0.9, 1 + d * 0.9), **kw)

    fig.suptitle(
        "Context-Depth Scaling: Prompt Processing & Decode Speed (4K → 1M)",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=handles, labels=order,
        loc="upper center", bbox_to_anchor=(0.5, 0.918),
        ncol=6, frameon=False, fontsize=9.3, handlelength=2.0, columnspacing=1.5,
    )
    fig.text(
        0.5, 0.014,
        "Solid lines: uniform v0.22.0 sweep (4K–128K; 250K for osmos1.7b, shipped KV/budget)  ·  "
        "Dashed extensions: measured 256K–1M full-prompt endpoints (ink2_engine / multi-needle)\n"
        "Plain decode isolates per-architecture KV scaling without draft acceptance variance (see table below for drafted decode)",
        ha="center", va="bottom", fontsize=7.9, color=t["muted"], linespacing=1.4,
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.795, bottom=0.17)
    fig.savefig(OUT_DIR / f"depth_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 3: Single-Stream Coding Session Decode Speed
# ---------------------------------------------------------------------------
def make_session_speed(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(10.4, 4.3), dpi=200)
    style_ax(ax, t, "x")

    packs = [
        "osmos1.7b (1.7B)",
        "Ink2-Mini (26B)",
        "Qwen3.8 (177B)",
        "DeepSeek (768B)",
        "Hy4-flash (220B)",
        "Ink2-Small (512K)",
    ]
    speeds = [91.9, 81.1, 66.9, 42.8, 35.3, 33.1]
    notes = [
        "91.9 tok/s   ·  256K · plain (LSA)",
        "81.1 tok/s   ·  1M · T=1.0 · q8 KV · drafted",
        "66.9 tok/s   ·  512K · 100% resident · MTP",
        "42.8 tok/s   ·  1M · greedy (37.0 sampled) · DSpark",
        "35.3 tok/s   ·  1M · DFly2 drafter",
        "33.1 tok/s   ·  512K · T=1.0 · q8 KV · drafted",
    ]
    y = np.arange(len(packs))[::-1]
    bars = ax.barh(y, speeds, height=0.60, color=t["sess_bar"], zorder=3, edgecolor="none")

    ax.set_yticks(y)
    ax.set_yticklabels(packs, fontsize=9.8, fontweight="semibold")
    ax.set_xlim(0, 146)
    ax.set_xlabel("Median Decode Speed (tok/s)", fontsize=10, fontweight="semibold", labelpad=7)
    ax.set_title(
        "Single-Stream Coding Session Decode Speed (osmos-api Replay)",
        fontsize=12.8, fontweight="bold", pad=12, color=t["fg"],
    )

    for bar, note in zip(bars, notes):
        w = bar.get_width()
        ax.text(
            w + 2.0, bar.get_y() + bar.get_height() / 2,
            note, va="center", ha="left", fontsize=8.8, fontweight="medium", color=t["fg"],
        )

    fig.text(
        0.5, 0.018,
        "tools/serve/session_bench.py --fast · real multi-turn rig coding session · 10/10 replays, 80/80 steps bit-exact, 0 loops",
        ha="center", va="bottom", fontsize=8.0, color=t["muted"],
    )

    fig.subplots_adjust(left=0.175, right=0.975, top=0.87, bottom=0.185)
    fig.savefig(OUT_DIR / f"session_speed-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 4: Coding, Math & Tool-Calling Quality
# ---------------------------------------------------------------------------
def make_quality_eval(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(11.4, 4.8), dpi=200)
    style_ax(ax, t, "y")

    packs = [
        "Ink2-Small\n(P=4 · high)",
        "Hy4-flash\n(P=4 · high)",
        "Ink2-Mini\n(P=8 · high)",
        "DeepSeek\n(P=4 · max)",
        "Qwen3.8\n(P=4 · xhigh)",
        "osmos1.7b\n(P=8 · high)",
    ]
    he   = [93.9, 93.3, 92.1, 90.9, 90.2, 67.1]
    gsm  = [97.0, 98.0, 96.0, 99.0, 97.0, 94.0]
    tool = [95.0, 95.0, 80.0, 85.0, 85.0, 70.0]

    x = np.arange(len(packs))
    w = 0.255
    b1 = ax.bar(x - w, he,   width=w, color=t["he"],   label="HumanEval-164", zorder=3)
    b2 = ax.bar(x,     gsm,  width=w, color=t["gsm"],  label="GSM8K-100",     zorder=3)
    b3 = ax.bar(x + w, tool, width=w, color=t["tool"], label="Agent-Tool-20", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(packs, fontsize=9.4, fontweight="medium")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.0)
    ax.set_ylabel("Pass / Accuracy (%)", fontsize=10, fontweight="semibold", labelpad=8)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.5,
                f"{h:.1f}" if h % 1 else f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.9, fontweight="semibold", color=t["fg"],
            )

    fig.suptitle(
        "Coding, Math & Tool-Calling Quality at Shipped Defaults",
        fontsize=13.2, fontweight="bold", y=0.97, color=t["fg"],
    )
    fig.legend(
        handles=[b1, b2, b3],
        labels=["HumanEval-164 (code)", "GSM8K-100 (math)", "Agent-Tool-20 (tool calling)"],
        loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=3, frameon=False, fontsize=9.6, handlelength=1.4, columnspacing=1.8,
    )
    fig.text(
        0.5, 0.015,
        "End-to-end through osmos-api (ctx=16384, max_tokens=4096) · 1,704 items · 0 HTTP/engine errors · 0 tool-parse errors",
        ha="center", va="bottom", fontsize=8.0, color=t["muted"],
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.815, bottom=0.16)
    fig.savefig(OUT_DIR / f"quality_eval-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        make_multi_stream(mode)
        make_depth_scaling(mode)
        make_session_speed(mode)
        make_quality_eval(mode)
    print(f"Generated 8 charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
