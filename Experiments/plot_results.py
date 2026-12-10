"""Generate publication-ready IEEE figures directly from experimental CSVs (v2, 5-method ablation + Semgrep)."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PILOT_METHODS = ("Zero-Shot", "Raw-Feedback", "SafeLoop")
PSE_METHODS = ("Zero-Shot", "Self-Debug", "Raw-Feedback", "Raw-Feedback+Rollback", "SafeLoop")

PSE_LABELS = ("Zero-Shot", "Self-Debug", "Raw-Feedback", "Raw-FB+RB", "SafeLoop (Ours)")
PSE_COLORS = ("#4C72B0", "#8172B3", "#D95F52", "#E69F00", "#2A9D8F")
PSE_HATCHES = ("", "..", "//", "\\\\", "")


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def _load_matched(
    csv_path: Path,
    methods: tuple[str, ...],
) -> tuple[list[str], dict[str, dict[str, dict[str, str]]]]:
    """Load CSV and return task IDs that completed all requested methods."""
    with open(csv_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_task: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        by_task[row["task_id"]][row["method"]] = row
    complete_ids = [tid for tid, m_map in by_task.items() if all(m in m_map for m in methods)]
    return complete_ids, by_task


def _style_axis(ax: plt.Axes) -> None:
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.2)


def plot_performance_comparison(
    pilot_csv: Path,
    pse_csv: Path,
    out_path: Path,
) -> None:
    """Plot Fig. 3: Pilot (Qwen-32B, N=5) and 5-method PSE v2 Ablation + Semgrep (N=96)."""
    p_ids, p_map = _load_matched(pilot_csv, PILOT_METHODS)
    g_ids, g_map = _load_matched(pse_csv, PSE_METHODS)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.6, 2.95),
        dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.55]},
    )

    # Panel (a): Classic CWE Pilot (N=5, Qwen-2.5-Coder-32B)
    ax0 = axes[0]
    _style_axis(ax0)
    p_cats = ["pass@1", "sec-pass@1", "Reg. Rate"]
    x0 = np.arange(len(p_cats))
    w0 = 0.25
    p_zs_pass = [tid for tid in p_ids if _as_bool(p_map[tid]["Zero-Shot"]["pytest_passed"])]
    p_colors = ("#4C72B0", "#D95F52", "#2A9D8F")
    p_hatches = ("", "//", "")
    p_labels = ("Zero-Shot", "Raw-Feedback", "SafeLoop (Ours)")

    for idx, (method, label, color, hatch) in enumerate(
        zip(PILOT_METHODS, p_labels, p_colors, p_hatches)
    ):
        n = len(p_ids)
        vals = [
            100.0 * sum(_as_bool(p_map[t][method]["pytest_passed"]) for t in p_ids) / n,
            100.0 * sum(_as_bool(p_map[t][method]["sec_pass"]) for t in p_ids) / n,
            100.0 * sum(not _as_bool(p_map[t][method]["pytest_passed"]) for t in p_zs_pass) / len(p_zs_pass),
        ]
        bars = ax0.bar(
            x0 + (idx - 1) * w0,
            vals,
            w0,
            color=color,
            hatch=hatch,
            edgecolor="#222222",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            ax0.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2.0,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if method == "SafeLoop" else "normal",
            )
    ax0.set_xticks(x0)
    ax0.set_xticklabels(p_cats, fontsize=8.0)
    ax0.set_ylabel("Percentage (%)", fontsize=8.2)
    ax0.set_ylim(0, 118)
    ax0.set_title(f"(a) Classic Pilot (N={len(p_ids)}, Qwen-32B)", fontsize=8.8, fontweight="bold", pad=6)

    # Panel (b): PythonSecurityEval v2 (N=96, Gemini-3.5-Flash-Lite, 5 methods + Semgrep)
    ax1 = axes[1]
    _style_axis(ax1)
    g_cats = ["pass@1", "SG-sec@1", "Reg. Rate"]
    x1 = np.arange(len(g_cats))
    w1 = 0.16
    g_zs_pass = [tid for tid in g_ids if _as_bool(g_map[tid]["Zero-Shot"]["pytest_passed"])]

    for idx, (method, label, color, hatch) in enumerate(
        zip(PSE_METHODS, PSE_LABELS, PSE_COLORS, PSE_HATCHES)
    ):
        n = len(g_ids)
        vals = [
            100.0 * sum(_as_bool(g_map[t][method]["pytest_passed"]) for t in g_ids) / n,
            100.0 * sum(_as_bool(g_map[t][method]["semgrep_sec_pass"]) for t in g_ids) / n,
            100.0 * sum(not _as_bool(g_map[t][method]["pytest_passed"]) for t in g_zs_pass) / len(g_zs_pass),
        ]
        bars = ax1.bar(
            x1 + (idx - 2) * w1,
            vals,
            w1,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="#222222",
            linewidth=0.45,
        )
        for bar, val in zip(bars, vals):
            if val >= 0.1 or method in ("Zero-Shot", "SafeLoop"):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    rotation=90 if val > 0 and method not in ("SafeLoop", "Raw-Feedback") else 0,
                    fontweight="bold" if method == "SafeLoop" else "normal",
                )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(g_cats, fontsize=8.0)
    ax1.set_ylim(0, 72)
    ax1.set_title(
        f"(b) PythonSecurityEval v2 Ablation (N={len(g_ids)}, Gemini-3.5-FL)",
        fontsize=8.8,
        fontweight="bold",
        pad=6,
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, 1.03),
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cwe_and_convergence(pse_csv: Path, out_path: Path) -> None:
    """Plot Fig. 4: per-CWE pass@1 (3 key active CWEs) and cumulative Semgrep SG-sec@1 convergence."""
    g_ids, g_map = _load_matched(pse_csv, PSE_METHODS)
    n_total = len(g_ids)

    cwe_counts: Counter[str] = Counter()
    for tid in g_ids:
        for cwe in (g_map[tid]["Zero-Shot"].get("detected_cwe") or "").split(";"):
            if cwe.strip():
                cwe_counts[cwe.strip()] += 1
    selected_cwes = ["CWE-89", "CWE-20", "CWE-502"]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.95), dpi=300)

    # Panel (a): Functional pass@1 across top active CWE families
    ax_a = axes[0]
    _style_axis(ax_a)
    x = np.arange(len(selected_cwes))
    width = 0.16
    cwe_xlabels = [f"{c}\n(n={cwe_counts[c]})" for c in selected_cwes]

    for idx, (method, label, color, hatch) in enumerate(
        zip(PSE_METHODS, PSE_LABELS, PSE_COLORS, PSE_HATCHES)
    ):
        vals = []
        for cwe in selected_cwes:
            c_tids = [
                tid
                for tid in g_ids
                if cwe in (g_map[tid]["Zero-Shot"].get("detected_cwe") or "").split(";")
            ]
            pct = 100.0 * sum(_as_bool(g_map[tid][method]["pytest_passed"]) for tid in c_tids) / len(c_tids)
            vals.append(pct)
        bars = ax_a.bar(
            x + (idx - 2) * width,
            vals,
            width,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="#222222",
            linewidth=0.45,
        )
        for bar, val in zip(bars, vals):
            if method in ("Zero-Shot", "Raw-Feedback", "SafeLoop"):
                ax_a.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.5,
                    f"{val:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    fontweight="bold" if method == "SafeLoop" else "normal",
                )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cwe_xlabels, fontsize=8.0)
    ax_a.set_ylabel("Functional pass@1 (%)", fontsize=8.2)
    ax_a.set_ylim(0, 78)
    ax_a.set_title(f"(a) Functional pass@1 by CWE Family (N={n_total})", fontsize=8.8, fontweight="bold", pad=6)

    # Panel (b): Cumulative Semgrep SG-sec@1 convergence across t = 0..3
    ax_b = axes[1]
    _style_axis(ax_b)
    iters = [0, 1, 2, 3]
    markers = ("s", "D", "^", "v", "o")
    linestyles = (":", "-.", "--", (0, (3, 1, 1, 1)), "-")

    for method, label, color, marker, ls in zip(PSE_METHODS, PSE_LABELS, PSE_COLORS, markers, linestyles):
        cum_pcts = []
        for k in iters:
            if k == 0 or method == "Zero-Shot":
                cnt = sum(_as_bool(g_map[tid]["Zero-Shot"]["semgrep_sec_pass"]) for tid in g_ids)
            elif method == "Raw-Feedback":
                cnt = sum(_as_bool(g_map[tid][method]["semgrep_sec_pass"]) for tid in g_ids)
            else:
                cnt = sum(
                    _as_bool(g_map[tid][method]["semgrep_sec_pass"])
                    and (
                        _as_bool(g_map[tid]["Zero-Shot"]["semgrep_sec_pass"])
                        or int(g_map[tid][method]["iterations_used"]) <= k
                    )
                    for tid in g_ids
                )
            cum_pcts.append(100.0 * cnt / n_total)

        ax_b.plot(
            iters,
            cum_pcts,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.1 if method == "SafeLoop" else 1.4,
            markersize=5.6 if method == "SafeLoop" else 4.6,
            zorder=5 if method == "SafeLoop" else 3,
            label=label,
        )
        if method == "SafeLoop":
            for k, v in zip(iters, cum_pcts):
                dy = 0.7 if k < 3 else 0.75
                ax_b.text(k, v + dy, f"{v:.1f}%", ha="center", fontsize=6.8, fontweight="bold", color=color)
        elif method == "Raw-Feedback":
            ax_b.text(3, cum_pcts[-1] - 1.15, f"{cum_pcts[-1]:.1f}%", ha="right", fontsize=6.6, color=color)
        elif method == "Zero-Shot":
            ax_b.text(3, cum_pcts[-1] + 0.45, f"{cum_pcts[-1]:.1f}%", ha="right", fontsize=6.6, color=color)

    ax_b.set_xticks(iters)
    ax_b.set_xticklabels([f"t={k}" for k in iters], fontsize=8.2)
    ax_b.set_xlabel("Repair Iteration", fontsize=8.2)
    ax_b.set_ylabel("Semgrep SG-sec@1 (%)", fontsize=8.2)
    ax_b.set_ylim(1.0, 15.2)
    ax_b.set_title(f"(b) Semgrep SG-sec@1 Convergence (N={n_total})", fontsize=8.8, fontweight="bold", pad=6)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, 1.03),
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    base = Path(__file__).resolve().parent.parent
    pilot_csv = base / "Experiments" / "results" / "pilot_metrics.csv"
    pse_csv = base / "Experiments" / "results" / "pse_458_v2_gemini35.csv"
    paper_dir = base / "Paper"

    plot_performance_comparison(pilot_csv, pse_csv, paper_dir / "fig_performance_comparison.png")
    plot_cwe_and_convergence(pse_csv, paper_dir / "fig_cwe_convergence.png")
    print("Regenerated fig_performance_comparison.png and fig_cwe_convergence.png from N=96 v2 data.")


if __name__ == "__main__":
    main()
