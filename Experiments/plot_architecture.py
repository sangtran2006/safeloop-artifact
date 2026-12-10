"""Generate publication-ready SafeLoop Architecture Overview diagram (300 DPI)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str = "#1F2937",
    title_y: float = 0.72,
    sub_y: float = 0.32,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * title_y,
        title,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#111827",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * sub_y,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.4,
        color="#334155",
        linespacing=1.28,
        zorder=3,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    color: str = "#334155",
    connectionstyle: str = "arc3,rad=0.0",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=1.4,
        connectionstyle=connectionstyle,
        zorder=4,
    )
    ax.add_patch(arrow)
    if label:
        lx, ly = label_pos if label_pos is not None else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.22)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=color,
            zorder=5,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        )


def generate_architecture_diagram(out_path: Path) -> None:
    """Render SafeLoop closed-loop architecture diagram for IEEE two-column layout."""
    fig, ax = plt.subplots(figsize=(10.2, 4.1), dpi=300)
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # Background shaded zone for the SafeLoop verification loop
    loop_zone = FancyBboxPatch(
        (2.85, 0.28),
        10.45,
        5.82,
        boxstyle="round,pad=0.08,rounding_size=0.22",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(loop_zone)
    ax.text(
        8.08,
        5.82,
        r"SafeLoop Closed-Loop Repair & Verification ($t = 1 \dots T_{\max}$)",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#1E293B",
        zorder=3,
    )

    # 1. Task Input (Far Left)
    _draw_box(
        ax,
        0.15,
        3.45,
        2.15,
        1.55,
        r"Task Input $(P, T)$",
        "Prompt Spec,\nSignatures &\npytest Suite",
        facecolor="#E0ECFF",
        edgecolor="#4C72B0",
        title_y=0.76,
        sub_y=0.33,
    )

    # 2. Code LLM (Left inside loop)
    _draw_box(
        ax,
        3.15,
        3.45,
        2.45,
        1.55,
        r"Code LLM ($\mathcal{M}$)",
        "Initial Code $S_0$ &\nCandidate Patch\n$S_{\\mathrm{cand}}$",
        facecolor="#DBEAFE",
        edgecolor="#2563EB",
        title_y=0.76,
        sub_y=0.33,
    )

    # 3. Dual Verification (Center-top: Bandit + Pytest stacked)
    _draw_box(
        ax,
        6.35,
        4.35,
        2.75,
        1.10,
        "Static Analyzer",
        "Bandit SAST Scan\n(Rule ID, CWE, Sev, Line)",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        title_y=0.74,
        sub_y=0.31,
    )
    _draw_box(
        ax,
        6.35,
        2.95,
        2.75,
        1.10,
        "Dynamic Oracle",
        "pytest Execution\n(Pass Ratio + Traceback)",
        facecolor="#DCFCE7",
        edgecolor="#16A34A",
        title_y=0.74,
        sub_y=0.31,
    )

    # 4. Rollback Verification Gate (Right inside loop)
    _draw_box(
        ax,
        9.85,
        3.35,
        3.15,
        1.75,
        "Rollback Gate",
        r"Fitness $f(S_{\mathrm{cand}}) > f(S_t)$?" + "\nCommit or Rollback\n" + r"(Early-Stop at $R_{\max}$)",
        facecolor="#CCFBF1",
        edgecolor="#0D9488",
        title_y=0.79,
        sub_y=0.36,
    )

    # 5. Verified Output (Far Right)
    _draw_box(
        ax,
        14.05,
        3.45,
        2.20,
        1.55,
        "Verified Output",
        r"Best Program $S^*$" + "\n(0.0% Functional\nRegression)",
        facecolor="#D1FAE5",
        edgecolor="#059669",
        title_y=0.76,
        sub_y=0.33,
    )

    # 6. AST-Guided Slicing & Staged Verbalizer (Bottom inside loop)
    _draw_box(
        ax,
        5.55,
        0.58,
        7.45,
        1.50,
        "AST-Guided Slicer & Staged Diagnostic Verbalizer",
        "Innermost FunctionDef  |  Signature & Local Vars  |  Rule/CWE Hints\n"
        "Behavioral Invariants  |  Rollback Traceback  |  Fail-First Scheduling",
        facecolor="#FEE2E2",
        edgecolor="#D95F52",
        title_y=0.75,
        sub_y=0.31,
    )

    # Forward arrows
    _draw_arrow(ax, (2.36, 4.22), (3.08, 4.22), label=r"$P$", label_pos=(2.70, 4.52))
    _draw_arrow(ax, (5.66, 4.48), (6.28, 4.86))
    _draw_arrow(ax, (5.66, 3.96), (6.28, 3.52))
    _draw_arrow(ax, (9.16, 4.86), (9.78, 4.52))
    _draw_arrow(ax, (9.16, 3.52), (9.78, 3.92))
    _draw_arrow(
        ax,
        (13.06, 4.22),
        (13.98, 4.22),
        label="Done",
        label_pos=(13.52, 4.56),
        color="#059669",
    )

    # Feedback arrow: Rollback Gate -> AST Verbalizer
    _draw_arrow(
        ax,
        (11.42, 3.28),
        (11.42, 2.15),
        label="Remaining Alerts /\nRollback Traceback",
        label_pos=(10.22, 2.72),
        color="#B91C1C",
    )

    # Feedback arrow: AST Verbalizer -> Code LLM
    _draw_arrow(
        ax,
        (5.48, 1.33),
        (4.28, 3.38),
        label=r"Structured Prompt $P_{\mathrm{fix}}$",
        label_pos=(4.15, 1.85),
        color="#2563EB",
        connectionstyle="arc3,rad=-0.22",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram to {out_path}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    generate_architecture_diagram(base / "Paper" / "fig_safeloop_architecture.png")
