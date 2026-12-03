"""
Scheduling project - presentation of the results.
- Text output: value matrix and validity check verdict.
- Graphical output: value matrix table + graph (critical path highlighted)
  + results table (rank, earliest/latest dates, total float), saved as PNG.
"""
from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING
from matplotlib.transforms import Bbox

from algorithms import (NO_EDGE, NO_EDGE_SYMBOL, Matrix, Position, Results,
                        critical_edges, get_edges, in_degrees)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

CRITICAL_COLOR = "#e63946"


# ======================================================================
# 1. TEXT OUTPUT
# ======================================================================
def format_matrix(matrix: Matrix) -> str:
    """Return the value matrix as an aligned string ('*' = no edge)."""
    size = len(matrix)
    cells = [
        [NO_EDGE_SYMBOL if w is NO_EDGE else str(w) for w in row]
        for row in matrix
    ]
    width = max(len(str(size - 1)), max(len(c) for row in cells for c in row)) + 1
    header = " " * width + "|" + "".join(f"{j:>{width}}" for j in range(size))
    sep = "-" * width + "+" + "-" * (width * size)
    rows = [
        f"{i:>{width}}|" + "".join(f"{c:>{width}}" for c in cells[i])
        for i in range(size)
    ]
    return "\n".join([header, sep] + rows)


def display_matrix(matrix: Matrix) -> None:
    """Print the value matrix from the in-memory structure."""
    print(
        "\n* Value Matrix  (rows = from, columns = to, "
        f"'{NO_EDGE_SYMBOL}' = no edge)"
    )
    print(format_matrix(matrix))


def report_checks(problems: list[str]) -> bool:
    """Print whether the graph is valid and list any failed checks."""
    if not problems:
        print("-> This is a scheduling graph")
        return True
    print(
        "\n-> This is NOT a scheduling graph. "
        f"{len(problems)} check(s) failed:"
    )
    for k, msg in enumerate(problems, start=1):
        print(f"   [{k}] {msg}")
    return False


# ======================================================================
# 2. GRAPH LAYOUT & VISUALISATION
# ======================================================================
# Known layout for the 13-node C01 table (0=alpha, 1..11=tasks, 12=beta),
# taken from the hand-drawn reference graph (edges drawn straight).
C01_LAYOUT: dict[int, Position] = {
    0: (0.25, -2.19),
    1: (1.56, -2.59),
    2: (1.56, -1.56),
    3: (3.50, -1.81),
    4: (2.69, -4.50),
    5: (3.69, -2.97),
    6: (4.94, -3.38),
    7: (5.19, -5.19),
    8: (4.81, -4.38),
    9: (5.12, -6.31),
    10: (4.31, -0.25),
    11: (6.38, -2.50),
    12: (8.44, -2.25),
}


def compute_layout(matrix: Matrix) -> dict[int, Position]:
    """
    Compute vertex coordinates.
    Uses a clean spaced layout for C01, longest-path layering for general DAGs,
    or a circle when a cycle exists.
    """
    size = len(matrix)
    if size == len(C01_LAYOUT):
        return dict(C01_LAYOUT)

    indeg = in_degrees(matrix)
    level = [0] * size
    queue = deque(v for v in range(size) if indeg[v] == 0)
    done = 0

    while queue:
        u = queue.popleft()
        done += 1
        for v in range(size):
            if matrix[u][v] is not NO_EDGE:
                level[v] = max(level[v], level[u] + 1)
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)

    if done < size:
        return {
            v: (math.cos(2 * math.pi * v / size), math.sin(2 * math.pi * v / size))
            for v in range(size)
        }

    # Place sink (beta) in the last column.
    level[size - 1] = max(level)

    columns: dict[int, list[int]] = {}
    for v in range(size):
        columns.setdefault(level[v], []).append(v)

    pos: dict[int, Position] = {}
    for lvl, verts in columns.items():
        ordered = sorted(verts)
        for k, v in enumerate(ordered):
            pos[v] = (lvl * 2.0, ((len(ordered) - 1) / 2.0 - k) * 1.6)
    return pos


def draw_graph(ax: Axes, matrix: Matrix, ok: bool,
               results: Results | None = None) -> None:
    """Draw the weighted directed graph (critical path highlighted if solved)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch

    size = len(matrix)
    alpha, beta = 0, size - 1
    pos = compute_layout(matrix)
    radius = 0.25
    edge_set = {(i, j) for i, j, _ in get_edges(matrix)}
    acyclic = all(pos[i][0] < pos[j][0] for i, j in edge_set if i != j)
    fixed_layout = size == len(C01_LAYOUT)
    crit_edges = critical_edges(matrix, results) if results else set()
    crit_nodes = ({v for v in range(size) if results["total_float"][v] == 0}
                  if results else set())

    for i, j, w in get_edges(matrix):
        x1, y1 = pos[i]
        x2, y2 = pos[j]

        if i == j:
            ax.add_patch(Circle((x1, y1 + radius * 1.6), radius * 0.8,
                                fill=False, ec="#c0392b", lw=1.4))
            ax.text(x1, y1 + radius * 2.9, str(w), ha="center", fontsize=8.5,
                    fontweight="bold", color="#c0392b")
            continue

        # Keep most edges straight; curve only long-skip edges to avoid collisions.
        if fixed_layout:
            rad = 0.0
        elif acyclic:
            dx_col = x2 - x1
            rad = 0.0
            if dx_col > 3.2:
                rad = 0.14 if (i + j) % 2 == 0 else -0.14
        else:
            rad = 0.2 if (j, i) in edge_set else 0.08

        # Trim endpoints to node borders so arrowheads stay clear.
        dist = math.hypot(x2 - x1, y2 - y1) or 1.0
        ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
        p1 = (x1 + ux * radius, y1 + uy * radius)
        p2 = (x2 - ux * radius, y2 - uy * radius)

        is_crit = (i, j) in crit_edges
        ax.add_patch(FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
            mutation_scale=17 if is_crit else 15,
            lw=2.4 if is_crit else 1.1,
            color=CRITICAL_COLOR if is_crit else "#94a3b8",
            shrinkA=0, shrinkB=0, zorder=2 if is_crit else 1))

        # Offset weight labels slightly toward the source to separate crossing edges.
        t = 0.36
        cx = (p1[0] + p2[0]) / 2 + rad * (p2[1] - p1[1])
        cy = (p1[1] + p2[1]) / 2 - rad * (p2[0] - p1[0])
        lx = (1 - t) ** 2 * p1[0] + 2 * t * (1 - t) * cx + t ** 2 * p2[0]
        ly = (1 - t) ** 2 * p1[1] + 2 * t * (1 - t) * cy + t ** 2 * p2[1]

        ax.text(lx, ly, str(w), fontsize=8.5, fontweight="bold",
                ha="center", va="center",
                color=CRITICAL_COLOR if is_crit else "#1d3557", zorder=3,
                bbox=dict(boxstyle="round,pad=0.14", fc="white",
                          ec=CRITICAL_COLOR if is_crit else "#cbd5e1",
                          lw=0.8 if is_crit else 0.6, alpha=0.96))

    for v, (x, y) in pos.items():
        fill = "#f4a261" if v in (alpha, beta) else "#a8dadc"
        is_crit = v in crit_nodes
        ax.add_patch(Circle((x, y), radius, fc=fill,
                            ec=CRITICAL_COLOR if is_crit else "#1d3557",
                            lw=2.6 if is_crit else 1.5, zorder=4))
        label = "α" if v == alpha else "β" if v == beta else str(v)
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                fontweight="bold", zorder=5)
        if results:   # small "earliest / latest" tag under each vertex
            ax.text(x, y - radius - 0.17,
                    f"{results['earliest'][v]} / {results['latest'][v]}",
                    ha="center", va="top", fontsize=7.5, zorder=5,
                    color=CRITICAL_COLOR if is_crit else "#475569",
                    fontweight="bold" if is_crit else "normal")

    if results:
        ax.legend(
            handles=[Line2D([0], [0], color=CRITICAL_COLOR, lw=2.4,
                            label="Critical path (total float = 0)"),
                     Line2D([0], [0], color="#94a3b8", lw=1.1, label="Other edges"),
                     Line2D([0], [0], ls="none", label="x / y  under a vertex = "
                            "earliest / latest date")],
            loc="lower right", fontsize=8, frameon=True, framealpha=0.95,
            edgecolor="#cbd5e1")

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Graph" + ("" if ok else "  (circular layout: cycle present)"),
                 fontsize=11, fontweight="bold")


def draw_matrix(ax: Axes, matrix: Matrix) -> None:
    """Draw the value matrix (including alpha and beta) as a table."""
    size = len(matrix)
    alpha, beta = 0, size - 1

    def name(v: int) -> str:
        return "0 (α)" if v == alpha else f"{v} (β)" if v == beta else str(v)

    cells = [
        [NO_EDGE_SYMBOL if w is NO_EDGE else str(w) for w in row]
        for row in matrix
    ]
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        rowLabels=[name(v) for v in range(size)],
        colLabels=[name(v) for v in range(size)],
        cellLoc="center",
        bbox=Bbox.from_bounds(0.09, 0.0, 0.91, 1.0),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9 if size > 12 else 11)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0 or c == -1:
            cell.set_edgecolor("white")
            cell.set_facecolor("#1d3557")
            cell.set_text_props(color="white", fontweight="bold")
        elif cells[r - 1][c] != NO_EDGE_SYMBOL:
            cell.set_facecolor("#cfe8ea")
            cell.set_text_props(fontweight="bold")

    ax.set_title(f"Value matrix  ('{NO_EDGE_SYMBOL}' = no edge)",
                 fontsize=11, fontweight="bold", pad=10)


def draw_results_table(ax: Axes, results: Results) -> None:
    """
    One table, one column per vertex, with the rows:
    Rank / Earliest date / Latest date / Total float.
    Critical vertices (total float = 0) are highlighted.
    """
    size = len(results["rank"])
    alpha, beta = 0, size - 1
    rows = [("Rank", "rank"), ("Earliest date", "earliest"),
            ("Latest date", "latest"), ("Total float", "total_float")]
    cells = [[str(results[key][v]) for v in range(size)] for _, key in rows]
    crit = [results["total_float"][v] == 0 for v in range(size)]

    def name(v: int) -> str:
        return "α" if v == alpha else "β" if v == beta else str(v)

    ax.axis("off")
    table = ax.table(
        cellText=cells,
        rowLabels=[label for label, _ in rows],
        colLabels=[name(v) for v in range(size)],
        cellLoc="center",
        rowLoc="center",
        #bbox=[0.09, 0.0, 0.91, 1.0],
        bbox=Bbox.from_bounds(0.09, 0.0, 0.91, 1.0),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    float_row = len(rows)               # table row index of "Total float"
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(1.5)
        if r == 0:                                       # vertex header
            is_crit = crit[c]
            cell.set_facecolor(CRITICAL_COLOR if is_crit else "#1d3557")
            cell.set_text_props(color="white", fontweight="bold", fontsize=12)
        elif c == -1:                                    # row labels
            cell.set_facecolor("#1d3557")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            is_crit = crit[c]
            zebra = "#f1f5f9" if r % 2 else "#ffffff"
            cell.set_facecolor("#fde2e4" if is_crit else zebra)
            if r == float_row:
                cell.set_text_props(
                    fontweight="bold",
                    color=CRITICAL_COLOR if is_crit else "#2a9d8f")
            else:
                cell.set_text_props(color="#1d3557",
                                    fontweight="bold" if is_crit else "normal")

    ax.set_title("Scheduling results   (red columns = critical tasks, total float = 0)",
                 fontsize=11, fontweight="bold", pad=10)


def visualize(
    matrix: Matrix,
    ok: bool,
    title: str = "",
    save_path: str | None = "scheduling_result.png",
    show: bool = True,
    results: Results | None = None,
) -> None:
    """
    Display the value matrix in text and save/show the combined PNG figure:
    value matrix + graph, plus the results table when the graph was solved.
    """
    display_matrix(matrix)

    import matplotlib

    if save_path and not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    size = len(matrix)
    width = max(16, size * 0.95 + 8)
    top_h = max(6.0, size * 0.5 + 1.5)
    if results:
        fig = plt.figure(figsize=(width, top_h + 3.0), layout="constrained")
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.25],
                      height_ratios=[top_h, 2.4])
        ax_m, ax_g = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_r = fig.add_subplot(gs[1, :])
        draw_results_table(ax_r, results)
    else:
        fig, (ax_m, ax_g) = plt.subplots(
            1, 2, figsize=(width, top_h), layout="constrained",
            gridspec_kw={"width_ratios": [1, 1.25]})
    fig.set_layout_engine("constrained", h_pad=0.15, hspace=0.06, wspace=0.04)
    draw_matrix(ax_m, matrix)
    draw_graph(ax_g, matrix, ok, results)

    verdict = "scheduling graph ✔" if ok else "NOT a scheduling graph ✘"
    fig.suptitle(
        f"{title}  —  {verdict}".strip(" —"),
        fontsize=14,
        fontweight="bold",
        color="#2a9d8f" if ok else "#c0392b",
    )

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)
