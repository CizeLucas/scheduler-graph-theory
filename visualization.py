"""
Scheduling project - presentation of the results.
- Text output: value matrix and validity check verdict.
- Graphical output: value matrix table + graph saved as PNG.
"""
from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

from algorithms import (NO_EDGE, NO_EDGE_SYMBOL, Matrix, Position,
                        get_edges, in_degrees)

if TYPE_CHECKING:
    from matplotlib.axes import Axes


# Known layout for the 13-node C01 table (0=alpha, 1..11=tasks, 12=beta)
# with vertices 2, 3, and 10 spaced away from the central cluster.
C01_LAYOUT: dict[int, Position] = {
    0: (-4.2, 0.0),
    1: (-2.2, 1.3),
    2: (-2.2, -2.5),
    3: (-0.4, -2.5),
    4: (-0.4, 0.2),
    5: (1.5, 1.8),
    6: (3.3, 1.2),
    7: (1.5, 0.4),
    8: (3.3, -0.4),
    9: (1.5, -1.0),
    10: (1.5, -2.7),
    11: (5.2, 0.2),
    12: (7.0, 0.2),
}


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


def draw_graph(ax: Axes, matrix: Matrix, ok: bool) -> None:
    """Draw the weighted directed graph on a matplotlib axis."""
    from matplotlib.patches import Circle, FancyArrowPatch

    size = len(matrix)
    alpha, beta = 0, size - 1
    pos = compute_layout(matrix)
    radius = 0.25
    edge_set = {(i, j) for i, j, _ in get_edges(matrix)}
    acyclic = all(pos[i][0] < pos[j][0] for i, j in edge_set if i != j)

    for i, j, w in get_edges(matrix):
        x1, y1 = pos[i]
        x2, y2 = pos[j]

        if i == j:
            ax.add_patch(
                Circle(
                    (x1, y1 + radius * 1.6),
                    radius * 0.8,
                    fill=False,
                    ec="#c0392b",
                    lw=1.4,
                )
            )
            ax.text(
                x1,
                y1 + radius * 2.9,
                str(w),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#c0392b",
            )
            continue

        # Keep most edges straight; curve only long-skip edges to avoid collisions.
        if acyclic:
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

        ax.add_patch(
            FancyArrowPatch(
                p1,
                p2,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>",
                mutation_scale=15,
                lw=1.2,
                color="#475569",
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
        )

        # Offset weight labels slightly toward the source to separate crossing edges.
        t = 0.36
        cx = (p1[0] + p2[0]) / 2 + rad * (p2[1] - p1[1])
        cy = (p1[1] + p2[1]) / 2 - rad * (p2[0] - p1[0])
        lx = (1 - t) ** 2 * p1[0] + 2 * t * (1 - t) * cx + t ** 2 * p2[0]
        ly = (1 - t) ** 2 * p1[1] + 2 * t * (1 - t) * cy + t ** 2 * p2[1]

        ax.text(
            lx,
            ly,
            str(w),
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            color="#1d3557",
            zorder=3,
            bbox=dict(
                boxstyle="round,pad=0.14",
                fc="white",
                ec="#cbd5e1",
                lw=0.6,
                alpha=0.96,
            ),
        )

    for v, (x, y) in pos.items():
        fill = "#f4a261" if v in (alpha, beta) else "#a8dadc"
        ax.add_patch(
            Circle(
                (x, y),
                radius,
                fc=fill,
                ec="#1d3557",
                lw=1.5,
                zorder=4,
            )
        )
        label = "α" if v == alpha else "β" if v == beta else str(v)
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            zorder=5,
        )

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Graph" + ("" if ok else "  (circular layout: cycle present)"),
        fontsize=11,
        fontweight="bold",
    )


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
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9 if size > 12 else 11)
    table.scale(1, 1.9)

    for (r, c), cell in table.get_celld().items():
        if r == 0 or c == -1:
            cell.set_facecolor("#1d3557")
            cell.set_text_props(color="white", fontweight="bold")
        elif cells[r - 1][c] != NO_EDGE_SYMBOL:
            cell.set_facecolor("#cfe8ea")
            cell.set_text_props(fontweight="bold")

    ax.set_title(f"Value matrix  ('{NO_EDGE_SYMBOL}' = no edge)", fontsize=11)


def visualize(
    matrix: Matrix,
    ok: bool,
    title: str = "",
    save_path: str | None = "scheduling_result.png",
    show: bool = True,
) -> None:
    """Display the value matrix in text and save/show the combined PNG figure."""
    display_matrix(matrix)

    import matplotlib

    if save_path and not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = len(matrix)
    fig, (ax_m, ax_g) = plt.subplots(
        1,
        2,
        figsize=(max(14, size * 0.95 + 8), max(6.5, size * 0.58 + 2)),
        gridspec_kw={"width_ratios": [1, 1.35]},
    )
    draw_matrix(ax_m, matrix)
    draw_graph(ax_g, matrix, ok)

    verdict = "scheduling graph ✔" if ok else "NOT a scheduling graph ✘"
    fig.suptitle(
        f"{title}  —  {verdict}".strip(" —"),
        fontsize=13,
        fontweight="bold",
        color="#2a9d8f" if ok else "#c0392b",
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)