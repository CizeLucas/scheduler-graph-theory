"""
Scheduling project - presentation of the results
================================================
- text output: matrix table and verdict of the checks
- graphical output: matrix table + graph, in one matplotlib window
"""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

from algorithms import (NO_EDGE, NO_EDGE_SYMBOL, Matrix, Position,
                        get_edges, in_degrees)

if TYPE_CHECKING:
    from matplotlib.axes import Axes


# ======================================================================
# 1. TEXT OUTPUT
# ======================================================================
def format_matrix(matrix: Matrix) -> str:
    """Return the value matrix as a nicely aligned string ('*' = no edge)."""
    size = len(matrix)
    cells = [[NO_EDGE_SYMBOL if w is NO_EDGE else str(w) for w in row]
             for row in matrix]
    width = max(len(str(size - 1)),
                max(len(c) for row in cells for c in row)) + 1
    header = " " * width + "|" + "".join(f"{j:>{width}}" for j in range(size))
    sep = "-" * width + "+" + "-" * (width * size)
    rows = [f"{i:>{width}}|" + "".join(f"{c:>{width}}" for c in cells[i])
            for i in range(size)]
    return "\n".join([header, sep] + rows)


def display_matrix(matrix: Matrix) -> None:
    """Display the matrix (always from the in-memory structure)."""
    print("\n* Value Matrix  (rows = from, columns = to, "
          f"'{NO_EDGE_SYMBOL}' = no edge)")
    print(format_matrix(matrix))


def report_checks(problems: list[str]) -> bool:
    """Print the verdict, with the reason(s) of each failed check."""
    if not problems:
        print("-> This is a scheduling graph")
        return True
    print("\n-> This is NOT a scheduling graph. "
          f"{len(problems)} check(s) failed:")
    for k, msg in enumerate(problems, start=1):
        print(f"   [{k}] {msg}")
    return False


# ======================================================================
# 4. VISUALISATION  (matrix table + graph, in one window)
# ======================================================================
def compute_layout(matrix: Matrix) -> dict[int, Position]:
    """
    Vertex positions. Acyclic graph -> layered layout (column = longest
    number of edges from the entry). Otherwise (cycle) -> circular layout.
    """
    size = len(matrix)
    # Kahn with longest-path layering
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

    if done < size:                                   # cycle -> circle
        return {v: (math.cos(2 * math.pi * v / size),
                    math.sin(2 * math.pi * v / size)) for v in range(size)}

    level[size - 1] = max(level)                      # beta in last column
    columns: dict[int, list[int]] = {}
    for v in range(size):
        columns.setdefault(level[v], []).append(v)
    pos: dict[int, Position] = {}
    for lvl, verts in columns.items():
        for k, v in enumerate(sorted(verts)):
            pos[v] = (lvl * 1.6, ((len(verts) - 1) / 2 - k) * 1.2)
    return pos


def draw_graph(ax: Axes, matrix: Matrix, ok: bool) -> None:
    """Draw the weighted directed graph on a matplotlib axis."""
    from matplotlib.patches import FancyArrowPatch, Circle
    size = len(matrix)
    alpha, beta = 0, size - 1
    pos = compute_layout(matrix)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    radius = 0.22

    def colour(v: int) -> str:
        return "#f4a261" if v in (alpha, beta) else "#a8dadc"

    edge_set = {(i, j) for i, j, _ in get_edges(matrix)}
    acyclic = all(pos[i][0] < pos[j][0] for i, j in edge_set if i != j)
    for i, j, w in get_edges(matrix):
        (x1, y1), (x2, y2) = pos[i], pos[j]
        if i == j:                                    # self-loop
            ax.add_patch(Circle((x1, y1 + radius * 1.6), radius * 0.8,
                                fill=False, ec="#c0392b", lw=1.3))
            ax.text(x1, y1 + radius * 2.9, str(w), ha="center",
                    fontsize=8, color="#c0392b")
            continue
        if acyclic:       # long edges bend more (and alternate side)
            span = round((x2 - x1) / 1.6)
            rad = 0.0 if span <= 1 and y1 == y2 else 0.04
            if span > 1:
                rad = 0.12 * (span - 1) + 0.1
                rad *= 1 if (i + j) % 2 else -1
        else:
            rad = 0.2 if (j, i) in edge_set else 0.08
        # shorten the segment by the node radius (so arrowheads are visible)
        d = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        p1 = (x1 + ux * radius, y1 + uy * radius)
        p2 = (x2 - ux * radius, y2 - uy * radius)
        ax.add_patch(FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=14, lw=1.1, color="#555",
            shrinkA=0, shrinkB=0, zorder=1))
        # label on the curve, 35% from the source side
        t = 0.35
        cx = (p1[0] + p2[0]) / 2 + rad * (p2[1] - p1[1])
        cy = (p1[1] + p2[1]) / 2 - rad * (p2[0] - p1[0])
        lx = (1 - t) ** 2 * p1[0] + 2 * t * (1 - t) * cx + t ** 2 * p2[0]
        ly = (1 - t) ** 2 * p1[1] + 2 * t * (1 - t) * cy + t ** 2 * p2[1]
        ax.text(lx, ly, str(w), fontsize=8, ha="center", va="center",
                color="#1d3557", zorder=3,
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec="none", alpha=0.9))

    for v, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), radius, fc=colour(v), ec="#1d3557",
                            lw=1.4, zorder=4))
        label = "α" if v == alpha else "β" if v == beta else str(v)
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                fontweight="bold", zorder=5)

    ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Graph" + ("" if ok else "  (circular layout: cycle present)"),
                 fontsize=11)


def draw_matrix(ax: Axes, matrix: Matrix) -> None:
    """Draw the value matrix (including alpha and beta) as a table."""
    size = len(matrix)
    alpha, beta = 0, size - 1

    def name(v: int) -> str:
        return "0 (α)" if v == alpha else f"{v} (β)" if v == beta else str(v)

    cells = [[NO_EDGE_SYMBOL if w is NO_EDGE else str(w) for w in row]
             for row in matrix]
    ax.axis("off")
    table = ax.table(cellText=cells,
                     rowLabels=[name(v) for v in range(size)],
                     colLabels=[name(v) for v in range(size)],
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9 if size > 12 else 11)
    table.scale(1, 1.9)
    for (r, c), cell in table.get_celld().items():
        if r == 0 or c == -1:                          # headers
            cell.set_facecolor("#1d3557")
            cell.set_text_props(color="white", fontweight="bold")
        elif cells[r - 1][c] != NO_EDGE_SYMBOL:         # existing edge
            cell.set_facecolor("#cfe8ea")
            cell.set_text_props(fontweight="bold")
    ax.set_title(f"Value matrix  ('{NO_EDGE_SYMBOL}' = no edge)", fontsize=11)


def visualize(matrix: Matrix, ok: bool, title: str = "",
              save_path: str | None = None, show: bool = True) -> None:
    """Final figure: value matrix (left) + graph plot (right)."""
    import matplotlib
    if save_path and not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = len(matrix)
    fig, (ax_m, ax_g) = plt.subplots(
        1, 2, figsize=(max(13, size * 0.9 + 8), max(6, size * 0.55 + 2)),
        gridspec_kw={"width_ratios": [1, 1.25]})
    draw_matrix(ax_m, matrix)
    draw_graph(ax_g, matrix, ok)
    verdict = ("scheduling graph ✔" if ok else "NOT a scheduling graph ✘")
    fig.suptitle(f"{title}  —  {verdict}".strip(" —"),
                 fontsize=13, fontweight="bold",
                 color="#2a9d8f" if ok else "#c0392b")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    plt.close(fig)

