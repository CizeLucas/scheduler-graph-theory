"""
Scheduling project - core algorithms (no display, no plotting)
==============================================================
- types and constants shared by the whole project
- reading the constraint table (.txt) into memory
- building the value matrix (with the fictitious tasks alpha=0 and beta=N+1)
- the scheduling-graph checks
"""

from __future__ import annotations

from typing import Final, Optional, TypedDict

# ----------------------------------------------------------------------
# Types
# ----------------------------------------------------------------------
Weight = int                          # an edge weight (a task duration)
Cell = Optional[Weight]               # a matrix cell: a weight, or NO_EDGE (None)
Matrix = list[list[Cell]]             # matrix[i][j] = weight of edge i -> j
Edge = tuple[int, int, Weight]        # (source, target, weight)
Position = tuple[float, float]        # (x, y) of a vertex in the plot


class Task(TypedDict):
    duration: int
    predecessors: list[int]


ConstraintTable = dict[int, Task]     # {task number: Task}

NO_EDGE: Final = None   # internal marker for "no edge" (displayed as '*')
NO_EDGE_SYMBOL: Final = "*"

Ranks = dict[int, list[int]]          # {rank: vertices having that rank}


# ======================================================================
# 1. READING THE FILE  ->  in-memory constraint table
# ======================================================================
class ConstraintTableError(Exception):
    """Raised when the .txt file does not follow the expected format."""


def read_constraint_table(path: str) -> ConstraintTable:
    """
    Read the .txt file and return the constraint table stored in memory:
        {task_number: {"duration": int, "predecessors": [int, ...]}}
    Raises ConstraintTableError (with a precise message) on a malformed file.
    """
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()
    except OSError as e:
        raise ConstraintTableError(f"Cannot open '{path}': {e.strerror}.")

    table: ConstraintTable = {}
    for line_no, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue # ignores blank lines
        try:
            numbers = [int(tok) for tok in line.split()]
        except ValueError:
            raise ConstraintTableError(
                f"Line {line_no} ('{line}'): all values must be integers.")
        if len(numbers) < 2:
            raise ConstraintTableError(
                f"Line {line_no} ('{line}'): expected at least a task number and a duration.")
        task = numbers[0]
        duration = numbers[1]
        preds = numbers[2:]
        if task in table:
            raise ConstraintTableError(
                f"Line {line_no}: task {task} is defined more than once.")
        table[task] = {"duration": duration, "predecessors": preds}

    validate_constraint_table(table)
    return table


def validate_constraint_table(table: ConstraintTable) -> None:
    """Structural checks on the table (numbering 1..N, valid predecessors)."""
    if not table:
        raise ConstraintTableError("The file contains no task.")
    n = len(table)
    expected = set(range(1, n + 1))
    if set(table) != expected:
        raise ConstraintTableError(
            f"Tasks must be numbered 1..{n} without gaps; found {sorted(table)}.")
    for task, data in table.items():
        for p in data["predecessors"]:
            if p not in expected:
                raise ConstraintTableError(
                    f"Task {task} has predecessor {p}, which is not a valid task (valid numbers: 1..{n}).")
        if len(set(data["predecessors"])) != len(data["predecessors"]):
            raise ConstraintTableError(
                f"Task {task} lists the same predecessor more than once.")



# ======================================================================
# 2. BUILDING THE VALUE MATRIX (from memory)
# ======================================================================
def build_value_matrix(table: ConstraintTable) -> Matrix:
    """
    Build the (N+2)x(N+2) value matrix from the in-memory table.
      vertex 0      = alpha (fictitious start)
      vertex N+1    = beta  (fictitious end)
      edge p -> t   : weight = duration(p)   (t has p as predecessor)
      edge alpha -> t for tasks with no predecessor : weight 0
      edge t -> beta  for tasks with no successor   : weight duration(t)
    NO_EDGE (None) means "no edge".
    """
    n = len(table)
    size = n + 2
    alpha, beta = 0, n + 1
    matrix: Matrix = [[NO_EDGE] * size for _ in range(size)]

    has_successor: set[int] = set()
    for task, data in table.items():
        if not data["predecessors"]:
            matrix[alpha][task] = 0
        for p in data["predecessors"]:
            matrix[p][task] = table[p]["duration"]
            has_successor.add(p)

    for task, data in table.items():
        if task not in has_successor:
            matrix[task][beta] = data["duration"]
    return matrix


def get_edges(matrix: Matrix) -> list[Edge]:
    """List of (source, target, weight) triplets, read from the matrix."""
    # `is not None` (== NO_EDGE) so the type checker narrows Cell to int
    return [(i, j, w)
            for i, row in enumerate(matrix)
            for j, w in enumerate(row) if w is not None]


# ======================================================================
# 3. SCHEDULING-GRAPH CHECKS
#    Each check returns a list of human-readable problems ([] = OK).
# ======================================================================
def in_degrees(matrix: Matrix) -> list[int]:
    return [sum(1 for i in range(len(matrix)) if matrix[i][j] is not NO_EDGE)
            for j in range(len(matrix))]


def out_degrees(matrix: Matrix) -> list[int]:
    return [sum(1 for w in row if w is not NO_EDGE) for row in matrix]


def check_single_entry_exit(matrix: Matrix) -> list[str]:
    """Exactly one entry point (alpha=0) and one exit point (beta=N+1)."""
    problems: list[str] = []
    n_vertices = len(matrix)
    alpha = 0
    beta = n_vertices - 1
    entries = [v for v, d in enumerate(in_degrees(matrix)) if d == 0]
    exits = [v for v, d in enumerate(out_degrees(matrix)) if d == 0]

    if entries == [alpha]:
        print(f"There is one entry point, {alpha}")
    else:
        extra = [v for v in entries if v != alpha]
        problems.append(
            f"Entry points: found {entries} instead of only [{alpha}]. "
            + (f"Vertices {extra} have no predecessor in the graph. " if extra else "")
            + (f"Vertex {alpha} (alpha) has predecessors. " if alpha not in entries else "")
            + "Likely cause: a cycle makes every task depend on another task, so alpha is not connected to the graph.")
    if exits == [beta]:
        print(f"There is one exit point, {beta}")
    else:
        extra = [v for v in exits if v != beta]
        problems.append(
            f"Exit points: found {exits} instead of only [{beta}]. "
            + (f"Vertices {extra} have no successor in the graph. " if extra else "")
            + (f"Vertex {beta} (beta) has successors. " if beta not in exits else "")
            + "Likely cause: a cycle makes every task a predecessor of another task, so beta is not connected to the graph.")
    return problems


def eliminate_entry_points(matrix: Matrix, verbose: bool = True
                           ) -> tuple[Ranks, list[int]]:
    """
    Cycle detection by successive elimination of entry points.
    Returns (ranks, remaining):
      ranks     = {k: vertices eliminated at step k}; k is their rank (length
                  of the longest path reaching them). Complete (every vertex
                  has a rank) only if there is no cycle.
      remaining = vertices that could NOT be eliminated
                  (empty list <=> no cycle).
    """
    remaining = set(range(len(matrix)))
    ranks: Ranks = {}
    k = 0
    if verbose:
        print("* Kahn's algorithm for eliminating entry points")
    while remaining:
        entries = sorted(v for v in remaining
                         if all(matrix[u][v] is NO_EDGE for u in remaining))
        if not entries:
            break
        ranks[k] = entries
        k += 1
        if verbose:
            print("Rank: ", k-1)
            print("Entry points:", *entries)
            print("Eliminating entry points")
        remaining -= set(entries)
        if verbose:
            print("Remaining vertices:",
                  *sorted(remaining) if remaining else ["None"])
    return ranks, sorted(remaining)


def check_no_cycle(matrix: Matrix) -> tuple[Ranks, list[str]]:
    print("Detecting cycles")
    ranks, remaining = eliminate_entry_points(matrix)
    if not remaining:
        print("-> There is no cycle")
        return ranks, []
    cycle = find_one_cycle(matrix, remaining)
    return ranks, [f"Cycle detected: the vertices {remaining} could never be "
                   f"eliminated as entry points (they lie on a cycle or depend on "
                   f"one). Example of cycle: {' -> '.join(map(str, cycle))}."]


def find_one_cycle(matrix: Matrix, candidates: list[int]) -> list[int]:
    """Extract one explicit cycle (list of vertices) among `candidates`."""
    cand = set(candidates)
    # every candidate has a predecessor in cand -> walk backwards until repeat
    pred = {v: next(u for u in cand if matrix[u][v] is not NO_EDGE) for v in cand} 
    # node(key) : predecessor(value)        
    seen: list[int] = []
    v = next(iter(sorted(cand)))
    while v not in seen:
        seen.append(v)
        v = pred[v]
    cycle = seen[seen.index(v):][::-1]        # predecessors walked backwards
    return cycle + [cycle[0]]


def check_same_outgoing_weights(matrix: Matrix) -> list[str]:
    """All outgoing edges of a vertex must carry the same weight."""
    problems: list[str] = []
    for v, row in enumerate(matrix):
        weights_set = {w for w in row if w is not NO_EDGE}
        if len(weights_set) > 1:
            detail = ", ".join(f"{v}->{j} = {w}" for j, w in enumerate(row)
                               if w is not NO_EDGE)
            problems.append(
                f"Vertex {v} has outgoing edges with different weights ({detail}).")
    if not problems:
        print("The values of outgoing edges for each vertex are the same")
    return problems


def check_alpha_edges_zero(matrix: Matrix) -> list[str]:
    """Outgoing edges of alpha (vertex 0) must have weight 0."""
    bad = [(j, w) for j, w in enumerate(matrix[0])
           if w is not NO_EDGE and w != 0]
    if bad:
        return [f"Outgoing edges of the entry vertex 0 must have weight 0, "
                f"but: " + ", ".join(f"0->{j} = {w}" for j, w in bad) + "."]
    targets = [j for j, w in enumerate(matrix[0]) if w is not NO_EDGE]
    if targets:
        print(("The edge " if len(targets) == 1 else "The edges ")
              + " and ".join(f"0->{j}" for j in targets)
              + (" has" if len(targets) == 1 else " have") + " a weight 0")
    return []


def check_no_negative_edges(matrix: Matrix) -> list[str]:
    neg = [(i, j, w) for i, j, w in get_edges(matrix) if w < 0]
    if neg:
        return ["Negative-weight edges found: "
                + ", ".join(f"{i}->{j} = {w}" for i, j, w in neg)
                + ". (A negative weight comes from a negative task "
                "duration in the file.)"]
    print("There are no negative-weight edges")
    return []


def check_scheduling_graph(matrix: Matrix) -> tuple[Ranks, list[str]]:
    """
    Run every check (all of them, so that ALL reasons of failure are
    reported).  Returns (ranks, problems): problems is empty <=> scheduling
    graph; ranks is complete only if there is no cycle.
    """
    problems: list[str] = []
    problems += check_single_entry_exit(matrix)
    ranks, cycle_problems = check_no_cycle(matrix)
    problems += cycle_problems
    problems += check_same_outgoing_weights(matrix)
    problems += check_alpha_edges_zero(matrix)
    problems += check_no_negative_edges(matrix)
    return ranks, problems

def find_earliest_dates(matrix: Matrix, ranks: Ranks) -> list[int]:
    n_vertices = len(matrix)
    earliest = [0] * n_vertices
    earliest[0] = 0

    for r in sorted(ranks):
        for v in ranks[r]:
            for u in range(n_vertices):
                w = matrix[u][v] # predecessors
                if w is not None: # same as NO_EDGE
                    earliest[v] = max(earliest[v], earliest[u] + w)
    return earliest


def find_latest_dates( matrix: Matrix, ranks: Ranks, earliest: list[int]) -> list[int]:
    n_vertices = len(matrix)
    sink = n_vertices - 1
    latest = [earliest[sink]] * n_vertices

    for r in sorted(ranks, reverse=True):
        for v in ranks[r]:
            if v == sink:
                continue
            for s in range(n_vertices):
                w = matrix[v][s] # successors
                if w is not None: # same as NO_EDGE
                    latest[v] = min(latest[v], latest[s] - w)
    return latest


def compute_total_float(earliest: list[int], latest: list[int], ranks: Ranks) -> list[int]:
    n_vertices = len(earliest)
    t_float = [0] * n_vertices

    for r in sorted(ranks):
        for v in ranks[r]:
            t_float[v] = latest[v] - earliest[v]
    return t_float


class Results(TypedDict):
    rank: list[int]         # rank of each vertex
    earliest: list[int]     # earliest date of each vertex
    latest: list[int]       # latest date of each vertex
    total_float: list[int]  # total float of each vertex


def solve_scheduling_graph(matrix: Matrix, ranks: Ranks) -> Results:
    """Solve earliest dates, latest dates, and total floats for a valid graph."""
    print("\n* Solving the scheduling graph...")
    earliest = find_earliest_dates(matrix, ranks)
    latest = find_latest_dates(matrix, ranks, earliest)
    t_float = compute_total_float(earliest, latest, ranks)

    print("Ranks: ", ranks)
    print("Earliest dates:", earliest)
    print("Latest dates:  ", latest)
    print("Total floats:  ", t_float)

    rank_of = [0] * len(matrix)
    for r, verts in ranks.items():
        for v in verts:
            rank_of[v] = r
    return {"rank": rank_of, "earliest": earliest,
            "latest": latest, "total_float": t_float}


def critical_edges(matrix: Matrix, results: Results) -> set[tuple[int, int]]:
    """Edges u->v on a critical path: both ends have float 0 and the edge is tight."""
    e, f = results["earliest"], results["total_float"]
    return {(u, v) for u, v, w in get_edges(matrix)
            if f[u] == 0 and f[v] == 0 and e[u] + w == e[v]}


def all_critical_paths(results: Results, matrix: Matrix) -> list[list[int]]:
    source, sink = 0, len(matrix) - 1

    succ: dict[int, list[int]] = {} # Dictionary of all the critical passes (node : [its successors])
    for u, v in sorted(critical_edges(matrix, results)):
        succ.setdefault(u, []).append(v)

    paths: list[list[int]] = []

    def dfs(v: int, path: list[int]) -> None:
        if v == sink:
            paths.append(path[:]) # fully copies the path found
            return
        for w in succ.get(v, []):
            path.append(w)
            dfs(w, path) # explores and
            path.pop() # only after it backtracks

    dfs(source, [source])
    return paths