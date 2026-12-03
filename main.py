"""
Scheduling project - Part 1
===========================
1. Read a constraint table (.txt) into memory.
2. Build the value matrix (with the fictitious tasks alpha=0 and beta=N+1)
   and display it FROM MEMORY, using '*' for "no edge".
3. Check the scheduling-graph properties:
     - a single entry point / a single exit point
     - no cycle
     - all outgoing edges of a vertex carry the same weight
     - outgoing edges of alpha have weight 0
     - no negative edges
4. If valid: compute ranks, earliest dates, latest dates and total floats.
5. Visualise the value matrix + the graph (critical path highlighted)
   + a results table (rank, earliest/latest dates, total float).

Constraint table format (one task per line):
    <task number> <duration> [<predecessor> <predecessor> ...]
e.g.   "11 2 1 5 6 7 8"  -> task 11, duration 2, predecessors 1,5,6,7,8

Usage:
    python main.py                 # interactive loop
    python main.py table.txt       # one file
    python main.py table.txt --save out.png   # no window, save PNG
"""

from __future__ import annotations

import argparse
import sys

from algorithms import (ConstraintTableError, build_value_matrix,
                        check_scheduling_graph, get_edges,
                        read_constraint_table, solve_scheduling_graph,
                        all_critical_paths)
from visualization import display_matrix, report_checks, visualize


def process_file(path: str, save_path: str | None = None,
                 show: bool = True) -> bool:
    """Steps 1-3 + visualisation for one constraint table."""
    # 1. read -> memory
    try:
        table = read_constraint_table(path)
    except ConstraintTableError as e:
        print(f"\n[INPUT ERROR] {e}")
        return False

    # 2. build + display matrix (from memory)
    matrix = build_value_matrix(table)
    edges = get_edges(matrix)
    print(f"\n* Creating the scheduling graph:\n{len(matrix)} vertices\n"
          f"{len(edges)} edges")
    for i, j, w in edges:
        print(f"{i} -> {j} = {w}")
    display_matrix(matrix)

    # 3. checks
    print("\n* Checking the scheduling-graph properties")
    node_ranks, problems = check_scheduling_graph(matrix)
    ok = report_checks(problems)

    # ranks are only complete without a cycle
    results = solve_scheduling_graph(matrix, node_ranks) if ok else None

    if results != None:
        print("\nCritical path(s) present on the graph:")
        for criticalPath in all_critical_paths(results, matrix):
            for node in criticalPath:
                print(f"-> {node} ", end="")
            print()


    # 4. visualization (matrix + graph + results table when solved)
    visualize(matrix, ok, title=f"{path}", save_path=save_path, show=show,
              results=results)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("file", nargs="?", help="constraint table (.txt)")
    parser.add_argument("--save", metavar="PNG",
                        help="save the figure to PNG and do not open a window")
    args = parser.parse_args()

    if args.file:
        process_file(args.file, args.save, show=not args.save)
        return

    while True:                                       # interactive loop
        path = input("\nConstraint table file (empty to quit): ").strip()
        if not path:
            break
        process_file(path)


if __name__ == "__main__":
    sys.exit(main())
