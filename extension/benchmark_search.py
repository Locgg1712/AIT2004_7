"""Reproducible benchmarking of the ORIGINAL Project-1 search algorithms.

Run at the project root:
    python -m extension.benchmark_search
    python -m extension.benchmark_search --sizes 10 20 30 --seeds 0 1 2 --repeats 5

All mazes have a single food at (1,1), unit step costs, and no ghosts.
A* uses the admissible Manhattan-distance heuristic.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from time import perf_counter_ns

import layout
import pacman
import search
from searchAgents import PositionSearchProblem, manhattanHeuristic

from .generate_layouts import LAYOUT_DIR, ROOT, SEEDS, SIZES

ALGORITHMS = {
    'DFS': (search.depthFirstSearch, None),
    'BFS': (search.breadthFirstSearch, None),
    'UCS': (search.uniformCostSearch, None),
    'A*': (search.aStarSearch, manhattanHeuristic),
}


def benchmark_one(layout_name: str, algorithm: str, repeat: int = 0):
    """Measure planning time ONLY (no GUI, animation, or game movement)."""
    lay = layout.getLayout(layout_name)
    if lay is None:
        raise FileNotFoundError(f'Layout {layout_name} does not exist; generate layouts first')
    if lay.getNumGhosts() or lay.totalFood != 1:
        raise ValueError('Search benchmark requires exactly 1 food and no ghost')
    game_state = pacman.GameState()
    game_state.initialize(lay, 0)
    food = game_state.getFood().asList()
    goal = food[0]
    problem = PositionSearchProblem(game_state, goal=goal, warn=False, visualize=False)
    fn, heuristic = ALGORITHMS[algorithm]
    start_ns = perf_counter_ns()
    actions = fn(problem, heuristic=heuristic) if heuristic else fn(problem)
    elapsed_ns = perf_counter_ns() - start_ns
    if actions is None:
        actions = []

    # Validate the *actual* actions, not just the algorithm's printed result.
    end_x, end_y = problem.getStartState()
    from game import Actions
    for a in actions:
        dx, dy = Actions.directionToVector(a)
        end_x, end_y = int(end_x + dx), int(end_y + dy)
        if game_state.hasWall(end_x, end_y):
            raise AssertionError(f'{algorithm} produced illegal action on {layout_name}')
    success = (end_x, end_y) == goal
    if not success:
        raise AssertionError(f'{algorithm} failed to reach the goal on {layout_name}')
    return {
        'layout': layout_name, 'size': lay.width, 'algorithm': algorithm,
        'repeat': repeat, 'success': int(success), 'steps': len(actions),
        'path_cost': problem.getCostOfActions(actions),
        'expanded_nodes': problem._expanded, 'runtime_ms': round(elapsed_ns / 1e6, 6),
    }


def run(sizes=SIZES, seeds=SEEDS, repeats=5, output=ROOT / 'results' / 'search_runs.csv'):
    if repeats < 1:
        raise ValueError('repeats must be >= 1')
    rows = []
    for size in sizes:
        for seed in seeds:
            lay = f'ext_search_{size}_s{seed}'
            costs = {}
            for algorithm in ALGORITHMS:
                for rep in range(repeats):
                    row = benchmark_one(lay, algorithm, rep)
                    rows.append(row)
                    costs[algorithm] = row['path_cost']
            if costs['BFS'] != costs['UCS'] or costs['BFS'] != costs['A*']:
                raise AssertionError(f'BFS/UCS/A* costs disagree on {lay}: {costs}')
            print(f'{lay}: BFS={costs["BFS"]} steps; optimality check passed')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'Saved {len(rows)} runs to {output}')
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'search_runs.csv')
    args = ap.parse_args()
    run(args.sizes, args.seeds, args.repeats, args.output)
