"""Evaluate ORIGINAL Project-2 agents on larger layouts with capped game length.

Each (layout, episode seed) is shared by all agents. Ghosts use RandomGhost.
Metrics: outcome (win/lose/timeout), score, food eaten, mean/p95 decision time,
number of evaluationFunction calls (only counted for Minimax/AlphaBeta/
Expectimax). Score is the native Berkeley score, not the custom eval score.

Run from project root:
  python -m extension.benchmark_multiagent --sizes 10 20 30 --seeds 0 --episodes 2 --max-moves 60 --depths 1

The move cap is a benchmark timeout, not an engine win/loss condition.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path
from time import perf_counter_ns

import ghostAgents
import layout
import multiAgents
from pacman import GameState

from .generate_layouts import ROOT, SEEDS, SIZES

AGENTS = {
    'Minimax': multiAgents.MinimaxAgent,
    'AlphaBeta': multiAgents.AlphaBetaAgent,
    'Expectimax': multiAgents.ExpectimaxAgent,
}


def percentile(values, percent):
    if not values:
        return 0.0
    data = sorted(values)
    # Nearest-rank interpolation, without numpy dependency
    idx = (len(data) - 1) * (percent / 100)
    lo = int(idx)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (idx - lo)


def play_one(layout_name, agent_name, depth, episode, max_moves, eval_fn='betterEvaluationFunction'):
    lay = layout.getLayout(layout_name)
    if lay is None:
        raise FileNotFoundError(layout_name)
    if lay.numGhosts < 1:
        raise ValueError('multiagent benchmark must have at least one ghost')
    state = GameState()
    state.initialize(lay, lay.numGhosts)
    eval_lookup = ('extensionAgents.mazeAwareEvaluationFunction'
                   if eval_fn == 'maze' else eval_fn)
    agent = AGENTS[agent_name](evalFn=eval_lookup, depth=str(depth))
    ghost_controllers = [ghostAgents.RandomGhost(i) for i in range(1, state.getNumAgents())]
    initial_food = state.getNumFood()

    # Count terminal evaluations WITHOUT modifying original solution classes.
    evaluations = [0]
    original_eval = agent.evaluationFunction

    def measured_eval(s):
        evaluations[0] += 1
        return original_eval(s)

    agent.evaluationFunction = measured_eval
    move_times = []
    total_moves = 0
    # Common seed: same maze and random stream start for each agent/episode.
    # A different agent path naturally induces different later ghost choices.
    seed = 918273 + episode * 101 + sum(ord(c) for c in layout_name)
    old_rng = random.getstate()
    random.seed(seed)
    try:
        for _ in range(max_moves):
            if state.isWin() or state.isLose():
                break
            before_ns = perf_counter_ns()
            action = agent.getAction(state)
            move_times.append((perf_counter_ns() - before_ns) / 1e6)
            legal = state.getLegalActions(0)
            if action not in legal:
                raise AssertionError(f'{agent_name} returned illegal move: {action}')
            state = state.generateSuccessor(0, action)
            total_moves += 1
            if state.isWin() or state.isLose():
                break
            for ghost in ghost_controllers:
                if state.isWin() or state.isLose():
                    break
                ghost_action = ghost.getAction(state)
                if ghost_action not in state.getLegalActions(ghost.index):
                    raise AssertionError('Ghost returned illegal move')
                state = state.generateSuccessor(ghost.index, ghost_action)
    finally:
        random.setstate(old_rng)

    outcome = 'win' if state.isWin() else ('lose' if state.isLose() else 'timeout')
    return {
        'layout': layout_name, 'size': lay.width, 'algorithm': agent_name, 'evaluation': eval_fn,
        'depth': depth, 'episode': episode, 'max_moves': max_moves,
        'outcome': outcome, 'win': int(outcome == 'win'),
        'lose': int(outcome == 'lose'), 'timeout': int(outcome == 'timeout'),
        'score': round(state.getScore(), 3), 'pacman_moves': total_moves,
        'food_initial': initial_food, 'food_eaten': initial_food - state.getNumFood(),
        'food_remaining': state.getNumFood(),
        'total_decision_ms': round(sum(move_times), 4),
        'mean_decision_ms': round(statistics.mean(move_times), 4) if move_times else 0,
        'p95_decision_ms': round(percentile(move_times, 95), 4),
        'leaf_evaluations': evaluations[0],
        'evaluations_per_decision': round(evaluations[0] / len(move_times), 2) if move_times else 0,
    }


def run(sizes=(10, 20, 30), seeds=(0,), episodes=2, max_moves=60, depths=(1,),
        agents=tuple(AGENTS), output=ROOT / 'results' / 'multiagent_runs.csv',
        eval_fn='betterEvaluationFunction'):
    if episodes < 1 or max_moves < 1 or any(depth < 1 for depth in depths):
        raise ValueError('episodes, max_moves and depths must be >= 1')
    rows = []
    for size in sizes:
        for seed in seeds:
            lay = f'ext_multi_{size}_s{seed}'
            for depth in depths:
                for agent in agents:
                    for episode in range(episodes):
                        row = play_one(lay, agent, depth, episode, max_moves, eval_fn)
                        rows.append(row)
                        print(f'{lay}: {agent:10s} depth={depth} ep={episode} '
                              f'{row["outcome"]:7s} score={row["score"]:6.1f} '
                              f'food={row["food_eaten"]}/{row["food_initial"]} '
                              f'decision={row["mean_decision_ms"]:.2f}ms')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'Saved {len(rows)} episodes to {output}')
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sizes', nargs='+', type=int, default=(10, 20, 30))
    ap.add_argument('--seeds', nargs='+', type=int, default=(0,))
    ap.add_argument('--episodes', type=int, default=2)
    ap.add_argument('--max-moves', type=int, default=60)
    ap.add_argument('--depths', nargs='+', type=int, default=(1,))
    ap.add_argument('--agents', nargs='+', choices=tuple(AGENTS), default=tuple(AGENTS))
    ap.add_argument('--eval-fn', choices=['scoreEvaluationFunction', 'betterEvaluationFunction', 'maze'],
                    default='betterEvaluationFunction')
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'multiagent_runs.csv')
    args = ap.parse_args()
    run(args.sizes, args.seeds, args.episodes, args.max_moves, args.depths,
        args.agents, args.output, args.eval_fn)
