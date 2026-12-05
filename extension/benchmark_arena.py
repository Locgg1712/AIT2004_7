"""Unified 4-Project Scalability, Generalization & Distillation Benchmark (v3).

Evaluates 4 independent paradigms on Controlled Scaling (`scale`) & Stress (`stress`):
- P1_AStarReplan   (Project 1: online A* replanning)
- P2_AlphaBeta_d1  (Project 2: shallow adversarial search, depth=1)
- P2_Expectimax_d1 (Project 2: shallow probabilistic search, depth=1)
- P3_ApproxQ       (Project 3: model-free linear Approximate Q-Learning from reward r)
- P5_MLPPolicy     (Project 5: pure-NumPy MLP distilled from PlanningTeacher depth=2)

Also evaluates the Teacher (`P2_Teacher_d2`):
- Full episodes on 15x15 to measure Teacher vs. Student Fidelity.
- Controlled Latency Probe (with 1500 ms/move wall-clock guard) on 30x30 and 45x45
  to measure Speedup Factor (t_teacher / t_MLP) without freezing on 6-ghost boards.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import ghostAgents
import layout
from pacman import GameState

from extensionAgents import (
    AStarReplanningAgent,
    ArenaAlphaBetaAgent,
    ArenaExpectimaxAgent,
    PlanningTeacherAgent,
)
from rlAgents import ApproximateQAgent, DEFAULT_TRAIN_LAYOUTS, DEFAULT_WEIGHTS_PATH, train_approximate_q
from mlAgents import DEFAULT_MODEL_PATH, MLPPolicyAgent, train_mlp_policy

from .generate_layouts import ARENA_SIZES, ROOT, SEEDS, compute_layout_greedy_tour, compute_layout_move_cap

TRAIN_LAYOUT_SET = set(DEFAULT_TRAIN_LAYOUTS)

ARENA_AGENTS = (
    ('P1_AStarReplan', 'P1 (Search)'),
    ('P2_AlphaBeta_d1', 'P2 (Multi-Agent)'),
    ('P2_Expectimax_d1', 'P2 (Multi-Agent)'),
    ('P3_ApproxQ', 'P3 (RL)'),
    ('P5_MLPPolicy', 'P5 (ML / Distilled MLP)'),
)

SCENARIO_PREFIX = {
    'scale': 'ext_scale',
    'stress': 'ext_arena',
}

_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    24: 2.064, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def ci95_half_width(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    sd = statistics.stdev(values)
    df = n - 1
    if df in _T_CRIT_95:
        t_crit = _T_CRIT_95[df]
    elif df < 120:
        keys = sorted(_T_CRIT_95)
        lo = max(k for k in keys if k < df)
        hi = min(k for k in keys if k > df)
        t_crit = _T_CRIT_95[lo] + (_T_CRIT_95[hi] - _T_CRIT_95[lo]) * ((df - lo) / (hi - lo))
    else:
        t_crit = 1.96
    return t_crit * sd / math.sqrt(n)


def percentile(values, percent):
    if not values:
        return 0.0
    data = sorted(values)
    idx = (len(data) - 1) * (percent / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (idx - lo)


def build_agent(
    agent_key: str,
    ghost_type: str = 'RandomGhost',
    q_weights_path: Path = DEFAULT_WEIGHTS_PATH,
    mlp_model_path: Path = DEFAULT_MODEL_PATH,
    teacher_time_budget_ms: float = 0.0,
):
    if agent_key == 'P1_AStarReplan':
        return AStarReplanningAgent()
    if agent_key == 'P2_AlphaBeta_d1':
        return ArenaAlphaBetaAgent(depth='1')
    if agent_key == 'P2_Expectimax_d1':
        return ArenaExpectimaxAgent(depth='1')
    if agent_key == 'P2_Teacher_d2':
        return PlanningTeacherAgent(depth='2', ghostType=ghost_type, timeBudgetMs=str(teacher_time_budget_ms))
    if agent_key == 'P3_ApproxQ':
        return ApproximateQAgent(epsilon=0.0, weightsPath=str(q_weights_path))
    if agent_key == 'P5_MLPPolicy':
        return MLPPolicyAgent(modelPath=str(mlp_model_path))
    raise ValueError(f'Unknown arena agent: {agent_key}')


def play_arena_episode(
    layout_name: str,
    scenario: str,
    ghost_type: str,
    agent_key: str,
    project_tag: str,
    episode: int,
    move_cap_multiplier: float = 3.0,
    max_moves_override: int | None = None,
    teacher_time_budget_ms: float = 0.0,
    q_weights_path: Path = DEFAULT_WEIGHTS_PATH,
    mlp_model_path: Path = DEFAULT_MODEL_PATH,
    cached_layout_info: dict | None = None,
):
    if cached_layout_info and layout_name in cached_layout_info:
        lay, greedy_tour, dyn_cap = cached_layout_info[layout_name]
    else:
        lay = layout.getLayout(layout_name)
        if lay is None:
            raise FileNotFoundError(f'Layout not found: {layout_name}. Run generate_layouts first.')
        greedy_tour = compute_layout_greedy_tour(lay)
        dyn_cap = compute_layout_move_cap(lay, multiplier=move_cap_multiplier, min_moves=120)
        if cached_layout_info is not None:
            cached_layout_info[layout_name] = (lay, greedy_tour, dyn_cap)

    max_moves = int(max_moves_override) if max_moves_override is not None else dyn_cap

    state = GameState()
    state.initialize(lay, lay.numGhosts)
    agent = build_agent(
        agent_key,
        ghost_type=ghost_type,
        q_weights_path=q_weights_path,
        mlp_model_path=mlp_model_path,
        teacher_time_budget_ms=teacher_time_budget_ms,
    )
    g_cls = ghostAgents.DirectionalGhost if ghost_type == 'DirectionalGhost' else ghostAgents.RandomGhost
    ghosts = [g_cls(i) for i in range(1, state.getNumAgents())]
    initial_food = state.getNumFood()

    move_times = []
    total_moves = 0
    seed = 777123 + episode * 131 + sum(ord(c) for c in (layout_name + ghost_type))
    old_rng = random.getstate()
    random.seed(seed)
    try:
        for _ in range(max_moves):
            if state.isWin() or state.isLose():
                break
            t0 = perf_counter_ns()
            action = agent.getAction(state)
            move_times.append((perf_counter_ns() - t0) / 1e6)
            if action not in state.getLegalActions(0):
                raise AssertionError(f'{agent_key} returned illegal move {action} on {layout_name}')
            state = state.generateSuccessor(0, action)
            total_moves += 1
            if state.isWin() or state.isLose():
                break
            for g in ghosts:
                if state.isWin() or state.isLose():
                    break
                state = state.generateSuccessor(g.index, g.getAction(state))
    finally:
        random.setstate(old_rng)

    outcome = 'win' if state.isWin() else ('lose' if state.isLose() else 'timeout')
    food_eaten = initial_food - state.getNumFood()
    split = 'train_map' if layout_name in TRAIN_LAYOUT_SET else 'unseen_map'

    return {
        'scenario': scenario,
        'ghost_type': ghost_type,
        'layout': layout_name,
        'size': lay.width,
        'ghosts': lay.numGhosts,
        'split': split,
        'project': project_tag,
        'algorithm': agent_key,
        'episode': episode,
        'greedy_tour_steps': greedy_tour,
        'max_moves': max_moves,
        'outcome': outcome,
        'win': int(outcome == 'win'),
        'lose': int(outcome == 'lose'),
        'timeout': int(outcome == 'timeout'),
        'score': round(state.getScore(), 2),
        'pacman_moves': total_moves,
        'food_initial': initial_food,
        'food_eaten': food_eaten,
        'food_completion': round(food_eaten / max(1, initial_food), 4),
        'mean_decision_ms': round(statistics.mean(move_times), 4) if move_times else 0.0,
        'p95_decision_ms': round(percentile(move_times, 95), 4),
    }


def summarize_arena(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r['scenario'], r['ghost_type'], int(r['size']), r['project'], r['algorithm'])].append(r)

    summary = []
    for (scenario, ghost_type, size, project, algorithm), data in sorted(groups.items()):
        wins = [float(r['win']) for r in data]
        scores = [float(r['score']) for r in data]
        foods = [float(r['food_completion']) for r in data]
        times = [float(r['mean_decision_ms']) for r in data]
        summary.append({
            'scenario': scenario,
            'ghost_type': ghost_type,
            'size': size,
            'ghosts': int(data[0]['ghosts']),
            'food_initial': int(data[0]['food_initial']),
            'mean_max_moves': round(statistics.mean(float(r['max_moves']) for r in data), 1),
            'project': project,
            'algorithm': algorithm,
            'episodes': len(data),
            'win_rate': round(statistics.mean(wins), 4),
            'ci95_win_rate': round(ci95_half_width(wins), 4),
            'loss_rate': round(statistics.mean(float(r['lose']) for r in data), 4),
            'timeout_rate': round(statistics.mean(float(r['timeout']) for r in data), 4),
            'mean_score': round(statistics.mean(scores), 2),
            'std_score': round(statistics.stdev(scores), 2) if len(scores) >= 2 else 0.0,
            'ci95_score': round(ci95_half_width(scores), 2),
            'mean_food_completion': round(statistics.mean(foods), 4),
            'ci95_food_completion': round(ci95_half_width(foods), 4),
            'mean_decision_ms': round(statistics.mean(times), 4),
            'ci95_decision_ms': round(ci95_half_width(times), 4),
            'p95_decision_ms': round(statistics.mean(float(r['p95_decision_ms']) for r in data), 4),
        })
    return summary


def summarize_generalization(rows: list[dict]) -> list[dict]:
    learning_algos = ('P3_ApproxQ', 'P5_MLPPolicy')
    combos = sorted({(r['scenario'], r['ghost_type']) for r in rows})
    out = []
    for scenario, ghost_type in combos:
        for algo in learning_algos:
            sub = [
                r for r in rows
                if r['scenario'] == scenario and r['ghost_type'] == ghost_type and r['algorithm'] == algo
            ]
            if not sub:
                continue
            train_15 = [r for r in sub if int(r['size']) == 15 and r['split'] == 'train_map']
            unseen_15 = [r for r in sub if int(r['size']) == 15 and r['split'] == 'unseen_map']
            unseen_30 = [r for r in sub if int(r['size']) == 30 and r['split'] == 'unseen_map']
            unseen_45 = [r for r in sub if int(r['size']) == 45 and r['split'] == 'unseen_map']

            ref_bucket = unseen_15 if unseen_15 else train_15
            ref_win = statistics.mean(float(r['win']) for r in ref_bucket) if ref_bucket else 0.0
            ref_food = statistics.mean(float(r['food_completion']) for r in ref_bucket) if ref_bucket else 0.0
            ref_score = statistics.mean(float(r['score']) for r in ref_bucket) if ref_bucket else 0.0

            buckets = [
                ('15x15_train (s0,s1)', train_15),
                ('15x15_unseen (s2)', unseen_15),
                ('30x30_unseen (s0-s2)', unseen_30),
                ('45x45_unseen (s0-s2)', unseen_45),
            ]
            for label, data in buckets:
                if not data:
                    continue
                wins = [float(r['win']) for r in data]
                foods = [float(r['food_completion']) for r in data]
                scores = [float(r['score']) for r in data]
                wr = statistics.mean(wins)
                fc = statistics.mean(foods)
                sc = statistics.mean(scores)
                out.append({
                    'scenario': scenario,
                    'ghost_type': ghost_type,
                    'algorithm': algo,
                    'project': data[0]['project'],
                    'regime': label,
                    'is_unseen': int('unseen' in label),
                    'episodes': len(data),
                    'win_rate': round(wr, 4),
                    'ci95_win_rate': round(ci95_half_width(wins), 4),
                    'mean_food_completion': round(fc, 4),
                    'ci95_food_completion': round(ci95_half_width(foods), 4),
                    'mean_score': round(sc, 2),
                    'ci95_score': round(ci95_half_width(scores), 2),
                    'food_gap_vs_15_ref': round(fc - ref_food, 4),
                    'win_gap_vs_15_ref': round(wr - ref_win, 4),
                    'score_gap_vs_15_ref': round(sc - ref_score, 2),
                })
    return out


def summarize_distillation(arena_summary: list[dict], teacher_probes: list[dict]) -> list[dict]:
    """Build Teacher (depth=2) vs. Student (MLP) Speedup & Fidelity comparison table."""
    mlp_map = {
        (r['scenario'], r['ghost_type'], int(r['size'])): r
        for r in arena_summary if r['algorithm'] == 'P5_MLPPolicy'
    }
    groups = defaultdict(list)
    for r in teacher_probes:
        groups[(r['scenario'], r['ghost_type'], int(r['size']))].append(r)

    out = []
    for (scenario, ghost_type, size), data in sorted(groups.items()):
        mlp = mlp_map.get((scenario, ghost_type, size))
        if not mlp:
            continue
        t_ms = statistics.mean(float(r['mean_decision_ms']) for r in data)
        s_ms = float(mlp['mean_decision_ms'])
        speedup = t_ms / max(1e-6, s_ms)
        mode = data[0]['eval_mode']
        t_food = statistics.mean(float(r['food_completion']) for r in data) if mode == 'full_episode' else ''
        fidelity = round(float(mlp['mean_food_completion']) / max(1e-6, t_food), 4) if mode == 'full_episode' else ''
        out.append({
            'scenario': scenario,
            'ghost_type': ghost_type,
            'size': size,
            'ghosts': int(data[0]['ghosts']),
            'teacher_eval_mode': mode,
            'teacher_decision_ms': round(t_ms, 3),
            'student_mlp_decision_ms': round(s_ms, 3),
            'speedup_factor_x': round(speedup, 1),
            'teacher_food_completion': round(t_food, 4) if t_food != '' else '',
            'student_mlp_food_completion': mlp['mean_food_completion'],
            'food_fidelity_ratio': fidelity,
        })
    return out


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(
    profile: str = 'quick',
    scenarios: tuple[str, ...] = ('scale', 'stress'),
    ghost_types: tuple[str, ...] = ('RandomGhost', 'DirectionalGhost'),
    sizes=ARENA_SIZES,
    seeds=SEEDS,
    episodes: int | None = None,
    move_cap_multiplier: float = 3.0,
    teacher_probe_moves: int = 12,
    retrain: bool = True,
    results_dir: Path = ROOT / 'results',
):
    results_dir = Path(results_dir)
    models_dir = results_dir / 'models'
    q_weights_path = models_dir / 'approx_q_weights.json'
    mlp_model_path = models_dir / 'mlp_policy_weights.npz'

    if profile == 'quick':
        q_eps = 80
        mlp_demo_eps = 3
        mlp_epochs = 30
        eval_episodes = episodes if episodes is not None else 3
    else:
        q_eps = 160
        mlp_demo_eps = 5
        mlp_epochs = 45
        eval_episodes = episodes if episodes is not None else 5

    if retrain or not q_weights_path.exists():
        print(f'[P3] Training independent ApproximateQAgent on 15x15 (s0,s1) ({q_eps} episodes)...')
        _, q_hist = train_approximate_q(
            train_layouts=DEFAULT_TRAIN_LAYOUTS,
            ghost_mix=('RandomGhost', 'DirectionalGhost'),
            episodes=q_eps,
            move_cap_multiplier=move_cap_multiplier,
            weights_out=q_weights_path,
            history_out=results_dir / 'p3_training_history.csv',
        )
        last_wr = statistics.mean(h['win'] for h in q_hist[-10:])
        print(f'     P3 done: last-10 win_rate={last_wr*100:.1f}% -> {q_weights_path}')

    if retrain or not mlp_model_path.exists():
        print(f'[P5] Distilling PlanningTeacher(depth=2) into pure-NumPy MLP ({mlp_epochs} epochs)...')
        _, mlp_hist = train_mlp_policy(
            train_layouts=DEFAULT_TRAIN_LAYOUTS,
            ghost_mix=('RandomGhost', 'DirectionalGhost'),
            episodes_per_layout=mlp_demo_eps,
            teacher_depth=2,
            epochs=mlp_epochs,
            model_out=mlp_model_path,
            history_out=results_dir / 'p5_training_history.csv',
        )
        print(f'     P5 done: ep-split val_acc={mlp_hist[-1]["val_acc"]*100:.1f}%, '
              f'val_loss={mlp_hist[-1]["val_loss"]:.4f} -> {mlp_model_path}')

    rows = []
    teacher_probes = []
    layout_cache = {}
    for scenario in scenarios:
        prefix = SCENARIO_PREFIX[scenario]
        for ghost_type in ghost_types:
            print(f'\n--- Scenario={scenario} | Ghost={ghost_type} ---')
            for size in sizes:
                for seed in seeds:
                    lay_name = f'{prefix}_{size}_s{seed}'
                    for agent_key, project_tag in ARENA_AGENTS:
                        for ep in range(eval_episodes):
                            row = play_arena_episode(
                                lay_name, scenario, ghost_type, agent_key, project_tag, ep,
                                move_cap_multiplier=move_cap_multiplier,
                                q_weights_path=q_weights_path,
                                mlp_model_path=mlp_model_path,
                                cached_layout_info=layout_cache,
                            )
                            rows.append(row)

                    if size == 15:
                        t_row = play_arena_episode(
                            lay_name, scenario, ghost_type, 'P2_Teacher_d2', 'P2 (Teacher d2)', 0,
                            move_cap_multiplier=move_cap_multiplier,
                            cached_layout_info=layout_cache,
                        )
                        t_row['eval_mode'] = 'full_episode'
                        teacher_probes.append(t_row)
                    elif seed == 0:
                        # Probe first N moves with a 1500 ms/move wall-clock guard to prevent freezes on 6-ghost boards
                        probe_moves = teacher_probe_moves if size == 30 else max(4, teacher_probe_moves // 3)
                        t_row = play_arena_episode(
                            lay_name, scenario, ghost_type, 'P2_Teacher_d2', 'P2 (Teacher d2)', 0,
                            max_moves_override=probe_moves,
                            teacher_time_budget_ms=1500.0,
                            cached_layout_info=layout_cache,
                        )
                        capped_tag = '_capped1500ms' if t_row['mean_decision_ms'] >= 1450.0 else ''
                        t_row['eval_mode'] = f'latency_probe_{probe_moves}steps{capped_tag}'
                        teacher_probes.append(t_row)

                size_rows = [r for r in rows if r['scenario'] == scenario and r['ghost_type'] == ghost_type and r['size'] == size]
                for agent_key, _ in ARENA_AGENTS:
                    sub = [r for r in size_rows if r['algorithm'] == agent_key]
                    wr = statistics.mean(r['win'] for r in sub) * 100
                    fc = statistics.mean(r['food_completion'] for r in sub) * 100
                    ms = statistics.mean(r['mean_decision_ms'] for r in sub)
                    print(f'  {size:2d}x{size:<2d} | {agent_key:16s} | win={wr:5.1f}% | food={fc:5.1f}% | {ms:6.2f} ms/step')

    summary = summarize_arena(rows)
    gen_summary = summarize_generalization(rows)
    distill_summary = summarize_distillation(summary, teacher_probes)
    save_csv(results_dir / 'arena_runs.csv', rows)
    save_csv(results_dir / 'arena_summary.csv', summary)
    save_csv(results_dir / 'generalization_summary.csv', gen_summary)
    save_csv(results_dir / 'distillation_summary.csv', distill_summary)
    print(f'\nSaved {len(rows)} episodes + {len(distill_summary)} distillation summary rows.')
    return rows, summary, gen_summary, distill_summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', choices=('quick', 'full'), default='quick')
    ap.add_argument('--scenarios', nargs='+', choices=('scale', 'stress'), default=('scale', 'stress'))
    ap.add_argument('--ghosts', nargs='+', choices=('RandomGhost', 'DirectionalGhost'),
                    default=('RandomGhost', 'DirectionalGhost'))
    ap.add_argument('--sizes', nargs='+', type=int, default=ARENA_SIZES)
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--episodes', type=int, default=None)
    ap.add_argument('--cap-multiplier', type=float, default=3.0)
    ap.add_argument('--no-retrain', action='store_true')
    args = ap.parse_args()
    run(
        profile=args.profile,
        scenarios=tuple(args.scenarios),
        ghost_types=tuple(args.ghosts),
        sizes=tuple(args.sizes),
        seeds=tuple(args.seeds),
        episodes=args.episodes,
        move_cap_multiplier=args.cap_multiplier,
        retrain=not args.no_retrain,
    )