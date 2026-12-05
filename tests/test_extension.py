"""Integration & mathematical verification tests for P1, P2, P3, and P5 (v3).

Run: python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path
import numpy as np

import layout
from game import Directions
from pacman import GameState, loadAgent
from extension.generate_layouts import (
    ARENA_SIZES, LAYOUT_DIR, SEEDS, SIZES,
    compute_layout_greedy_tour, compute_layout_move_cap, validate_grid,
)
from extension.benchmark_search import benchmark_one
from extension.benchmark_multiagent import play_one
from extension.benchmark_arena import ci95_half_width, play_arena_episode
from extension.features import NUM_FEATURES, extract_state_action_features
from extensionAgents import ArenaAlphaBetaAgent, ArenaExpectimaxAgent, PlanningTeacherAgent
from rlAgents import ApproximateQAgent
from mlAgents import ActionScoringMLP, action_values_to_soft_targets, train_mlp_policy


class ExtensionTests(unittest.TestCase):
    def test_all_search_and_multi_layouts_are_square_and_connected(self):
        for size in SIZES:
            for seed in SEEDS:
                for kind in ('search', 'multi'):
                    path = LAYOUT_DIR / f'ext_{kind}_{size}_s{seed}.lay'
                    self.assertTrue(path.is_file(), path)
                    grid = [list(line) for line in path.read_text().splitlines()]
                    with self.subTest(size=size, seed=seed, kind=kind):
                        self.assertEqual(len(grid), size)
                        self.assertEqual(len(validate_grid(grid, kind)),
                                         sum(c != '%' for row in grid for c in row))
                        self.assertEqual(layout.getLayout(path.stem).width, size)

    def test_controlled_scaling_layouts_hold_ghosts_food_and_capsules_constant(self):
        for size in ARENA_SIZES:
            for seed in SEEDS:
                name = f'ext_scale_{size}_s{seed}'
                path = LAYOUT_DIR / f'{name}.lay'
                self.assertTrue(path.is_file(), path)
                grid = [list(line) for line in path.read_text().splitlines()]
                with self.subTest(layout=name):
                    self.assertEqual(len(grid), size)
                    validate_grid(grid, 'scale')
                    lay = layout.getLayout(name)
                    self.assertEqual(lay.numGhosts, 2)
                    self.assertEqual(lay.totalFood, 16)
                    self.assertEqual(len(lay.capsules), 1)

    def test_stress_arena_layouts_are_valid_and_dynamic_move_cap_exceeds_greedy_tour(self):
        for size in ARENA_SIZES:
            for seed in SEEDS:
                name = f'ext_arena_{size}_s{seed}'
                path = LAYOUT_DIR / f'{name}.lay'
                self.assertTrue(path.is_file(), path)
                grid = [list(line) for line in path.read_text().splitlines()]
                with self.subTest(layout=name):
                    validate_grid(grid, 'arena')
                    lay = layout.getLayout(name)
                    tour = compute_layout_greedy_tour(lay)
                    cap = compute_layout_move_cap(lay, multiplier=3.0)
                    self.assertGreater(tour, 0)
                    self.assertGreaterEqual(cap, 3 * tour)

    def test_search_agents_find_goal_and_optimum(self):
        for size in SIZES:
            for seed in SEEDS:
                name = f'ext_search_{size}_s{seed}'
                rows = {a: benchmark_one(name, a) for a in ('DFS', 'BFS', 'UCS', 'A*')}
                with self.subTest(layout=name):
                    self.assertTrue(all(r['success'] for r in rows.values()))
                    self.assertEqual(rows['BFS']['path_cost'], rows['UCS']['path_cost'])
                    self.assertEqual(rows['BFS']['path_cost'], rows['A*']['path_cost'])
                    lay = layout.getLayout(name)
                    state = GameState(); state.initialize(lay, 0)
                    self.assertEqual(state.getFood().asList(), [(1, 1)])

    def test_multiagent_respects_cap_and_random_seed(self):
        a = play_one('ext_multi_10_s0', 'AlphaBeta', 1, 0, 5, eval_fn='maze')
        b = play_one('ext_multi_10_s0', 'AlphaBeta', 1, 0, 5, eval_fn='maze')
        self.assertEqual(a['score'], b['score'])
        self.assertEqual(a['outcome'], b['outcome'])
        self.assertLessEqual(a['pacman_moves'], 5)
        self.assertEqual(a['win'] + a['lose'] + a['timeout'], 1)

    def test_all_project_agents_loadable_and_return_legal_actions(self):
        lay = layout.getLayout('ext_scale_15_s0')
        state = GameState(); state.initialize(lay, lay.numGhosts)
        legal = state.getLegalActions(0)
        for cls_name in ('MazeAlphaBetaAgent', 'AStarReplanningAgent', 'ArenaAlphaBetaAgent',
                         'ArenaExpectimaxAgent', 'PlanningTeacherAgent',
                         'ApproximateQAgent', 'MLPPolicyAgent'):
            cls = loadAgent(cls_name, True)
            self.assertEqual(cls.__name__, cls_name)
            agent = cls()
            act = agent.getAction(state)
            self.assertIn(act, legal)

    def test_p2_teacher_returns_action_values_and_soft_targets_sum_to_one(self):
        lay = layout.getLayout('ext_scale_15_s0')
        state = GameState(); state.initialize(lay, lay.numGhosts)
        legal = state.getLegalActions(0)
        for ghost_type in ('RandomGhost', 'DirectionalGhost'):
            teacher = PlanningTeacherAgent(depth='2', ghostType=ghost_type)
            vals = teacher.getActionValues(state)
            self.assertEqual(set(vals.keys()), set(legal))
            probs = action_values_to_soft_targets([vals[a] for a in legal], temperature=0.5)
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)
            self.assertTrue(np.all(probs >= 0.0))

    def test_p3_16_tactical_features_bounded_and_q_update_works(self):
        lay = layout.getLayout('ext_scale_15_s0')
        state = GameState(); state.initialize(lay, lay.numGhosts)
        legal = state.getLegalActions(0)
        feats = extract_state_action_features(state, legal[0])
        self.assertEqual(len(feats), 16)
        self.assertEqual(len(feats), NUM_FEATURES)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in feats))
        agent = ApproximateQAgent(alpha=0.1, epsilon=0.0, weightsPath='__none__')
        next_state = state.generateSuccessor(0, legal[0])
        agent.update(state, legal[0], next_state, reward=10.0)
        self.assertTrue(any(abs(w) > 1e-6 for w in agent.weights))

    def test_p5_mlp_soft_ce_backprop_matches_numerical_gradient(self):
        """Finite-difference gradient check for Soft Cross-Entropy Backpropagation."""
        rng = np.random.default_rng(123)
        mlp = ActionScoringMLP(input_dim=6, hidden1=5, hidden2=4, seed=123)
        p1 = np.array([0.1, 0.6, 0.2, 0.1], dtype=np.float64)
        p2 = np.array([0.7, 0.2, 0.1], dtype=np.float64)
        batch = [
            (rng.uniform(0.1, 1.0, size=(4, 6)), p1),
            (rng.uniform(0.1, 1.0, size=(3, 6)), p2),
        ]
        _, grads, _ = mlp.loss_and_grads(batch, l2=1e-3)
        eps = 1e-6
        for name in ('W1', 'b1', 'W2', 'b2', 'W3', 'b3'):
            param = getattr(mlp, name)
            num_grad = np.zeros_like(param)
            it = np.nditer(param, flags=['multi_index'], op_flags=['readwrite'])
            while not it.finished:
                idx = it.multi_index
                orig = float(param[idx])
                param[idx] = orig + eps
                loss_p, _, _ = mlp.loss_and_grads(batch, l2=1e-3)
                param[idx] = orig - eps
                loss_m, _, _ = mlp.loss_and_grads(batch, l2=1e-3)
                param[idx] = orig
                num_grad[idx] = (loss_p - loss_m) / (2.0 * eps)
                it.iternext()
            max_diff = float(np.max(np.abs(grads[name] - num_grad)))
            self.assertLess(max_diff, 1e-5, f'Gradient mismatch on {name}: {max_diff}')

    def test_p5_distillation_training_and_directional_ghost_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            m_path = tmp_dir / 'mlp.npz'
            _, hist = train_mlp_policy(
                train_layouts=('ext_scale_15_s0', 'ext_scale_15_s1'),
                episodes_per_layout=1,
                teacher_depth=1,
                epochs=3,
                model_out=m_path,
                history_out=tmp_dir / 'p5.csv',
            )
            self.assertGreaterEqual(hist[-1]['train_episodes'], 1)
            self.assertGreaterEqual(hist[-1]['val_episodes'], 1)
            row = play_arena_episode(
                'ext_scale_15_s2', 'scale', 'DirectionalGhost',
                'P5_MLPPolicy', 'P5 (ML / Distilled MLP)', episode=0,
                mlp_model_path=m_path,
            )
            self.assertEqual(row['split'], 'unseen_map')
            self.assertGreater(ci95_half_width([10.0, 20.0, 30.0]), 0.0)


if __name__ == '__main__':
    unittest.main()