"""Project 3 (Reinforcement Learning): Approximate Q-Learning Agent for Pac-Man.

Implements standard CS188 linear Approximate Q-Learning with size-invariant BFS
maze features:
    Q_w(s, a) = sum_i w_i * f_i(s, a)
    delta     = (r + gamma * max_{a'} Q_w(s', a')) - Q_w(s, a)
    w_i      <- w_i + alpha * delta * f_i(s, a)

Compatible with Berkeley pacman.py:
    python pacman.py -l ext_arena_15 -p ApproximateQAgent -q
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import ghostAgents
import layout
from game import Agent, Directions
from pacman import GameState

from extension.features import FEATURE_NAMES, NUM_FEATURES, extract_state_action_features

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_PATH = ROOT / 'results' / 'models' / 'approx_q_weights.json'
DEFAULT_TRAIN_LAYOUTS = ('ext_arena_15_s0', 'ext_arena_15_s1')


class ApproximateQAgent(Agent):
    """Linear Approximate Q-Learning agent using 12 size-invariant maze features."""

    def __init__(
        self,
        alpha: float = 0.05,
        gamma: float = 0.90,
        epsilon: float = 0.0,
        rewardScale: float = 0.01,
        weightsPath: str | None = None,
        seed: int = 42,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.reward_scale = float(rewardScale)
        self.rng = random.Random(int(seed))
        self.weights = [0.0] * NUM_FEATURES

        path = Path(weightsPath) if weightsPath else DEFAULT_WEIGHTS_PATH
        if weightsPath != '__none__' and path.exists():
            self.load_weights(path)

    def getQValue(self, state, action) -> float:
        feats = extract_state_action_features(state, action)
        return sum(w * f for w, f in zip(self.weights, feats))

    def computeValueFromQValues(self, state) -> float:
        legal = state.getLegalActions(0)
        if not legal:
            return 0.0
        return max(self.getQValue(state, a) for a in legal)

    def computeActionFromQValues(self, state):
        legal = state.getLegalActions(0)
        if not legal:
            return Directions.STOP
        scored = [(self.getQValue(state, a), a) for a in legal]
        best_q = max(q for q, _ in scored)
        best_actions = [a for q, a in scored if abs(q - best_q) < 1e-9]
        if self.epsilon > 0.0:
            return self.rng.choice(best_actions)
        non_stop = [a for a in best_actions if a != Directions.STOP]
        return non_stop[0] if non_stop else best_actions[0]

    def getAction(self, state):
        legal = state.getLegalActions(0)
        if not legal:
            return Directions.STOP
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            non_stop = [a for a in legal if a != Directions.STOP]
            return self.rng.choice(non_stop if non_stop else legal)
        return self.computeActionFromQValues(state)

    def update(self, state, action, nextState, reward: float) -> float:
        """Standard Approximate Q-Learning TD(0) weight update."""
        feats = extract_state_action_features(state, action)
        q_sa = sum(w * f for w, f in zip(self.weights, feats))
        scaled_reward = reward * self.reward_scale

        if nextState.isWin() or nextState.isLose():
            target = scaled_reward
        else:
            target = scaled_reward + self.gamma * self.computeValueFromQValues(nextState)

        td_error = max(-10.0, min(10.0, target - q_sa))
        for i in range(NUM_FEATURES):
            self.weights[i] += self.alpha * td_error * feats[i]
        return td_error

    def weights_dict(self) -> dict[str, float]:
        return {name: round(val, 6) for name, val in zip(FEATURE_NAMES, self.weights)}

    def save_weights(self, path: Path | str = DEFAULT_WEIGHTS_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'algorithm': 'ApproximateQLearning',
            'alpha': self.alpha,
            'gamma': self.gamma,
            'reward_scale': self.reward_scale,
            'features': list(FEATURE_NAMES),
            'weights': self.weights_dict(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding='utf-8')

    def load_weights(self, path: Path | str = DEFAULT_WEIGHTS_PATH):
        path = Path(path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        w_map = payload['weights']
        self.weights = [float(w_map.get(name, 0.0)) for name in FEATURE_NAMES]


def train_approximate_q(
    train_layouts: tuple[str, ...] = DEFAULT_TRAIN_LAYOUTS,
    episodes: int = 80,
    max_moves: int = 180,
    ghost_mix: tuple[str, ...] = ('RandomGhost',),
    move_cap_multiplier: float | None = None,
    alpha: float = 0.05,
    gamma: float = 0.90,
    eps_start: float = 0.35,
    eps_end: float = 0.05,
    seed: int = 20261204,
    weights_out: Path = DEFAULT_WEIGHTS_PATH,
    history_out: Path = ROOT / 'results' / 'p3_training_history.csv',
) -> tuple[ApproximateQAgent, list[dict]]:
    """Train ApproximateQAgent exclusively on 15x15 training layouts."""
    agent = ApproximateQAgent(alpha=alpha, gamma=gamma, epsilon=eps_start, weightsPath='__none__', seed=seed)
    agent.weights = [0.0] * NUM_FEATURES
    history = []

    old_rng = random.getstate()
    try:
        for ep in range(episodes):
            lay_name = train_layouts[ep % len(train_layouts)]
            lay = layout.getLayout(lay_name)
            if lay is None:
                raise FileNotFoundError(f'Layout not found: {lay_name}')

            frac = ep / max(1, episodes - 1)
            agent.epsilon = eps_start + frac * (eps_end - eps_start)
            agent.alpha = alpha * (1.0 - 0.5 * frac)

            state = GameState()
            state.initialize(lay, lay.numGhosts)
            ghost_type = ghost_mix[ep % len(ghost_mix)] if ghost_mix else 'RandomGhost'
            ghost_cls = (ghostAgents.DirectionalGhost
                         if ghost_type == 'DirectionalGhost' else ghostAgents.RandomGhost)
            ghosts = [ghost_cls(i) for i in range(1, state.getNumAgents())]
            initial_food = state.getNumFood()
            random.seed(seed + ep * 37)

            td_abs_sum = 0.0
            moves = 0
            episode_cap = max_moves
            if move_cap_multiplier is not None:
                from extension.generate_layouts import compute_layout_move_cap
                episode_cap = min(max_moves, compute_layout_move_cap(lay, move_cap_multiplier))
            for _ in range(episode_cap):
                if state.isWin() or state.isLose():
                    break
                prev_score = state.getScore()
                action = agent.getAction(state)
                next_state = state.generateSuccessor(0, action)
                moves += 1
                if not (next_state.isWin() or next_state.isLose()):
                    for g in ghosts:
                        if next_state.isWin() or next_state.isLose():
                            break
                        next_state = next_state.generateSuccessor(g.index, g.getAction(next_state))
                reward = next_state.getScore() - prev_score
                td_err = agent.update(state, action, next_state, reward)
                td_abs_sum += abs(td_err)
                state = next_state

            food_eaten = initial_food - state.getNumFood()
            outcome = 'win' if state.isWin() else ('lose' if state.isLose() else 'timeout')
            history.append({
                'episode': ep + 1,
                'layout': lay_name,
                'epsilon': round(agent.epsilon, 4),
                'outcome': outcome,
                'win': int(state.isWin()),
                'score': round(state.getScore(), 2),
                'food_eaten': food_eaten,
                'food_completion': round(food_eaten / max(1, initial_food), 4),
                'moves': moves,
                'mean_abs_td_error': round(td_abs_sum / max(1, moves), 5),
            })
    finally:
        random.setstate(old_rng)

    agent.epsilon = 0.0
    agent.save_weights(weights_out)

    history_out = Path(history_out)
    history_out.parent.mkdir(parents=True, exist_ok=True)
    with history_out.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    return agent, history
