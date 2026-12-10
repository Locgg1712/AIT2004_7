"""Project 5 (Machine Learning): Pure-NumPy 2-Hidden-Layer MLP via Policy Distillation.

Distills a strong-but-slow Planning Teacher (depth=2 Expectimax / Alpha-Beta)
into a lightweight, sub-millisecond pure-NumPy MLP student (16 -> 32 -> 16 -> 1)
that generalizes zero-shot to 30x30 and 45x45 arenas where depth-2 tree search
becomes prohibitively slow.

Key v3 mathematical formulation (Soft-Target Policy Distillation):
1. Teacher soft targets over legal actions A(s):
       q_norm(a) = (Q_teacher(s, a) - max_a' Q_teacher(s, a')) / scale
       p_teacher(a | s) = Softmax(q_norm(a) / tau)
2. Student forward pass (2-hidden-layer ReLU MLP):
       h1 = ReLU(X W1 + b1),  h2 = ReLU(h1 W2 + b2),  z = h2 W3 + b3
       pi_theta(a | s) = Softmax(z(s, a))
3. Soft Cross-Entropy Loss + L2 Regularization:
       L(theta) = -(1/N) sum_i sum_a p_teacher(a|s_i) log pi_theta(a|s_i) + (lambda/2)||theta||_2^2
       dL / dz(s, a) = pi_theta(a | s) - p_teacher(a | s)
4. DAgger-lite rollout noise (explore_eps=0.15):
   During 15x15 data collection, Pac-Man occasionally takes a safe exploratory
   move while the depth-2 teacher still labels EVERY visited state, teaching the
   student how to recover from off-policy states on unseen 30x30 / 45x45 mazes.
5. Strict episode-level train/validation split (zero temporal leakage).
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

import ghostAgents
import layout
from game import Agent, Directions
from pacman import GameState

from extension.features import NUM_FEATURES, extract_state_action_features
from extension.generate_layouts import compute_layout_move_cap
from extensionAgents import PlanningTeacherAgent
from rlAgents import DEFAULT_TRAIN_LAYOUTS

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / 'results' / 'models' / 'mlp_policy_weights.npz'


def action_values_to_soft_targets(values: list[float], temperature: float = 0.5) -> np.ndarray:
    """Convert raw teacher action values into a calibrated probability distribution."""
    q = np.asarray(values, dtype=np.float64)
    q_shifted = q - np.max(q)
    finite_span = float(np.std(q_shifted))
    if finite_span < 1e-6:
        return np.full(len(q), 1.0 / len(q), dtype=np.float64)
    q_scaled = np.clip(q_shifted / finite_span, -8.0, 0.0) / max(1e-3, float(temperature))
    exps = np.exp(q_scaled - np.max(q_scaled))
    return exps / np.sum(exps)


class ActionScoringMLP:
    """Pure-NumPy 2-hidden-layer MLP trained with Soft Cross-Entropy + Backprop."""

    def __init__(self, input_dim: int = NUM_FEATURES, hidden1: int = 32, hidden2: int = 16, seed: int = 2026):
        self.input_dim = int(input_dim)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        rng = np.random.default_rng(seed)

        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.input_dim), size=(self.input_dim, self.hidden1))
        self.b1 = np.zeros(self.hidden1, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / self.hidden1), size=(self.hidden1, self.hidden2))
        self.b2 = np.zeros(self.hidden2, dtype=np.float64)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / self.hidden2), size=(self.hidden2, 1))
        self.b3 = np.zeros(1, dtype=np.float64)

    def forward_logits(self, X: np.ndarray) -> tuple[np.ndarray, dict]:
        """Forward pass for X of shape (K, D) returning logits (K,) and cache."""
        z1 = X @ self.W1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(0.0, z2)
        logits = (h2 @ self.W3 + self.b3).reshape(-1)
        cache = {'X': X, 'z1': z1, 'h1': h1, 'z2': z2, 'h2': h2}
        return logits, cache

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        return exps / np.sum(exps)

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_logits(X)
        return self.softmax(logits)

    def loss_and_grads(
        self,
        batch: list[tuple[np.ndarray, np.ndarray | int]],
        l2: float = 1e-4,
    ) -> tuple[float, dict, float]:
        """Compute mean Soft Cross-Entropy + L2 loss, exact backprop gradients, and top-1 agreement."""
        gW1 = np.zeros_like(self.W1)
        gb1 = np.zeros_like(self.b1)
        gW2 = np.zeros_like(self.W2)
        gb2 = np.zeros_like(self.b2)
        gW3 = np.zeros_like(self.W3)
        gb3 = np.zeros_like(self.b3)

        total_ce = 0.0
        correct = 0
        n = len(batch)

        for X, target in batch:
            logits, cache = self.forward_logits(X)
            probs = self.softmax(logits)

            if isinstance(target, (int, np.integer)):
                p_target = np.zeros_like(probs)
                p_target[int(target)] = 1.0
                top_idx = int(target)
            else:
                p_target = np.asarray(target, dtype=np.float64)
                top_idx = int(np.argmax(p_target))

            total_ce += -float(np.sum(p_target * np.log(np.maximum(probs, 1e-12))))
            if int(np.argmax(probs)) == top_idx:
                correct += 1

            # Exact gradient of Soft Cross-Entropy wrt logits: pi_theta - p_teacher
            dlogits = probs - p_target
            dlogits_col = dlogits.reshape(-1, 1)

            gW3 += cache['h2'].T @ dlogits_col
            gb3 += np.sum(dlogits_col, axis=0)
            dh2 = dlogits_col @ self.W3.T

            dz2 = dh2 * (cache['z2'] > 0.0)
            gW2 += cache['h1'].T @ dz2
            gb2 += np.sum(dz2, axis=0)
            dh1 = dz2 @ self.W2.T

            dz1 = dh1 * (cache['z1'] > 0.0)
            gW1 += cache['X'].T @ dz1
            gb1 += np.sum(dz1, axis=0)

        inv_n = 1.0 / max(1, n)
        gW1 = gW1 * inv_n + l2 * self.W1
        gb1 = gb1 * inv_n
        gW2 = gW2 * inv_n + l2 * self.W2
        gb2 = gb2 * inv_n
        gW3 = gW3 * inv_n + l2 * self.W3
        gb3 = gb3 * inv_n

        l2_term = 0.5 * l2 * (
            float(np.sum(self.W1 ** 2)) + float(np.sum(self.W2 ** 2)) + float(np.sum(self.W3 ** 2))
        )
        loss = total_ce * inv_n + l2_term
        grads = {'W1': gW1, 'b1': gb1, 'W2': gW2, 'b2': gb2, 'W3': gW3, 'b3': gb3}
        acc = correct * inv_n
        return loss, grads, acc

    def step_sgd(self, grads: dict, lr: float, momentum: float = 0.0, velocities: dict | None = None):
        """Mini-batch SGD with optional momentum."""
        for name in ('W1', 'b1', 'W2', 'b2', 'W3', 'b3'):
            param = getattr(self, name)
            if velocities is not None and momentum > 0.0:
                v = momentum * velocities[name] - lr * grads[name]
                velocities[name] = v
                setattr(self, name, param + v)
            else:
                setattr(self, name, param - lr * grads[name])

    def save(self, path: Path | str = DEFAULT_MODEL_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3,
            dims=np.array([self.input_dim, self.hidden1, self.hidden2], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> 'ActionScoringMLP':
        data = np.load(path)
        dims = data['dims']
        model = cls(int(dims[0]), int(dims[1]), int(dims[2]))
        model.W1 = data['W1']
        model.b1 = data['b1']
        model.W2 = data['W2']
        model.b2 = data['b2']
        model.W3 = data['W3']
        model.b3 = data['b3']
        return model


class MLPPolicyAgent(Agent):
    """Project 5 Distilled Neural Policy Agent using a pure-NumPy 2-layer MLP."""

    def __init__(self, modelPath: str | None = None, hidden1: int = 32, hidden2: int = 16):
        super().__init__()
        path = Path(modelPath) if modelPath else DEFAULT_MODEL_PATH
        if modelPath != '__none__' and path.exists():
            self.model = ActionScoringMLP.load(path)
        else:
            self.model = ActionScoringMLP(NUM_FEATURES, int(hidden1), int(hidden2))

    def getAction(self, state):
        legal = state.getLegalActions(0)
        if not legal:
            return Directions.STOP
        if len(legal) == 1:
            return legal[0]
        X = np.array([extract_state_action_features(state, a) for a in legal], dtype=np.float64)
        logits, _ = self.model.forward_logits(X)
        best_idx = int(np.argmax(logits))
        return legal[best_idx]


def collect_distillation_dataset(
    train_layouts: tuple[str, ...] = DEFAULT_TRAIN_LAYOUTS,
    ghost_mix: tuple[str, ...] = ('RandomGhost', 'DirectionalGhost'),
    episodes_per_layout: int = 4,
    teacher_depth: int = 2,
    temperature: float = 0.5,
    explore_eps: float = 0.15,
    max_steps_per_episode: int = 160,
    move_cap_multiplier: float = 3.0,
    seed: int = 20261205,
) -> tuple[list[list[tuple[np.ndarray, np.ndarray]]], dict]:
    """Collect episode-grouped soft-target demonstrations from PlanningTeacherAgent(depth=2).

    Uses DAgger-lite noisy rollouts (explore_eps) so the student visits and receives
    depth-2 teacher supervision on off-trajectory recovery states.
    """
    episodes_data: list[list[tuple[np.ndarray, np.ndarray]]] = []
    food_completions = []
    old_rng = random.getstate()
    rollout_rng = random.Random(seed + 999)
    try:
        ep_counter = 0
        for lay_name in train_layouts:
            lay = layout.getLayout(lay_name)
            if lay is None:
                raise FileNotFoundError(f'Layout not found: {lay_name}')
            cap = min(max_steps_per_episode, compute_layout_move_cap(lay, multiplier=move_cap_multiplier))
            for ep in range(episodes_per_layout):
                ghost_type = ghost_mix[ep % len(ghost_mix)]
                teacher = PlanningTeacherAgent(depth=str(teacher_depth), ghostType=ghost_type)
                g_cls = ghostAgents.DirectionalGhost if ghost_type == 'DirectionalGhost' else ghostAgents.RandomGhost
                state = GameState()
                state.initialize(lay, lay.numGhosts)
                ghosts = [g_cls(i) for i in range(1, state.getNumAgents())]
                initial_food = state.getNumFood()
                random.seed(seed + ep_counter * 53)
                ep_counter += 1

                ep_steps: list[tuple[np.ndarray, np.ndarray]] = []
                for _ in range(cap):
                    if state.isWin() or state.isLose():
                        break
                    legal = state.getLegalActions(0)
                    if not legal:
                        break
                    action_vals = teacher.getActionValues(state)
                    ordered_legal = list(legal)
                    vals_vec = [action_vals[a] for a in ordered_legal]
                    soft_target = action_values_to_soft_targets(vals_vec, temperature=temperature)

                    if len(ordered_legal) > 1:
                        X = np.array(
                            [extract_state_action_features(state, a) for a in ordered_legal],
                            dtype=np.float64,
                        )
                        ep_steps.append((X, soft_target))

                    best_action = max(ordered_legal, key=lambda a: action_vals[a])
                    if explore_eps > 0.0 and rollout_rng.random() < explore_eps and len(ordered_legal) > 1:
                        safe_moves = [a for a in ordered_legal if a != Directions.STOP and action_vals[a] > -50_000]
                        exec_action = rollout_rng.choice(safe_moves) if safe_moves else best_action
                    else:
                        exec_action = best_action

                    teacher.planner.last_pos = tuple(map(int, state.getPacmanPosition()))
                    state = state.generateSuccessor(0, exec_action)
                    if state.isWin() or state.isLose():
                        break
                    for g in ghosts:
                        if state.isWin() or state.isLose():
                            break
                        state = state.generateSuccessor(g.index, g.getAction(state))

                if ep_steps:
                    episodes_data.append(ep_steps)
                    food_completions.append((initial_food - state.getNumFood()) / max(1, initial_food))
    finally:
        random.setstate(old_rng)

    meta = {
        'teacher': f'PlanningTeacher_d{teacher_depth}',
        'episodes_collected': len(episodes_data),
        'mean_teacher_food_completion': round(sum(food_completions) / max(1, len(food_completions)), 4),
    }
    return episodes_data, meta


def train_mlp_policy(
    train_layouts: tuple[str, ...] = DEFAULT_TRAIN_LAYOUTS,
    ghost_mix: tuple[str, ...] = ('RandomGhost', 'DirectionalGhost'),
    episodes_per_layout: int = 4,
    teacher_depth: int = 2,
    temperature: float = 0.5,
    explore_eps: float = 0.15,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 0.08,
    momentum: float = 0.85,
    l2: float = 1e-4,
    hidden1: int = 32,
    hidden2: int = 16,
    seed: int = 20261205,
    model_out: Path = DEFAULT_MODEL_PATH,
    history_out: Path = ROOT / 'results' / 'p5_training_history.csv',
) -> tuple[MLPPolicyAgent, list[dict]]:
    """Train ActionScoringMLP via Soft-Target Policy Distillation from PlanningTeacher(depth=2)."""
    episodes_data, meta = collect_distillation_dataset(
        train_layouts=train_layouts,
        ghost_mix=ghost_mix,
        episodes_per_layout=episodes_per_layout,
        teacher_depth=teacher_depth,
        temperature=temperature,
        explore_eps=explore_eps,
        seed=seed,
    )
    if len(episodes_data) < 2:
        raise RuntimeError('Need at least 2 episodes for leak-free episode-level train/val split.')

    rng = random.Random(seed)
    rng.shuffle(episodes_data)
    val_ep_count = max(1, int(round(0.20 * len(episodes_data))))
    if val_ep_count >= len(episodes_data):
        val_ep_count = 1
    train_eps = episodes_data[val_ep_count:]
    val_eps = episodes_data[:val_ep_count]

    train_data = [sample for ep in train_eps for sample in ep]
    val_data = [sample for ep in val_eps for sample in ep]

    model = ActionScoringMLP(NUM_FEATURES, hidden1=hidden1, hidden2=hidden2, seed=seed)
    velocities = {
        name: np.zeros_like(getattr(model, name))
        for name in ('W1', 'b1', 'W2', 'b2', 'W3', 'b3')
    }

    best_val_loss = float('inf')
    best_params = None
    history = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(train_data)
        cur_lr = lr * (0.97 ** (epoch - 1))
        for start in range(0, len(train_data), batch_size):
            batch = train_data[start:start + batch_size]
            _, grads, _ = model.loss_and_grads(batch, l2=l2)
            model.step_sgd(grads, lr=cur_lr, momentum=momentum, velocities=velocities)

        train_loss, _, train_acc = model.loss_and_grads(train_data, l2=l2)
        val_loss, _, val_acc = model.loss_and_grads(val_data, l2=l2)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = {k: getattr(model, k).copy() for k in ('W1', 'b1', 'W2', 'b2', 'W3', 'b3')}
        history.append({
            'epoch': epoch,
            'teacher': meta['teacher'],
            'teacher_food_completion': meta['mean_teacher_food_completion'],
            'train_episodes': len(train_eps),
            'val_episodes': len(val_eps),
            'train_steps': len(train_data),
            'val_steps': len(val_data),
            'train_loss': round(train_loss, 5),
            'train_acc': round(train_acc, 4),
            'val_loss': round(val_loss, 5),
            'val_acc': round(val_acc, 4),
            'lr': round(cur_lr, 5),
        })

    if best_params is not None:
        for k, v in best_params.items():
            setattr(model, k, v)

    model.save(model_out)
    history_out = Path(history_out)
    history_out.parent.mkdir(parents=True, exist_ok=True)
    with history_out.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    agent = MLPPolicyAgent(modelPath=str(model_out))
    return agent, history