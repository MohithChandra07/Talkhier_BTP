"""
Policy Controllers for RL Meta-Controller
TalkHier BTP - Proposed Middleware Contribution 3 (Part B)

Implements:
1. FixedThresholdPolicy (TalkHier Baseline: rigid cutoff M >= threshold)
2. LinUCBPolicy (Contextual Multi-Armed Bandit with exploration bonus)
3. QLearningPolicy (Lightweight Tabular / Feature-based Q-learning)
"""

import os
import sys
import json
from typing import Dict, Any, List, Optional, Tuple, Sequence
import numpy as np

_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from multiagent.rl_env import RefinementState, ACTION_NAMES, ACTION_IDS


class BasePolicy:
    """Base policy interface for supervisory refinement actions."""

    def select_action(self, state: RefinementState, valid_actions: Optional[Sequence[int]] = None) -> int:
        raise NotImplementedError

    def update(self, state: RefinementState, action: int, reward: float):
        pass


class FixedThresholdPolicy(BasePolicy):
    """
    TalkHier Baseline policy:
    If aggregate score >= threshold -> ACCEPT (0)
    Else -> REVISE (1) / VERIFY_MORE (2)
    """

    def __init__(self, accept_threshold: float = 7.0, revise_threshold: float = 4.0):
        self.accept_threshold = accept_threshold
        self.revise_threshold = revise_threshold

    def select_action(self, state: RefinementState, valid_actions: Optional[Sequence[int]] = None) -> int:
        allowed = list(valid_actions) if valid_actions else [0, 1, 2, 3]
        if state.aggregate_score >= self.accept_threshold:
            pref = 0
        elif state.aggregate_score <= self.revise_threshold:
            pref = 1
        else:
            pref = 2
        if pref in allowed:
            return pref
        return 1 if (pref == 2 and 1 in allowed) else allowed[0]


class LinUCBPolicy(BasePolicy):
    """
    LinUCB Contextual Bandit:
    For each action a in {0, 1, 2, 3}, maintains:
      A_a = D_a^T D_a + I_d
      b_a = D_a^T r_a
      theta_a = A_a^{-1} b_a
    Action selection:
      a* = argmax_{a in valid_actions} [ theta_a^T s + alpha * sqrt(s^T A_a^{-1} s) ]
    """

    def __init__(self, state_dim: int = 7, n_actions: int = 4, alpha: float = 0.8):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.alpha = float(alpha)

        # Ridge regression statistics for each action
        self.A = [np.eye(state_dim) for _ in range(n_actions)]
        self.b = [np.zeros(state_dim) for _ in range(n_actions)]
        self.A_inv = [np.eye(state_dim) for _ in range(n_actions)]

    def select_action(self, state: RefinementState, valid_actions: Optional[Sequence[int]] = None) -> int:
        s = state.to_vector()
        allowed = set(valid_actions) if valid_actions else set(range(self.n_actions))
        p = np.full(self.n_actions, -1e9, dtype=float)

        for a in range(self.n_actions):
            if a not in allowed:
                continue
            theta_a = self.A_inv[a] @ self.b[a]
            mean_est = float(theta_a @ s)
            conf_bound = self.alpha * float(np.sqrt(np.maximum(1e-8, s.T @ self.A_inv[a] @ s)))
            p[a] = mean_est + conf_bound

        return int(np.argmax(p))

    def update(self, state: RefinementState, action: int, reward: float):
        s = state.to_vector()
        a = int(action)
        if 0 <= a < self.n_actions:
            self.A[a] += np.outer(s, s)
            self.b[a] += reward * s
            # Recompute pseudo-inverse
            self.A_inv[a] = np.linalg.pinv(self.A[a])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": "linucb",
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "A": [a.tolist() for a in self.A],
            "b": [b.tolist() for b in self.b],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LinUCBPolicy":
        obj = cls(
            state_dim=int(data.get("state_dim", 7)),
            n_actions=int(data.get("n_actions", 4)),
            alpha=float(data.get("alpha", 0.5)),
        )
        obj.A = [np.asarray(a, dtype=float) for a in data["A"]]
        obj.b = [np.asarray(b, dtype=float) for b in data["b"]]
        obj.A_inv = [np.linalg.pinv(a) for a in obj.A]
        return obj

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "LinUCBPolicy":
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))


class LightweightDQNPolicy(BasePolicy):
    """
    Linear function approximation Q-Learning / lightweight DQN controller:
    Q(s, a) = w_a^T s
    Updated via semi-gradient TD error:
      delta = r + gamma * max_a' Q(s', a') - Q(s, a)
      w_a <- w_a + lr * delta * s
    """

    def __init__(self, state_dim: int = 7, n_actions: int = 4, lr: float = 0.05, gamma: float = 0.95, epsilon: float = 0.1):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        # Weight vectors for each action
        self.weights = np.zeros((n_actions, state_dim))
        # Initial priors: bias ACCEPT for high scores and REVISE for low scores
        self.weights[0, 4] = 1.0   # Action 0 (ACCEPT) positively weighted on score
        self.weights[1, 4] = -1.0  # Action 1 (REVISE) negatively weighted on score

    def q_values(self, s: np.ndarray) -> np.ndarray:
        return self.weights @ s

    def select_action(self, state: RefinementState, valid_actions: Optional[Sequence[int]] = None) -> int:
        s = state.to_vector()
        allowed = list(valid_actions) if valid_actions else list(range(self.n_actions))
        if np.random.rand() < self.epsilon:
            return int(np.random.choice(allowed))
        q = self.q_values(s)
        masked_q = np.full(self.n_actions, -1e9, dtype=float)
        for a in allowed:
            masked_q[a] = q[a]
        return int(np.argmax(masked_q))

    def update(self, state: RefinementState, action: int, reward: float, next_state: Optional[RefinementState] = None, done: bool = True):
        s = state.to_vector()
        a = int(action)
        current_q = float(self.weights[a] @ s)

        if done or next_state is None:
            target = reward
        else:
            s_next = next_state.to_vector()
            target = reward + self.gamma * float(np.max(self.q_values(s_next)))

        td_error = target - current_q
        self.weights[a] += self.lr * td_error * s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": "dqn",
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "weights": self.weights.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LightweightDQNPolicy":
        obj = cls(
            state_dim=int(data.get("state_dim", 7)),
            n_actions=int(data.get("n_actions", 4)),
            lr=float(data.get("lr", 0.05)),
            gamma=float(data.get("gamma", 0.95)),
            epsilon=float(data.get("epsilon", 0.0)),
        )
        obj.weights = np.asarray(data["weights"], dtype=float)
        return obj

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "LightweightDQNPolicy":
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))

