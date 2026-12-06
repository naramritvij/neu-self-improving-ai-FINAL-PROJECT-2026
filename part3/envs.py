"""The five Gymnasium tasks from weeks 5 and 7 plus a sixth (Acrobot), with the week 7 state encoder and
policy network.

Copied from week_07_PPO_comparison.ipynb (same episode caps, encoder and 32-32 Tanh MLP) so that the PPO
checkpoints and Astra's networks see exactly the same inputs.
"""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ENVS = {"CartPole-v1": 100, "FrozenLake-v1": 40, "CliffWalking-v1": 60, "Taxi-v4": 50, "Blackjack-v1": 20,  # episode caps
        "Acrobot-v1": 500}  # item 2: the sixth task, with Gymnasium's own 500-step cap
HIDDEN = 32
EVAL_EPISODES = 100
EVAL_SEED = 1_000_000  # evaluation resets use seeds 1,000,000+i, never seen in training (training uses seed*10000+episode)


def make_env(name):
    return gym.wrappers.TimeLimit(gym.make(name), max_episode_steps=ENVS[name])


class StateEncoder:
    """Discrete -> one-hot, Tuple of Discrete -> concatenated one-hots, Box -> scaled to about [-1, 1]."""

    def __init__(self, space):
        if isinstance(space, gym.spaces.Discrete):
            self.kind, self.dim = "discrete", int(space.n)
        elif isinstance(space, gym.spaces.Tuple):
            self.kind, self.sizes = "tuple", [int(s.n) for s in space.spaces]
            self.dim = sum(self.sizes)
        else:
            self.kind, self.dim = "box", int(np.prod(space.shape))
            lo, hi = np.asarray(space.low, np.float32).reshape(-1), np.asarray(space.high, np.float32).reshape(-1)
            both = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
            self.center = np.where(both, (np.where(both, lo, 0) + np.where(both, hi, 0)) / 2, 0)
            self.scale = np.maximum(np.where(both, (np.where(both, hi, 0) - np.where(both, lo, 0)) / 2, 1), 1e-5)

    def __call__(self, obs):
        if self.kind == "discrete":
            return F.one_hot(torch.tensor(int(obs)), self.dim).float()
        if self.kind == "tuple":
            return torch.cat([F.one_hot(torch.tensor(int(x)), n).float() for x, n in zip(obs, self.sizes)])
        v = (np.asarray(obs, np.float32).reshape(-1) - self.center) / self.scale
        return torch.from_numpy(np.clip(v, -10, 10).astype(np.float32))


def network(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, HIDDEN), nn.Tanh(),
                         nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
                         nn.Linear(HIDDEN, output_dim))


def policy_for(name):
    """An untrained policy network with the right input and output sizes for this task."""
    env = make_env(name)
    net = network(StateEncoder(env.observation_space).dim, int(env.action_space.n))
    env.close()
    return net


@torch.no_grad()
def play(actor, name, episodes=EVAL_EPISODES):
    """Mean return of the greedy policy (argmax over the network's outputs), the same rule for PPO and Astra."""
    env = make_env(name)
    enc = StateEncoder(env.observation_space)
    total = 0.0
    for i in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + i)
        done = False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(int(actor(enc(obs)).argmax()))
            total += float(reward)
            done = terminated or truncated
    env.close()
    return total / episodes
