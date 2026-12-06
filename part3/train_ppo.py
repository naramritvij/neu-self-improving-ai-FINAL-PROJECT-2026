"""Retrain the week 7 PPO policies and save them as checkpoints (week 7 never saved its weights).

Same code, seeds (11, 23), 100 episodes and hyperparameters as week_07_PPO_comparison.ipynb (the sixth
task, Acrobot, gets 2000 episodes). For each task we save both seeds' actors and evaluate them greedily;
the PPO score is the better seed, as the article takes the best PPO seed.
    python -m part3.train_ppo        # CPU, about 6 minutes
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from part3.envs import ENVS, StateEncoder, make_env, network, play

OUT = Path("results/part3")
SEEDS, EPISODES, GAMMA = (11, 23), 100, 0.99
LONGER = {"Acrobot-v1": 2000}  # no week 7 checkpoint here; with 100 episodes PPO never reaches the goal (-500)
CLIP_EPS, GAE_LAMBDA, ENTROPY_COEF = 0.20, 0.95, 0.01
EPOCHS, MINIBATCH, EPISODES_PER_UPDATE = 4, 64, 8
ACTOR_LR, CRITIC_LR = 3e-4, 1e-3


def ppo_update(actor, critic, actor_opt, critic_opt, trajectories):
    """PPO-Clip with GAE(lambda) on a batch of complete episodes collected with the old policy."""
    states, actions, old_logps, advantages, targets = [], [], [], [], []
    for st, ac, lp, rewards, values, terminated, bootstrap in trajectories:
        adv, gae = np.empty(len(rewards), np.float32), 0.0
        for t in reversed(range(len(rewards))):
            v_next = values[t + 1] if t + 1 < len(values) else bootstrap
            nonterminal = 0.0 if terminated[t] else 1.0
            delta = rewards[t] + GAMMA * v_next * nonterminal - values[t]
            gae = delta + GAMMA * GAE_LAMBDA * nonterminal * gae
            adv[t] = gae
        states += st
        actions += ac
        old_logps += lp
        advantages += adv.tolist()
        targets += (adv + np.asarray(values, np.float32)).tolist()

    s, a = torch.stack(states), torch.tensor(actions)
    old_lp, adv, target = torch.tensor(old_logps), torch.tensor(advantages), torch.tensor(targets)
    if len(adv) > 1 and adv.std(unbiased=False) > 1e-8:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    for _ in range(EPOCHS):
        for idx in torch.randperm(len(a)).split(MINIBATCH):
            dist = Categorical(logits=actor(s[idx]))
            ratio = (dist.log_prob(a[idx]) - old_lp[idx]).exp()
            clipped = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv[idx]
            actor_loss = -torch.minimum(ratio * adv[idx], clipped).mean() - ENTROPY_COEF * dist.entropy().mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

            value_loss = 0.5 * (critic(s[idx]).squeeze(-1) - target[idx]).square().mean()
            critic_opt.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()


def train_ppo(name, seed):
    """Returns the trained actor and the return of every training episode."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = make_env(name)
    enc = StateEncoder(env.observation_space)
    actor, critic = network(enc.dim, int(env.action_space.n)), network(enc.dim, 1)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=ACTOR_LR)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR)
    episodes = LONGER.get(name, EPISODES)
    scores, pending = np.zeros(episodes, np.float32), []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed * 10000 + episode)
        states, actions, logps, rewards, values, terminated_flags = [], [], [], [], [], []
        finished = False
        while not finished:
            state = enc(obs)
            with torch.no_grad():
                dist = Categorical(logits=actor(state))
                sample = dist.sample()
                value = float(critic(state).squeeze(-1))
            obs, reward, terminated, truncated, _ = env.step(int(sample))
            finished = bool(terminated or truncated)
            states.append(state)
            actions.append(int(sample))
            logps.append(float(dist.log_prob(sample)))
            values.append(value)
            rewards.append(float(reward))
            terminated_flags.append(bool(terminated))
            scores[episode] += float(reward)
        with torch.no_grad():  # bootstrap from the critic at a time-limit cut, not at a real terminal
            bootstrap = 0.0 if terminated_flags[-1] else float(critic(enc(obs)).squeeze(-1))
        pending.append((states, actions, logps, rewards, values, terminated_flags, bootstrap))
        if len(pending) >= EPISODES_PER_UPDATE or episode == episodes - 1:
            ppo_update(actor, critic, actor_opt, critic_opt, pending)
            pending.clear()
    env.close()
    return actor, scores


if __name__ == "__main__":
    torch.set_num_threads(1)  # faster for tiny networks
    (OUT / "ppo").mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ENVS:
        runs = {}
        for seed in SEEDS:
            actor, scores = train_ppo(name, seed)
            torch.save(actor.state_dict(), OUT / "ppo" / f"{name}_seed{seed}.pt")
            runs[seed] = dict(train_final20=float(scores[-20:].mean()), eval=play(actor, name))
            print(name, seed, runs[seed], flush=True)
        best = max(SEEDS, key=lambda s: runs[s]["eval"])
        results[name] = dict(seeds=runs, best_seed=best, score=runs[best]["eval"])
    with open(OUT / "ppo.json", "w") as f:
        json.dump(results, f, indent=2)
