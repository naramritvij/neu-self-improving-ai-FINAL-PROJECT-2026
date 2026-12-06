"""Training and evaluation datasets for the weight-space programming trainer (part3/wsp_ppo.py).

A task is one game setting, {"id", "env", "kwargs", "cap"}: the model must write, from scratch, the weights of
a policy network that plays gym.make(env, **kwargs) with episodes cut after `cap` steps (experiment 5's setup).
- Evaluation: exactly the six tasks of items 1 and 2, so a trained model is compared with Astra and PPO.
- Training: other settings of Gymnasium games: random FrozenLake maps, slippery CliffWalking, rainy or fickle
  Taxi, the other Blackjack rules and MountainCar. CartPole and Acrobot never appear in training (unseen
  games); the other four evaluation tasks are unseen settings of games seen in training.
    python -m part3.wsp_tasks        # writes data/wsp_train.jsonl and data/wsp_eval.jsonl
"""
import json
import random

from gymnasium.envs.toy_text.frozen_lake import MAPS, generate_random_map

from part3.envs import ENVS

EVAL = ["CartPole-v1", "FrozenLake-v1", "CliffWalking-v1", "Taxi-v4", "Blackjack-v1", "Acrobot-v1"]


def train_tasks(maps=40):  # about 60% FrozenLake maps, the rest spread over the other four games
    rng = random.Random(0)
    tasks = []
    for _ in range(maps):  # procedurally generated, so the model cannot memorise one answer per game
        size = rng.randint(4, 8)
        desc = generate_random_map(size, p=rng.choice([0.7, 0.8, 0.9]), seed=rng.randrange(10**9))
        if desc != MAPS["4x4"]:  # the default map belongs to the evaluation set
            tasks.append(("FrozenLake-v1", dict(desc=desc, is_slippery=rng.random() < 0.5), 10 * size))
    for cap in (50, 60, 80, 100):
        tasks.append(("CliffWalking-v1", dict(is_slippery=True), cap))
    for cap in (50, 100):
        for rainy, fickle in ((True, False), (False, True), (True, True)):
            for p in ((0.7, 0.9) if rainy else (0.8,)):  # rainy_probability only matters when it rains
                tasks.append(("Taxi-v4", dict(is_rainy=rainy, fickle_passenger=fickle, rainy_probability=p), cap))
    for natural in (False, True):  # the evaluation task uses Sutton & Barto's rules (sab=True)
        tasks.append(("Blackjack-v1", dict(sab=False, natural=natural), 20))
    for goal_velocity in (0, 0.01, 0.02):
        for cap in (200, 250, 300):
            tasks.append(("MountainCar-v0", dict(goal_velocity=goal_velocity), cap))
    return [dict(id=f"WSP/Train{i}-v0", env=env, kwargs=kwargs, cap=cap) for i, (env, kwargs, cap) in enumerate(tasks)]


if __name__ == "__main__":
    splits = {"train": train_tasks(), "eval": [dict(id=n, env=n, kwargs={}, cap=ENVS[n]) for n in EVAL]}
    for split, tasks in splits.items():
        with open(f"data/wsp_{split}.jsonl", "w") as f:
            f.writelines(json.dumps(t) + "\n" for t in tasks)
        print(split, len(tasks), "tasks")
