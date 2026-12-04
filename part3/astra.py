"""Experiment 5 of "Sparks of Weight-Space Programming": Astra writes a policy network from scratch.

As in the article, Astra gets the game's rules and source code and the network with every weight at 0. It
has no data, gradients or tools and never plays the game: it writes every weight in one reply. We then play
its network with the same greedy evaluation as the PPO checkpoints (part3/envs.py).
    python -m part3.astra                 # all five tasks; needs OPENAI_API_KEY
    python -m part3.astra Taxi-v4         # one task
"""
import inspect
import json
import re
import sys
from pathlib import Path

import torch

from part3 import envs
from part3.envs import ENVS, make_env, play, policy_for

MODEL = "gpt-6-astra"
OUT = Path("results/part3")
LAYERS = {"W1": "0.weight", "b1": "0.bias", "W2": "2.weight", "b2": "2.bias", "W3": "4.weight", "b3": "4.bias"}

PROMPT = """Write, from scratch, the weights of a policy network that plays {name} as well as possible.
No training and no tools: you choose every number yourself, in one reply. You cannot run the game or the network.

## The game: Gymnasium source code (rules in the docstring)
```python
{game_source}
```

## How your network is used
Episodes are cut after {cap} steps. Each observation is encoded by `StateEncoder` into a {inputs}-number vector x;
the network computes logits = W3 tanh(W2 tanh(W1 x + b1) + b2) + b3 and the agent takes action argmax(logits).
Your score is the mean return over 100 episodes. The code that runs it:
```python
{harness_source}
```

## The network, with every weight at 0
W1 is {hidden}x{inputs}, W2 is {hidden}x{hidden}, W3 is {actions}x{hidden}. "W1 row i" holds the weights from all
{inputs} inputs into hidden unit i (PyTorch layout: rows are output units, columns are inputs).
{weights}

## Answer format
After your reasoning, write the weights between the lines BEGIN WEIGHTS and END WEIGHTS, one line per row,
in exactly the format above: "W1 row i: v0 v1 ..." with all values of that row, and "b1: v0 v1 ...".
Any row or bias you leave out stays 0."""


def format_weights(net):
    """The network as text: one line per weight row and one per bias, like the article's prompts."""
    lines, params = [], net.state_dict()
    for name, key in LAYERS.items():
        t = params[key]
        rows = [f"{name}: " + " ".join(f"{v:.4g}" for v in t.tolist())] if t.dim() == 1 else \
               [f"{name} row {i}: " + " ".join(f"{v:.4g}" for v in row) for i, row in enumerate(t.tolist())]
        lines += rows
    return "\n".join(lines)


def parse_weights(text, net):
    """Load the weights from Astra's reply into `net` (all zeros first). Raises if a line has the wrong length."""
    block = text.split("BEGIN WEIGHTS")[-1].split("END WEIGHTS")[0]
    params = {key: torch.zeros_like(t) for key, t in net.state_dict().items()}
    for m in re.finditer(r"^\s*(W[123]) row (\d+):(.*)$|^\s*(b[123]):(.*)$", block, re.M):
        name, row, values = (m[1], int(m[2]), m[3]) if m[1] else (m[4], None, m[5])
        target = params[LAYERS[name]] if row is None else params[LAYERS[name]][row]
        values = torch.tensor([float(v) for v in values.split()])
        if values.numel() != target.numel():
            raise ValueError(f"{name} row {row}: expected {target.numel()} values, got {values.numel()}")
        target.copy_(values)
    net.load_state_dict(params)
    return net


def build_prompt(name):
    env = make_env(name)
    game = inspect.getsource(inspect.getmodule(type(env.unwrapped)))
    env.close()
    zero = parse_weights("", policy_for(name))  # an empty reply leaves every weight at 0
    return PROMPT.format(name=name, game_source=game, cap=ENVS[name], harness_source=inspect.getsource(envs),
                         inputs=zero[0].in_features, hidden=envs.HIDDEN, actions=zero[4].out_features,
                         weights=format_weights(zero))


def ask_astra(prompt):
    from openai import OpenAI

    response = OpenAI().responses.create(model=MODEL, input=prompt)  # no tools passed, so Astra has none
    if response.status != "completed":
        raise RuntimeError(f"Astra's reply is {response.status}: {response.incomplete_details}")
    return response.output_text, response.usage.output_tokens


if __name__ == "__main__":
    (OUT / "astra").mkdir(parents=True, exist_ok=True)
    ppo = json.load(open(OUT / "ppo.json"))
    path = OUT / "astra.json"
    results = json.load(open(path)) if path.exists() else {}
    for name in sys.argv[1:] or ENVS:
        prompt = build_prompt(name)
        reply, tokens = ask_astra(prompt)
        (OUT / "astra" / f"{name}_prompt.txt").write_text(prompt, encoding="utf-8")
        (OUT / "astra" / f"{name}_reply.txt").write_text(reply, encoding="utf-8")  # reasoning and weights, for the logs
        net = parse_weights(reply, policy_for(name))
        torch.save(net.state_dict(), OUT / "astra" / f"{name}.pt")
        results[name] = dict(astra=play(net, name), ppo=ppo[name]["score"], output_tokens=tokens)
        print(name, results[name], flush=True)
        with open(path, "w") as f:  # saved after every task, so a failure keeps the finished ones
            json.dump(results, f, indent=2)
