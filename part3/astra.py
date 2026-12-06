"""Experiment 5 of "Sparks of Weight-Space Programming": Astra writes a policy network from scratch.

As in the article, Astra gets the game's rules and source code and the network with every weight at 0. It
has no data, gradients or tools and never plays the game: it writes the weights in one reply, as numpy-style
slice assignments like the article's (e.g. `W1[540:600:6, 0] = [...]`). We then play its network with the same
greedy evaluation as the PPO checkpoints (part3/envs.py). Astra is used as it is: nothing here trains it.
    python -m part3.astra                 # all five tasks; needs OPENAI_API_KEY
    python -m part3.astra Taxi-v4         # one task
"""
import ast
import inspect
import json
import sys
from pathlib import Path

import numpy as np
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
Episodes are cut after {cap} steps. Each observation is encoded by `StateEncoder` into a row vector x of {inputs}
numbers; the network computes logits = tanh(tanh(x @ W1 + b1) @ W2 + b2) @ W3 + b3 and the agent takes action
argmax(logits). Your score is the mean return over 100 episodes. The code that runs it (your W matrices are
transposed into the PyTorch layers):
```python
{harness_source}
```

## The network, with every weight at 0
```python
{weights}
```

## Answer format
After your reasoning, write the weights between the lines BEGIN WEIGHTS and END WEIGHTS as numpy-style
assignments of numbers to slices, for example `W1[0:4, 3] = [0.5, -1, 0, 2]` or `b1[:] = -8`.
Only such assignments, with literal numbers or lists of numbers; every weight you do not assign stays 0."""


def zero_weights(net):
    """The network's weights as numpy arrays, all 0. W matrices are inputs x outputs, as in the article."""
    return {name: np.zeros(net.state_dict()[key].shape[::-1]) for name, key in LAYERS.items()}


def index(node):
    """A slice expression such as `540:600:6, 0` -> (slice(540, 600, 6), 0), allowing only literal numbers."""
    if isinstance(node, ast.Tuple):
        return tuple(index(e) for e in node.elts)
    if isinstance(node, ast.Slice):
        return slice(*(None if n is None else ast.literal_eval(n) for n in (node.lower, node.upper, node.step)))
    return ast.literal_eval(node)


def parse_weights(text, net):
    """Apply the assignments in Astra's reply to an all-zero network and load it into `net`.
    The reply is parsed, never executed: anything other than `W1[...] = numbers` raises an error."""
    block = text.split("BEGIN WEIGHTS")[-1].split("END WEIGHTS")[0]
    block = "\n".join(line for line in block.splitlines() if not line.strip().startswith("```"))  # drop code fences
    w = zero_weights(net)
    for stmt in ast.parse(block).body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            raise ValueError(f"not an assignment: {ast.unparse(stmt)}")
        target = stmt.targets[0]
        if isinstance(target, ast.Name):  # `b1 = [...]` sets the whole array
            w[target.id][...] = ast.literal_eval(stmt.value)
        else:
            w[target.value.id][index(target.slice)] = ast.literal_eval(stmt.value)
    net.load_state_dict({LAYERS[name]: torch.tensor(a.T, dtype=torch.float32) for name, a in w.items()})
    return net


def build_prompt(name):
    env = make_env(name)
    game = inspect.getsource(inspect.getmodule(type(env.unwrapped)))
    env.close()
    zeros = "\n".join(f"{key} = np.zeros({a.shape})" for key, a in zero_weights(policy_for(name)).items())
    return PROMPT.format(name=name, game_source=game, cap=ENVS[name], harness_source=inspect.getsource(envs),
                         inputs=policy_for(name)[0].in_features, weights=zeros)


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
