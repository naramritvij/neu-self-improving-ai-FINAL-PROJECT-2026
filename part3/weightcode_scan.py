"""Item 4 (extra credit): WeightCode's SCAN experiment on CPU (paper Fig. 1b left, Table 2, Sec. A.6).

SCAN's add-primitive split trains a Transformer on every command except the compositions of "jump", which it only
sees alone, so it gets none of them right. In WeightCode a frozen LLM wrote a weight program that installs the
missing skill without gradients, changing 257 weights:
  1. jump's embedding becomes the centroid of walk/look/run: a primitive with no identity of its own, so the network
     computes the command's structure as it does for those three, with their logits level at the jump slots;
  2. a new I_JUMP output row is the mean of the walk/look/run rows, with a bias just below the smallest margin by
     which the network's own walk/look/run answers win, so I_JUMP wins exactly where the three are level.
We train our own copy of the paper's network on CPU (fewer epochs) and rerun that published program on it
(centroid_meanrow_floor.py, session s9be29c2c302e4daa, rewritten here in torch) with no LLM call. This replicates
the result and tests the paper's claim that a kept program recomputes a working edit on a new network.
    python -m part3.weightcode_scan        # CPU, about 30 minutes
"""
import copy
import json
import math
import random
import time
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SCAN = ("https://raw.githubusercontent.com/brendenlake/SCAN/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/"
        "add_prim_split/tasks_{}_addprim_jump.txt")  # the commit the paper uses
VERBS = ["walk", "look", "run", "jump"]
TOKENS = ["PAD", "BOS", "SEP", "OUT", *VERBS, "turn", "left", "right", "opposite", "around", "twice", "thrice",
          "and", "after"]
CLASSES = ["I_WALK", "I_LOOK", "I_RUN", "I_JUMP", "I_TURN_LEFT", "I_TURN_RIGHT", "END"]
TOK = {t: i for i, t in enumerate(TOKENS)}
SLOTS = 48                   # longest action sequence in SCAN
SEQ = 2 + 9 + SLOTS          # BOS, at most 9 words, SEP, one OUT slot per action
EPOCHS, BATCH, LR, WARMUP = 60, 256, 1e-3, 1000   # paper: 800 epochs on a GPU; the rest of the recipe is the paper's
OUT = Path("results/part3/weightcode_scan.json")


def load(split):
    """(command, actions) rows of the official file, e.g. ("jump twice", ["I_JUMP", "I_JUMP"])."""
    text = urllib.request.urlopen(SCAN.format(split)).read().decode()
    return [(line[4:].split(" OUT: ")[0], line.split(" OUT: ")[1].split()) for line in text.splitlines() if line]


def encode(rows):
    """Token rows [BOS, words, SEP, OUT x 48] and labels: the k-th action at the k-th OUT slot, END after the last."""
    x = torch.full((len(rows), SEQ), TOK["PAD"])
    y = torch.full((len(rows), SEQ), -100)  # -100: ignored by the loss
    for i, (command, actions) in enumerate(rows):
        words = command.split()
        tokens = ["BOS", *words, "SEP"] + ["OUT"] * SLOTS
        x[i, :len(tokens)] = torch.tensor([TOK[t] for t in tokens])
        if actions is not None:
            y[i, len(words) + 2:len(tokens)] = torch.tensor([CLASSES.index(a) for a in actions]
                                                            + [CLASSES.index("END")] * (SLOTS - len(actions)))
    return x, y


def grammar():
    """Every command of SCAN's grammar (20,910), as the program enumerates them."""
    units = VERBS + [f"{v} {m}{d}" for v in VERBS + ["turn"] for d in ("left", "right") for m in ("", "opposite ", "around ")]
    phrases = [u + s for u in units for s in ("", " twice", " thrice")]
    return phrases + [f"{a} {j} {b}" for a in phrases for b in phrases for j in ("and", "after")]


class Transformer(nn.Module):
    """The paper's network: encoder-only, pre-LayerNorm, width 128, 4 layers, 4 heads, MLP 512, a class per position."""

    def __init__(self, d=128, layers=4):
        super().__init__()
        self.tok_emb = nn.Embedding(len(TOKENS), d)
        self.pos_emb = nn.Embedding(SEQ, d)
        block = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(CLASSES))

    def forward(self, x):
        h = self.tok_emb(x) + self.pos_emb.weight
        return self.head(self.ln_f(self.blocks(h, src_key_padding_mask=x == TOK["PAD"])))


@torch.no_grad()
def logits_of(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 1024]) for i in range(0, len(x), 1024)])


def exact_match(model, rows):
    """Share of commands whose every OUT slot is right."""
    x, y = encode(rows)
    right = (logits_of(model, x).argmax(-1) == y) | (y == -100)
    return right.all(-1).float().mean().item()


def train(rows):
    torch.manual_seed(0)
    model = Transformer()
    decay = [p for n, p in model.named_parameters() if n.endswith("weight") and p.dim() == 2 and "emb" not in n]
    rest = [p for n, p in model.named_parameters() if all(p is not q for q in decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.98))
    x, y = encode(rows)
    total, step = EPOCHS * math.ceil(len(x) / BATCH), 0
    for epoch in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(x)).split(BATCH):
            progress = max(0, step - WARMUP) / max(1, total - WARMUP)  # linear warmup, then cosine down to 0.1 x LR
            lr = LR * min(1, (step + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
            for group in opt.param_groups:
                group["lr"] = lr
            loss = F.cross_entropy(model(x[idx]).flatten(0, 1), y[idx].flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        print(f"epoch {epoch + 1}: loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def weight_program(model):
    """WeightCode's program: three rows of the network change and nothing between them (no gradients, no labels)."""
    E, W, b = model.tok_emb.weight, model.head.weight, model.head.bias
    verbs, jump = [TOK[v] for v in ("walk", "look", "run")], TOK["jump"]
    E[jump] = E[verbs].mean(0)  # 1) jump -> centroid of the three trained primitives
    # 2) the network's own walk/look/run answers on every jump-free command of the grammar, and by how much the
    #    winner beats the mean of the three; the smallest such margin bounds where I_JUMP may win
    x, _ = encode([(c, None) for c in grammar() if "jump" not in c.split()])
    slots = logits_of(model, x)[x == TOK["OUT"]]
    slots = slots[slots.argmax(-1) < 3]  # classes 0-2 are I_WALK, I_LOOK, I_RUN
    floor = (slots.max(-1).values - slots[:, :3].mean(-1)).min()
    # 3) the I_JUMP row (class 3) = mean of the three rows, bias = their mean bias + 0.9 x that floor
    W[3] = W[:3].mean(0)
    b[3] = b[:3].mean() + 0.9 * floor
    return floor.item()


if __name__ == "__main__":
    train_rows, new_rows = load("train"), load("test")
    old = sorted({c for c, _ in train_rows if c != "jump"})
    held = set(random.Random(0).sample(old, 1000))  # 1000 old commands held out of training, to check they still work
    old_test = [(c, a) for c, a in train_rows if c in held]
    old_test = list({c: (c, a) for c, a in old_test}.values())
    start = time.time()
    base = train([(c, a) for c, a in train_rows if c not in held])  # duplicates and the "jump" rows kept, as in the paper

    edited = copy.deepcopy(base)
    floor = weight_program(edited)
    changed = sum(int((p != q).sum()) for p, q in zip(base.parameters(), edited.parameters()))
    embedding_only, head_only = copy.deepcopy(base), copy.deepcopy(base)  # the paper's ablation (Sec. A.6)
    embedding_only.tok_emb.load_state_dict(edited.tok_emb.state_dict())
    head_only.head.load_state_dict(edited.head.state_dict())

    result = dict(epochs=EPOCHS, train_minutes=round((time.time() - start) / 60, 1),
                  n_weights=sum(p.numel() for p in base.parameters()), weights_changed=changed, margin_floor=floor,
                  n_new=len(new_rows), n_old=len(old_test))
    for name, net in (("before", base), ("after", edited), ("embedding_only", embedding_only), ("head_only", head_only)):
        result[name] = dict(new=exact_match(net, new_rows), old=exact_match(net, old_test))
    print(json.dumps(result, indent=2))
    OUT.write_text(json.dumps(result, indent=2) + "\n")
