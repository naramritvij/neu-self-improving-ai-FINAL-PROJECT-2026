"""Item 3: PPO with LoRA that trains an open model (Qwen2.5-7B-Instruct) to write policy networks from scratch.

Weight-space programming as an RL environment, one step per episode:
  state  = a task's prompt: the game's source, how the network is run and the all-zero network (the prompt
           Astra got in experiment 5, part3/astra.py); tasks come from part3/wsp_tasks.py
  action = the model's whole reply; its `W1[...] = ...` assignments are applied to the all-zero network
  reward = the mean return of that network (a reply with no valid assignments leaves the all-zero network),
           standardized among the GROUP replies to the same task because games score on very different
           scales (Taxi about -200 to 20, FrozenLake 0 to 1), plus 1 if all the reply's assignments are valid:
           the base 7B model gets the format right only a quarter of the time, and when every reply of a
           group plays the all-zero network the returns alone give no signal.
PPO as in RLHF: every reply token is an action; the reward comes at the last token and every token pays a KL
penalty to the base model (adapter off); a value head on the last hidden state is the critic; advantages come
from GAE; then EPOCHS passes of the clipped PPO objective over the batch.
Simplified for one step on one GPU: Hugging Face generate() instead of vLLM, and one reply per forward pass.
    python -m part3.wsp_ppo          # smoke test on CPU with a 0.5B model
    modal run modal_app.py::part3    # Qwen2.5-7B on an H100: evaluate, one PPO step, evaluate again
"""
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

import gymnasium as gym
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from part3 import envs
from part3.astra import build_prompt, parse_weights

MODEL = "Qwen/Qwen2.5-7B-Instruct"
TASKS, GROUP = 4, 4        # tasks per step x replies per task = 16 episodes per PPO step
MAX_REPLY = 1536           # tokens per reply
EPISODES = 20              # games played to score a training reply (evaluation plays 100)
EPOCHS, MINIBATCH = 2, 4   # PPO passes over the batch, replies per optimizer step
CLIP, GAMMA, LAMBDA = 0.2, 1.0, 0.95
BETA, VALUE_COEF, LR = 0.01, 0.1, 1e-5
DATA = Path(__file__).parent.parent / "data"


def load_tasks(split):
    tasks = [json.loads(line) for line in open(DATA / f"wsp_{split}.jsonl")]
    for t in tasks:  # register each training setting under its own id, so part3/envs.py and astra.py work on it
        if t["id"] not in envs.ENVS:
            gym.register(t["id"], entry_point=gym.spec(t["env"]).entry_point, kwargs=t["kwargs"])
            envs.ENVS[t["id"]] = t["cap"]
    return tasks


def prompt(task):
    text = build_prompt(task["id"])
    if task["kwargs"]:  # the source shows only the default setting, so say which one this is
        setting = f"## The setting\nThe environment is gym.make({task['env']!r}, **{task['kwargs']}).\n\n"
        text = text.replace("## The game:", setting + "## The game:", 1)
    return text


def score(task, reply, episodes):
    """(mean return of the network the reply writes, whether the reply was valid)."""
    try:
        return envs.play(parse_weights(reply, envs.policy_for(task["id"])), task["id"], episodes), True
    except Exception:  # not parsable, unknown name, wrong shape...: the network stays all zero
        net = envs.policy_for(task["id"])
        for p in net.parameters():
            torch.nn.init.zeros_(p)
        return envs.play(net, task["id"], episodes), False


def generate(model, tok, prompts, sample):
    """One reply per prompt, as (prompt ids, reply ids) without padding. Sampling uses the raw policy
    (temperature 1, no top-k/top-p), so the PPO probabilities are the ones the replies were drawn from."""
    tok.padding_side = "left"
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    batch = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    options = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=MAX_REPLY, repetition_penalty=1.0, **options)
    n, stops = batch.input_ids.shape[1], torch.tensor(model.generation_config.eos_token_id, device=model.device).reshape(-1)
    pairs = []
    for mask, row in zip(batch.attention_mask, out):
        reply = row[n:]
        ends = torch.isin(reply, stops).nonzero()
        pairs.append((row[:n][mask.bool()], reply[:int(ends[0]) + 1] if len(ends) else reply))
    return pairs


def logprobs_and_values(model, head, ids, n_prompt):
    """Log-prob of every reply token, and the critic's value of the state before it."""
    inner = model.get_base_model()  # the causal LM with the LoRA layers inside
    h = inner.model(input_ids=ids[None]).last_hidden_state[0, n_prompt - 1:-1]  # the states that predict the reply
    logp = torch.log_softmax(inner.lm_head(h).float(), -1).gather(1, ids[n_prompt:, None])[:, 0]
    return logp, head(h.float())[:, 0]


def gae(rewards, values):
    adv, last = torch.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        last = rewards[t] + GAMMA * next_value - values[t] + GAMMA * LAMBDA * last
        adv[t] = last
    return adv


def ppo_step(model, head, opt, tok, tasks):
    model.eval()
    tasks = [t for t in tasks for _ in range(GROUP)]
    pairs = generate(model, tok, [prompt(t) for t in tasks], sample=True)
    scores = [score(t, tok.decode(r, skip_special_tokens=True), EPISODES) for t, (_, r) in zip(tasks, pairs)]
    returns = [s for s, _ in scores]
    rewards = []
    for g in range(0, len(returns), GROUP):
        group = returns[g:g + GROUP]
        rewards += [(x - statistics.mean(group)) / (statistics.pstdev(group) + 1e-6) + valid
                    for x, (_, valid) in zip(group, scores[g:g + GROUP])]

    batch = []
    with torch.no_grad():  # what the policy that wrote the replies thought of them
        for (p, r), reward in zip(pairs, rewards):
            ids = torch.cat([p, r])
            logp, values = logprobs_and_values(model, head, ids, len(p))
            with model.disable_adapter():
                ref, _ = logprobs_and_values(model, head, ids, len(p))
            token_rewards = -BETA * (logp - ref)
            token_rewards[-1] += reward
            adv = gae(token_rewards, values)
            batch.append(dict(ids=ids, n=len(p), logp=logp, adv=adv, ret=adv + values))
    advs = torch.cat([b["adv"] for b in batch])
    for b in batch:
        b["adv"] = (b["adv"] - advs.mean()) / (advs.std() + 1e-8)

    model.train()
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    losses = []
    for _ in range(EPOCHS):
        random.shuffle(batch)
        for i in range(0, len(batch), MINIBATCH):
            for b in batch[i:i + MINIBATCH]:  # one reply per forward pass; gradients accumulate
                logp, values = logprobs_and_values(model, head, b["ids"], b["n"])
                ratio = torch.exp(logp - b["logp"])
                policy_loss = -torch.min(ratio * b["adv"], ratio.clamp(1 - CLIP, 1 + CLIP) * b["adv"]).mean()
                value_loss = 0.5 * (values - b["ret"]).square().mean()
                loss = policy_loss + VALUE_COEF * value_loss
                (loss / MINIBATCH).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
    return dict(mean_return=statistics.mean(returns), valid=sum(v for _, v in scores) / len(scores),
                reply_tokens=statistics.mean(len(r) for _, r in pairs), loss=statistics.mean(losses))


def evaluate(model, tok, tasks):
    """Greedy reply per evaluation task, scored over 100 episodes like Astra and PPO in items 1 and 2."""
    model.eval()
    pairs = generate(model, tok, [prompt(t) for t in tasks], sample=False)
    results = {}
    for t, (_, r) in zip(tasks, pairs):
        reply = tok.decode(r, skip_special_tokens=True)
        mean_return, valid = score(t, reply, envs.EVAL_EPISODES)
        results[t["id"]] = dict(score=mean_return, valid=valid, reply=reply)
    return results


def train(steps, out, model_name=MODEL, log=print):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16 if device == "cuda" else torch.float32, device_map=device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    head = torch.nn.Linear(model.config.hidden_size, 1, device=device)  # the critic, in float32
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=LR)

    train_tasks, eval_tasks = load_tasks("train"), load_tasks("eval")
    random.Random(0).shuffle(train_tasks)
    log(dict(step=0, eval=evaluate(model, tok, eval_tasks)))  # the base model, before any training
    for step in range(steps):
        start = time.time()
        stats = ppo_step(model, head, opt, tok, train_tasks[step * TASKS:(step + 1) * TASKS])
        model.save_pretrained(f"{out}/step_{step + 1}")
        torch.save(head.state_dict(), f"{out}/step_{step + 1}/value_head.pt")
        log(dict(step=step + 1, **stats, seconds=round(time.time() - start)))
    log(dict(step=steps, eval=evaluate(model, tok, eval_tasks)))


if __name__ == "__main__":  # smoke test on CPU: tiny model, batch and replies; checks every line runs
    TASKS, GROUP, MAX_REPLY, EPISODES = 2, 2, 24, 2
    train(1, tempfile.mkdtemp(), "Qwen/Qwen2.5-0.5B-Instruct",
          log=lambda row: print(json.dumps(row, default=str)[:600], flush=True))
