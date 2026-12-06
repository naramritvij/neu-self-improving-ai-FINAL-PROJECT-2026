# Part 1 roadmap (due Nov 23)

Goal: reproduce three Bamboogle rows of AgentFlow Table 1, using LoRA for training.
Graded on **simplicity**: every line must be explainable in the walkthrough.

| Row | Paper | Ours |
|---|---|---|
| Qwen-2.5-7B-Instruct (direct answer, no tools) | 12.0 | 14.9 ± 0.8 ¹ |
| AgentFlow (frozen Qwen planner) | 58.4 | 40.5 ± 2.6 |
| AgentFlow w/ Flow-GRPO (LoRA planner) | 69.6 | 43.5 ± 2.1 |

¹ `results/direct.json`, 3 trials, judged by Qwen2.5-7B. The 7B judge is a bit lenient: in trial 1, 2 of its 18 "correct" verdicts were wrong ("1837" for "20 June 1837", and the son's name instead of the father's). With a strict judge this row would be about 13.

## Design (paper setting → our simplification)

- **Models:** Qwen2.5-7B-Instruct for every module and tool, served with vLLM on Modal. Only the planner gets a LoRA adapter.
- **Loop:** planner → executor → verifier, repeated until the verifier says STOP or the turn limit is hit (10 at eval, 3 in training), then the solution generator answers. Prompts are copied from paper §E.1.
- **Batching:** all questions advance through the loop together, one batched vLLM call per module per turn. That's what makes 125 questions × 10 turns finish in minutes.
- **Tools:** Base Generator, Python Coder and Wikipedia Search (§E.2). Google Search needs a paid key and Web Search needs OpenAI embeddings, so both are dropped. Wikipedia Search runs over the Search-R1 Wikipedia-2018 dump (E5 + FAISS) inside the container, because the live API rate-limits Modal (HTTP 429 after ~10 requests).
- **Judge:** the paper's analyze-then-judge prompt (§E.3), run by Qwen2.5-7B instead of GPT-4o (no OpenAI key).
- **Flow-GRPO (§3.2):** for each question, run G=8 rollouts. Give every planner turn the trajectory's 0/1 reward, normalize advantages within the group (Eq. 7), and do one policy-gradient step on the LoRA weights plus a KL penalty (β=0.001) to the base model. With one update per batch the PPO ratio is 1, so the clip term drops out. Learning rate, temperature and max turns follow §C.1.
- **Training data:** Search-R1's NQ+HotpotQA training split (paper mixes in DeepMath, but Part 1 only evaluates Bamboogle). Never Bamboogle.
- **Eval:** 125 questions, 3 trials, mean ± std, like the paper.

## Files and owners

| File | What | Owner |
|---|---|---|
| `scripts/xlsx_to_csv.py`, `data/` | Bamboogle CSV from the course workbook | Ritvij ✅ |
| `src/llm.py` | `generate(chats, temperature, max_tokens, lora=None) -> list[str]` on vLLM | Ritvij |
| `src/judge.py` | Paper's judge prompt → True/False per answer | Ritvij |
| `src/eval.py`, `modal_app.py` | Run a method on Bamboogle on a Modal GPU, save `results/*.json` | Ritvij |
| `src/tools.py` | Base Generator, Python Coder, Wikipedia Search, Google Search | **Ghouse** |
| `src/agentflow.py` | `run_agentflow(questions, max_turns, temperature, lora=None)` → answers + per-turn planner (prompt, output) | **Ghouse** |
| `scripts/prepare_train_data.py` | Download and subsample Search-R1 train data → `data/train.jsonl` | **Ghouse** |
| `src/flow_grpo.py` | Rollouts with `run_agentflow`, rewards, LoRA update, save adapter | Ritvij |
| `README.md` results table, demo script | Final numbers and walkthrough order | Both |

**Interface contract:** `agentflow.py` only calls `llm.generate(...)`, and `flow_grpo.py` only calls `run_agentflow(...)`. As long as these signatures hold, we can work in parallel without touching each other's files.

```python
# src/agentflow.py (Ghouse)
def run_agentflow(questions, max_turns=10, temperature=0.7, lora=None):
    """Run the batched planner -> executor -> verifier loop, then the solution generator.

    Only the planner uses `temperature` and `lora`; every other module and tool runs at temperature 0
    on the base model (paper §C.1).
    Returns one dict per question:
        {"answer": str,                                    # solution generator output, scored by judge()
         "turns": [{"prompt": str, "output": str}, ...]}   # each planner call; Flow-GRPO trains on these
    """
```

`src/eval.py` already calls it: `modal run modal_app.py::eval_bamboogle --method agentflow --limit 5 --trials 1`.

## Timeline

- **Thu Nov 20:** baseline row done (Ritvij). Tools and agent loop working on 5 questions (Ghouse).
- **Fri Nov 21:** AgentFlow row, 3 trials (Ghouse runs `eval.py`). Flow-GRPO trainer written (Ritvij). Training data ready (Ghouse).
- **Sat Nov 22:** training run on Modal, then evaluate the trained planner.
- **Sun Nov 23:** results table, README, and a demo rehearsal where each of us can explain every file.

## Workflow

- Work on a branch, keep commits small, and pull before you push.
- Run everything through `modal run modal_app.py::<function>`, so nobody needs a local GPU.

# Part 3 (due Dec 7): weight-space programming

Results and details are in `README.md`. Each simplification compared with the article, in one line:

- **Tasks:** our five week 5/7 Gymnasium tasks instead of the article's MinAtar games; Acrobot-v1 is the sixth task (item 2).
- **PPO baseline:** week 7's code, retrained because week 7 never saved checkpoints (same seeds, so the training curves are identical). Acrobot gets 2000 episodes instead of 100, because with 100 PPO never reaches the goal.
- **Astra:** one API call per task, no tools. The reply is parsed with `ast`, never executed. Only the visible answer is saved, not the hidden reasoning.
- **Trainer (item 3):** one PPO step, Hugging Face `generate()` instead of vLLM, one reply per forward pass, and +1 reward for valid weights so that a group of all-invalid replies still gives a signal.
- **Item 4 (extra credit), WeightCode's SCAN experiment:** our own copy of the paper's network, trained for 60 epochs instead of 800 (CPU), and the paper's published weight program rerun on it with no LLM call. We test on all 7,706 new commands instead of the paper's third of them.
- **Item 5 (slides):** still to do.
