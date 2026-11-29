# neu-self-improving-ai-FINAL-PROJECT-2026

INFO 7375 Final Project - AgentFlow and Flow-GRPO replication using LoRA - By Ritvij Naram and Ghouse Mohiuddin Mohammed

Paper: *In-the-Flow Agentic System Optimization for Effective Planning and Tool Use* (AgentFlow, ICLR 2026).

Every model, module, tool and the judge is Qwen2.5-7B-Instruct. Answers are judged with the paper's prompt (§E.3) by Qwen2.5-7B-Instruct instead of GPT-4o. All numbers are accuracy (%), mean ± std over 3 trials.

## Part 1: Bamboogle (Table 1 rows)

125 questions.

| Method | Paper | Ours | Results file |
|---|---|---|---|
| Qwen-2.5-7B-Instruct | 12.0 | 14.9 ± 0.8 | `results/direct.json` |
| AgentFlow | 58.4 | 40.5 ± 2.6 | `results/agentflow.json` |
| AgentFlow w/ Flow-GRPO (LoRA) | 69.6 | 43.5 ± 2.1 | `results/agentflow_flow_grpo.json` |

The Flow-GRPO planner was trained on 2,000 NQ + HotpotQA questions from Search-R1 (`data/train.jsonl`). Bamboogle is never used for training. Training log: `results/training_log.jsonl`.

- **Tools help a lot:** the same 7B model goes from 14.9 answering directly to 40.5 inside the AgentFlow loop.
- **Flow-GRPO helps:** 15 training steps on the planner's LoRA adapter raise accuracy to 43.5 (+3.0). The trained planner gets 53 questions right in at least 2 of 3 trials, against 48 before training.
- **The gap to the paper is mostly setup:**
  - our Wikipedia tool uses the 2018 Wikipedia dump instead of live Wikipedia;
  - we have no Google Search tool (it needs a paid key);
  - we trained on 240 questions (15 steps × 16 questions × 8 rollouts), against 5 epochs over a much larger set in the paper.

## Part 2: a new dataset, WebInstruct-verified

**Dataset:** [WebInstruct-verified](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified) (TIGER-Lab, 2025; *General-Reasoner*, arXiv 2505.14652).
- Verifiable reasoning questions from university and high-school courses: mathematics, physics, business, chemistry, finance, economics.
- Official splits: 229k train / 1,000 test. Not used by the AgentFlow paper.
- `scripts/prepare_webinstruct.py` keeps a fixed random sample (seed 0) of rows that have an answer: 2,000 train questions (`data/webinstruct_train.jsonl`) and 200 test questions (`data/webinstruct_eval.jsonl`).

**Training:** a new Flow-GRPO checkpoint on the WebInstruct train sample. Same recipe as Part 1: 15 steps × 16 questions × 8 rollouts, LoRA rank 16. Training log: `results/webinstruct/training_log.jsonl`.

**Evaluation** on the 200 WebInstruct test questions:

| # | Method | Accuracy | Results file |
|---|---|---|---|
| 1 | Qwen-2.5-7B-Instruct | 19.5 ± 1.5 | `results/webinstruct/direct.json` |
| 2 | AgentFlow without Flow-GRPO | 38.8 ± 0.6 | `results/webinstruct/agentflow.json` |
| 3 | AgentFlow w/ Flow-GRPO checkpoint from Part 1 (trained on NQ + HotpotQA) | 40.8 ± 1.0 | `results/webinstruct/agentflow_flow_grpo_part1.json` |
| 4 | AgentFlow w/ Flow-GRPO checkpoint from Part 2 (trained on WebInstruct) | 40.8 ± 1.5 | `results/webinstruct/agentflow_flow_grpo_part2.json` |

What it shows:
- **The agent system doubles accuracy** on this new task: 19.5 to 38.8.
- **Flow-GRPO generalises:**
  - The Part 1 planner was trained only on Wikipedia question answering, yet it improves AgentFlow on STEM reasoning by +2.0 (row 3 vs row 2).
  - Training on the new task's own data gives the same mean (row 4 = row 3), with slightly more questions solved consistently: 82 questions right in at least 2 of 3 trials, against 79 for row 3 and 78 for row 2.
  - Rows 3 and 4 show no real difference. As the assignment notes, that means Flow-GRPO's improvement to the planner transfers to a new reasoning task rather than being specific to its training data.
- **Caveat:** the differences between rows 2-4 (+2 points) are about the size of the trial-to-trial spread (std up to 1.5), so with 200 questions they are a consistent trend rather than a large effect.

## How it works

- **AgentFlow loop** (`src/agentflow.py`, paper §3.1, prompts from §E.1). For each question:
  1. The planner analyses the question.
  2. Each turn: the **planner** picks a tool and a sub-goal; the **executor** writes the tool call; the tool runs; the **verifier** decides STOP or CONTINUE.
  3. After at most 10 turns (3 during training), the **solution generator** writes the final answer from the memory of all turns.
  4. All questions move through the loop together, so each module is one batched vLLM call per turn.
- **Tools** (`src/tools.py`, §E.2):
  - **Base Generator:** answers with the LLM directly.
  - **Python Coder:** writes and runs a short program.
  - **Wikipedia Search:** retrieves the top 5 passages from the Wikipedia-2018 dump that Search-R1 uses (21M passages, E5 embeddings, FAISS), then the LLM extracts the answer from them.
  - **Why the Wikipedia dump instead of live Wikipedia:** the live API returns HTTP 429 (too many requests) to Modal's servers after about 10 requests.
- **Flow-GRPO** (`src/flow_grpo.py`, §3.2). Each step:
  1. Run 16 training questions × 8 rollouts with the current adapter.
  2. Reward each final answer 1 or 0 with the judge.
  3. Normalise rewards within each question's 8 rollouts (Eq. 7), and give every planner turn of a rollout that rollout's advantage. This is how one final reward trains every turn.
  4. Take one gradient step on the LoRA weights (rank 16) with a KL penalty to the base model (β = 0.001). Because there is one update per batch, the PPO ratio is 1 and clipping has no effect.
  - Only the planner is trained; every other module stays frozen.
- **Evaluation** (`src/eval.py`, `src/judge.py`): every question, 3 trials, mean ± std, judged with the paper's analyse-then-judge prompt.

## Run

```bash
pip install -r requirements.txt
python -m modal setup
python scripts/prepare_train_data.py      # Part 1 training data (NQ + HotpotQA)
python scripts/prepare_webinstruct.py     # Part 2 train / eval samples
python -m modal run modal_app.py::eval_bamboogle --method direct   # Part 1, row 1
python -m modal run modal_app.py::part1                            # Part 1, rows 2 and 3
python -m modal run modal_app.py::part2                            # Part 2, all four rows
```

`part1` and `part2` each use two H100s in parallel:
- **GPU 1** trains a new planner adapter, then evaluates it.
- **GPU 2** evaluates the baselines (for Part 2: Qwen direct, AgentFlow, and AgentFlow with the Part 1 adapter).

The Wikipedia index is on the Modal volume `info7375-ghouse-retrieval`. Adapters are saved to `agentflow-team-ckpt` after every training step: Part 1 at `/root/ckpt/grpo4/step_15`, Part 2 at `/root/ckpt/webinstruct1/step_15`.

## Differences from the paper

| Paper | Ours | Why |
|---|---|---|
| Full fine-tuning of the planner | LoRA, rank 16, lr 1e-5 | Assignment requires LoRA; LoRA needs a larger learning rate than the paper's 1e-6 |
| Google, Web, Wikipedia search, Python, Base Generator | Wikipedia (2018 dump), Python, Base Generator | Google needs a paid key; Web Search needs OpenAI embeddings; live Wikipedia rate-limits Modal |
| GPT-4o judge | Qwen2.5-7B-Instruct judge, same prompt | No OpenAI key; the 7B judge is slightly lenient (see `ROADMAP.md`) |
| Batch 32 questions × 8 rollouts, 5 epochs | 16 × 8, 15 steps | Time and budget |
| Training mix of search and math (DeepMath) | Part 1: NQ + HotpotQA; Part 2: WebInstruct-verified | Each part trains on the data the assignment asks for |
