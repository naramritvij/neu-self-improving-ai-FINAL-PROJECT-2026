# neu-self-improving-ai-FINAL-PROJECT-2026

INFO 7375 Final Project - AgentFlow and Flow-GRPO replication using LoRA (Parts 1-2), weight-space programming (Part 3) - By Ritvij Naram and Ghouse Mohiuddin Mohammed

Paper for Parts 1-2: *In-the-Flow Agentic System Optimization for Effective Planning and Tool Use* (AgentFlow, ICLR 2026). Part 3 is [below](#part-3-weight-space-programming).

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

## Part 3: weight-space programming

Article: *Sparks of Weight-Space Programming*. In its experiment 5, the LLM Astra writes the weights of a game-playing policy network from scratch, in one reply, and beats PPO. Part 3 code is in `part3/` and runs on CPU, except the 7B trainer, which runs on one Modal H100.

### Items 1 and 2: Astra vs PPO

Greedy mean return over the same 100 evaluation episodes (higher is better):

| Task | PPO (best of 2 seeds) | Astra (one reply) | Winner |
|---|---|---|---|
| CartPole-v1 | 74.31 | **100.0** (maximum) | Astra |
| FrozenLake-v1 | 0.03 | **0.44** | Astra |
| CliffWalking-v1 | −60.0 | **−13.0** (optimal) | Astra |
| Taxi-v4 | −50.0 | **8.0** | Astra |
| Blackjack-v1 | −0.25 | **−0.08** | Astra |
| Acrobot-v1 (sixth task, item 2) | **−84.71** | −87.37 | PPO |

Results: `results/part3/ppo.json`, `results/part3/astra.json`. Each of Astra's prompts and replies is saved in `results/part3/astra/`, along with the networks it wrote.

- **Setup, as in experiment 5:** Astra (`gpt-6-astra`, used as it is, never trained) gets the game's Gymnasium source code, the code that runs the network, and the network with every weight at 0. It has no tools, gradients or rollouts. It answers with numpy slice assignments such as `W1[0:11, 1] = 1`. These are parsed with Python's `ast` and never executed (`part3/astra.py`).
- **PPO:** the week 7 code with the same seeds (11, 23), network (32-32 Tanh MLP), encoder and episode caps (`part3/train_ppo.py`). Week 7 never saved its weights, so we retrained it. The training curves match week 7 exactly.
- **Item 1: Astra beats PPO on all five tasks.** Wherever a clean plan exists, Astra writes it straight into the weights: the optimal 13-step path on CliffWalking, a shortest-path policy on Taxi. On FrozenLake, 0.44 is as good as the optimal policy, which scores 0.41 on these episodes. PPO, after week 7's 100 training episodes, still times out on CliffWalking and Taxi.
- **Item 2: Astra does not beat PPO on Acrobot-v1.** A good policy there needs swing timing that is hard to plan without playing, like Seaquest and Asterix in the article, where Astra lost to well-trained PPO. Astra writes a one-unit bang-bang controller from the physics in the source. PPO learns from playing (2000 episodes; with week 7's 100 it never reaches the goal) and is better on 68 of the 100 evaluation episodes, worse on 29.
- **How we chose Acrobot:** we ruled out tasks Astra would clearly win. LunarLander's source contains a 254-point controller Astra could copy. MountainCar is solved by a one-line rule. On FrozenLake 8x8, PPO never learned.

### Item 3: a PPO + LoRA trainer for a 7B weight-space programmer

`part3/wsp_ppo.py` trains Qwen2.5-7B-Instruct with PPO on a LoRA adapter. Writing a network from scratch is set up as an RL environment with one step per episode:

```
state  = a task's prompt (exactly Astra's experiment 5 prompt)
action = the model's whole reply: W1[...] = ... assignments applied to the all-zero network
reward = mean return of the written network, standardized among the 4 replies to the same task
         (games score on different scales) + 1 if the weights are valid
```

- **PPO as in RLHF:** each reply token is an action. The reward arrives at the last token, and every token pays a KL penalty (β = 0.01) to the base model (adapter off). A value head on the last hidden state is the critic. Advantages come from GAE (γ = 1, λ = 0.95), followed by 2 epochs of the clipped objective (ε = 0.2), LoRA rank 16, lr 1e-5.
- **One step:** 4 tasks × 4 sampled replies → play each written network → PPO update → save the adapter and value head.
- **Why the +1 for valid weights:** the base model gets the answer format right only about 1 time in 8. When all 4 replies to a task are invalid, they all play the all-zero network and tie, so the returns alone give no learning signal. The first H100 run showed exactly this: a loss of 0.
- **Datasets** (`part3/wsp_tasks.py` writes `data/wsp_train.jsonl` and `data/wsp_eval.jsonl`):
  - **Evaluation:** the six tasks above, so a trained model compares directly with Astra and PPO.
  - **Training:** 65 other Gymnasium settings, each told to the model in the prompt: 40 random FrozenLake maps of 4×4 to 8×8, slippery or not; slippery CliffWalking; rainy or fickle Taxi; the other two Blackjack rule sets; MountainCar with different goal velocities and caps.
  - **Held out:** CartPole and Acrobot never appear in training. The other four evaluation tasks are settings of their games that training never uses.
- **One full step on an H100** (`results/part3/wsp_ppo.jsonl`): 16 replies of about 1,100 tokens each, 12.5% valid, PPO loss −0.042, 266 s.
  - Before and after the step, Qwen2.5-7B writes no valid network for any of the six evaluation tasks. Its mistakes are wrong slice shapes, arithmetic instead of numbers, and replies cut off mid-list.
  - So the trainer has a lot to teach, starting with the format. As the assignment says, open models are weak at weight-space programming.
- **Tested before using the GPU:** `python -m part3.wsp_ppo` runs the whole trainer on CPU with Qwen2.5-0.5B. A step with varied rewards was checked to change both the LoRA weights and the critic.

### Item 4 (extra credit): a WeightCode experiment on CPU

Paper: *WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming* (arXiv 2611.25476). We replicate its SCAN result (Fig. 1b left, Table 2, Sec. A.6) in `part3/weightcode_scan.py`, on CPU and with no LLM call.

- **The task:** SCAN's add-primitive split. A Transformer is trained on every command except the compositions of `jump`, which it only sees alone. It then gets none of the new commands ("jump twice", "jump around left and walk", ...) right.
- **The weight program** is the one the paper's LLM wrote (`centroid_meanrow_floor.py`, published in the paper's code), rewritten here in torch. It changes three rows, with no gradients and no labels:
  1. `jump`'s embedding becomes the centroid of walk/look/run;
  2. a new `I_JUMP` output row becomes the mean of their rows;
  3. that row's bias is placed just below the smallest margin by which the network's own walk/look/run answers win.

  The network already computes the command's structure for a verb, and the new output row names the action at the verb's slots.
- **Our network:** the paper's architecture (encoder-only Transformer, width 128, 4 layers, the same 803,975 weights), trained on CPU for 60 epochs instead of 800 (27 minutes). 1,000 old commands are held out of training to check that they still work. Since we trained it independently, this also tests the paper's claim that a kept program recomputes a working edit on a new network.

Exact match (`results/part3/weightcode_scan.json`):

| | Paper | Ours |
|---|---|---|
| New commands with `jump` (ours: all 7,706), before → after | 0.0% → **99.8%** | 0.0% → **98.6%** |
| Old commands (1,000 held out), after | unchanged | 100% → 100% |
| Weights changed | 257 | 257 |
| Only the embedding change | 0% | 0.0% |
| Only the output row and bias | 26.9% | 22.6% |

As in the paper, neither edit works alone: the new skill needs the embedding moved into the network's existing composition *and* an output row that names the action.

### Run Part 3

```bash
pip install -r requirements.txt           # gymnasium, torch, openai (+ transformers, peft for the smoke test)
python -m part3.train_ppo                 # PPO checkpoints for all six tasks, CPU, about 6 min
python -m part3.astra                     # Astra on all six tasks (needs OPENAI_API_KEY); or name one: Acrobot-v1
python -m part3.wsp_tasks                 # trainer datasets
python -m part3.wsp_ppo                   # trainer smoke test on CPU
python -m modal run modal_app.py::part3   # evaluate Qwen2.5-7B, one PPO step, evaluate again (one H100)
python -m part3.weightcode_scan           # item 4: WeightCode's SCAN experiment, CPU, about 30 min
```

### Differences from the article

| Article (experiment 5) | Ours | Why |
|---|---|---|
| MinAtar Breakout, Seaquest, Asterix | The five week 5/7 Gymnasium tasks + Acrobot | The assignment asks for our week 5/7 tasks |
| PPO trained for 100M and 500M steps | Week 7 PPO (100 episodes, best of 2 seeds); 2000 episodes on Acrobot | The assignment compares with our week 7 checkpoints; Acrobot had none |
| Astra's reasoning shown with each answer | Only Astra's visible answer saved | The API does not return the hidden reasoning |
| (no trainer in the article) | PPO + LoRA on Qwen2.5-7B, one step | Item 3: the trainer must complete one step; Hugging Face `generate()` instead of vLLM keeps it to one model on one GPU |
