"""Modal entry points. Each part uses two H100s in parallel: one trains Flow-GRPO and then evaluates the
trained planner, the other evaluates the baselines.
    modal run modal_app.py::eval_bamboogle --method direct              # Part 1, row 1
    modal run modal_app.py::part1                                       # Part 1, rows 2 and 3 (Bamboogle)
    modal run modal_app.py::part2                                       # Part 2, all four rows (WebInstruct-verified)
    modal run modal_app.py::part3                                       # Part 3 item 3: one PPO step of the WSP trainer
"""
import json
import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "peft==0.17.1", "faiss-cpu==1.10.0")  # vLLM 0.11 breaks on transformers 5.x
    .pip_install("gymnasium==1.4.0")  # Part 3: the games the written networks play
    .add_local_dir("data", "/root/data")
    .add_local_python_source("src", "part3")
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)  # keeps the 15 GB model download between runs
ckpt = modal.Volume.from_name("agentflow-team-ckpt", create_if_missing=True)  # trained planner adapters
wiki = modal.Volume.from_name("info7375-ghouse-retrieval", version=2)  # Wikipedia-2018 passages + E5 FAISS index
volumes = {"/root/.cache/huggingface": hf_cache, "/root/ckpt": ckpt, "/retrieval": wiki}
GPU_JOB = dict(gpu="H100", volumes=volumes, cpu=16, memory=112 * 1024, max_containers=1)  # 112 GiB RAM holds the 65 GB index
PART1_ADAPTER = "/root/ckpt/grpo4/step_15"  # planner trained on NQ + HotpotQA in Part 1
app = modal.App("agentflow-final-project", image=image)


@app.function(timeout=6 * 3600, **GPU_JOB)
def run_evals(jobs, dataset):
    """Several evaluations in one container, sharing one loaded model. jobs: list of (method, lora)."""
    from src.eval import evaluate

    return [evaluate(method, 3, None, lora, dataset) for method, lora in jobs]


@app.function(timeout=8 * 3600, **GPU_JOB)
def run_train(steps, run, data, dataset):
    """Train the planner adapter on `data`, then evaluate the trained planner on `dataset`."""
    from src.eval import evaluate
    from src.flow_grpo import train

    out = f"/root/ckpt/{run}"
    os.makedirs(out, exist_ok=True)

    def log(row):  # print progress and keep it on the volume with the adapters
        print(json.dumps(row), flush=True)
        with open(f"{out}/log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        ckpt.commit()

    result = evaluate("agentflow", 3, None, train(steps, out, log, data), dataset)
    with open(f"{out}/results.json", "w") as f:  # kept on the volume in case the local client disconnects
        json.dump(result, f)
    ckpt.commit()
    return result


def save(name, summary, records):
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(name), exist_ok=True)
    with open(name, "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary, records=records), f, indent=2, ensure_ascii=False)
    print(f"saved {name}")


def experiment(dataset, data, steps, run, baselines, trained_name):
    """GPU 1 trains and evaluates the new adapter while GPU 2 evaluates the baselines {file name: (method, lora)}."""
    trained = run_train.spawn(steps, run, data, dataset)
    for name, result in zip(baselines, run_evals.remote(list(baselines.values()), dataset)):
        save(name, *result)
    save(trained_name, *trained.get())


@app.local_entrypoint()
def eval_bamboogle(method: str = "direct", lora: str = ""):
    [result] = run_evals.remote([(method, lora or None)], "bamboogle")
    save(f"results/{method}{'_lora' if lora else ''}.json", *result)


@app.local_entrypoint()
def part1(steps: int = 15, run: str = "grpo4"):
    experiment("bamboogle", "train.jsonl", steps, run, {"results/agentflow.json": ("agentflow", None)},
               "results/agentflow_flow_grpo.json")


@app.local_entrypoint()
def part2(steps: int = 15, run: str = "webinstruct1"):
    experiment("webinstruct", "webinstruct_train.jsonl", steps, run,
               {"results/webinstruct/direct.json": ("direct", None),
                "results/webinstruct/agentflow.json": ("agentflow", None),
                "results/webinstruct/agentflow_flow_grpo_part1.json": ("agentflow", PART1_ADAPTER)},
               "results/webinstruct/agentflow_flow_grpo_part2.json")


@app.function(timeout=2 * 3600, **GPU_JOB)
def run_wsp(steps):
    """Part 3 item 3: evaluate Qwen2.5-7B on the six tasks, run `steps` PPO steps, evaluate again."""
    from part3.wsp_ppo import train

    rows = []

    def log(row):
        print(json.dumps(row)[:2000], flush=True)
        rows.append(row)

    train(steps, "/root/ckpt/wsp", log=log)  # adapter and value head of every step stay on the volume
    ckpt.commit()
    return rows


@app.local_entrypoint()
def part3(steps: int = 1):
    rows = run_wsp.remote(steps)
    with open("results/part3/wsp_ppo.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print("saved results/part3/wsp_ppo.jsonl")
