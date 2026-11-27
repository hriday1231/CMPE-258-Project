"""Runs the E1 go/no-go gate, removing one component's share of each expert's task vector and scoring the rest."""
import argparse
import json
import os
import random
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_merge import model as hm  # noqa: E402
from hybrid_merge import tasks  # noqa: E402
from hybrid_merge.components import component, sizes  # noqa: E402
from hybrid_merge.evaluate import evaluate  # noqa: E402

TEST_ITEMS = 256
EXPERTS = {"retrieval": "retrieval", "format": "format"}


def attention_sized_ssm(shapes, target, seed):
    # Whole SSM weight tensors in a random order, kept until they hold as many weights as the attention share
    # (within 2 percent), so this removal takes out the same amount as removing attention.
    names = sorted(n for n in shapes if component(n) == "ssm")
    random.Random(seed).shuffle(names)
    chosen, total = [], 0
    for n in names:
        size = shapes[n].numel()
        if total + size <= 1.02 * target:
            chosen.append(n)
            total += size
        if total >= 0.98 * target:
            break
    return chosen, total


@torch.no_grad()
def load(params, base, vector, removed):
    for n, p in params.items():
        p.copy_(base[n] if n in removed else base[n] + vector[n].float())


def gain_lost(full, ablated, base):
    return (full - ablated) / (full - base) if full != base else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding retrieval_s{seed} and format_s{seed} runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/gate")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok, model = hm.load_tokenizer(), hm.load_model()
    params, base = hm.layer_params(model), hm.snapshot(model)
    weights = sizes({n: p.shape for n, p in params.items()})
    items = tasks.make("retrieval", "test", TEST_ITEMS) + tasks.make("format", "test", TEST_ITEMS)
    t0 = time.time()
    result = {"test_items_per_task": TEST_ITEMS, "weights": weights, "base": evaluate(model, tok, items, args.batch),
              "seeds": {}}
    matched = {}
    for seed in args.seeds:
        chosen, total = attention_sized_ssm(params, weights["attention"], seed)
        matched[seed] = {"weights": total, "tensors": chosen}
        part = {c: {n for n in params if component(n) == c} for c in ("attention", "ssm", "mlp", "norm")}
        everything = set(params)
        removals = {"full": set(), "no attention": part["attention"], "no ssm": part["ssm"],
                    "no ssm, attention-sized": set(chosen), "no mlp": part["mlp"],
                    # Keeping one part alone asks whether it's enough by itself, which removal can't show when the
                    # parts can stand in for each other. These rows are a follow-up and don't enter the gate rule.
                    "only attention": everything - part["attention"], "only ssm": everything - part["ssm"],
                    "only mlp": everything - part["mlp"]}
        result["seeds"][seed] = {}
        for expert, run in EXPERTS.items():
            folder = os.path.join(args.runs, f"{run}_s{seed}")
            vector = hm.load_vector(os.path.join(folder, "vector.safetensors"))
            result["seeds"][seed][expert] = {}
            for name, removed in removals.items():
                load(params, base, vector, removed)
                result["seeds"][seed][expert][name] = evaluate(model, tok, items, args.batch)
            dest = os.path.join(args.out, "experts", f"{run}_s{seed}")
            os.makedirs(dest, exist_ok=True)
            for f in ("meta.json", "train_log.csv"):
                shutil.copy(os.path.join(folder, f), dest)
            del vector
        s, b = result["seeds"][seed], result["base"]
        lost = {e: {c: gain_lost(s[e]["full"][e], s[e][c][e], b[e]) for c in s[e] if c != "full"} for e in EXPERTS}
        result["seeds"][seed]["gain_lost"] = lost
        result["seeds"][seed]["passes"] = bool(lost["retrieval"]["no attention"] > lost["retrieval"]["no ssm"]
                                               and lost["format"]["no ssm"] > lost["format"]["no attention"])
        print(json.dumps({"seed": seed, "gain_lost": lost, "passes": result["seeds"][seed]["passes"]}), flush=True)
    result["passes_on_every_seed"] = all(result["seeds"][s]["passes"] for s in args.seeds)
    result["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.out, "attention_sized_ssm.json"), "w") as f:
        json.dump(matched, f, indent=2)


if __name__ == "__main__":
    main()
