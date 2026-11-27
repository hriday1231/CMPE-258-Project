"""Runs the E2 merge comparison, tuning each merge method on validation and scoring its best setting on test."""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_merge import model as hm  # noqa: E402
from hybrid_merge import tasks  # noqa: E402
from hybrid_merge.evaluate import evaluate  # noqa: E402
from hybrid_merge.merge import Global, apply, methods  # noqa: E402

VAL_ITEMS = {"retrieval": 16, "format": 16, "combined": 64}
TEST_ITEMS = 256


def score(s):
    # Retrieval and format alone stay near 100 percent for most settings, so the combined items, which need both
    # skills in one answer, decide most of the ranking.
    return (s["retrieval"] + s["format"] + s["combined"]) / 3


def save(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def copy_logs(folder, dest):
    os.makedirs(dest, exist_ok=True)
    for f in ("meta.json", "train_log.csv"):
        shutil.copy(os.path.join(folder, f), dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding retrieval_s{seed}, format_s{seed}, both_s{seed}")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=None, help="default: all six")
    ap.add_argument("--out", default="results/merge")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    chosen = {k: v for k, v in methods().items() if args.methods is None or k in args.methods}
    tok, model = hm.load_tokenizer(), hm.load_model()
    params, base = hm.layer_params(model), hm.snapshot(model)
    val = [i for t, n in VAL_ITEMS.items() for i in tasks.make(t, "val", n)]
    test = [i for t in VAL_ITEMS for i in tasks.make(t, "test", TEST_ITEMS)]
    ref_path = os.path.join(args.out, "references.json")
    refs = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
    if "base" not in refs:
        refs["base"] = evaluate(model, tok, test, args.batch)
        save(ref_path, refs)

    for seed in args.seeds:
        key = str(seed)
        vectors = []
        for run in ("retrieval", "format"):
            folder = os.path.join(args.runs, f"{run}_s{seed}")
            vectors.append(hm.load_vector(os.path.join(folder, "vector.safetensors")))
            copy_logs(folder, os.path.join(args.out, "experts", f"{run}_s{seed}"))
        if key not in refs:
            refs[key] = {}
            # One expert alone is a merge of one task vector at coefficient 1.
            for name, vec in (("retrieval expert", vectors[0]), ("format expert", vectors[1])):
                apply(params, base, [vec], Global(), (1.0,))
                refs[key][name] = evaluate(model, tok, test, args.batch)
            joint = os.path.join(args.runs, f"both_s{seed}")
            if os.path.exists(os.path.join(joint, "vector.safetensors")):
                apply(params, base, [hm.load_vector(os.path.join(joint, "vector.safetensors"))], Global(), (1.0,))
                refs[key]["joint training"] = evaluate(model, tok, test, args.batch)
                copy_logs(joint, os.path.join(args.out, "experts", f"both_s{seed}"))
            save(ref_path, refs)

        for name, method in chosen.items():
            path = os.path.join(args.out, f"{name}.json")
            record = json.load(open(path)) if os.path.exists(path) else {"method": name, "k": method.k, "seeds": {}}
            if key in record["seeds"]:
                continue
            t0, search = time.time(), []
            for scalars in method.settings():
                apply(params, base, vectors, method, scalars)
                s = evaluate(model, tok, val, args.batch)
                search.append({"scalars": list(scalars), "retrieval": s["retrieval"], "format": s["format"],
                               "combined": s["combined"], "score": score(s)})
            best = max(search, key=lambda r: r["score"])
            apply(params, base, vectors, method, best["scalars"])
            t = evaluate(model, tok, test, args.batch)
            record["settings"] = len(search)
            record["seeds"][key] = {"best": best, "test": {**t, "score": score(t)}, "search": search,
                                    "minutes": round((time.time() - t0) / 60, 1)}
            save(path, record)
            print(json.dumps({"seed": seed, "method": name, "best": best["scalars"],
                              "test_score": record["seeds"][key]["test"]["score"]}), flush=True)
        del vectors


if __name__ == "__main__":
    main()
