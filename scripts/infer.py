"""Merges one seed's two experts with a chosen rule and scalars, then answers test items or a prompt you give it."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_merge import model as hm  # noqa: E402
from hybrid_merge import tasks  # noqa: E402
from hybrid_merge.evaluate import answers, correct  # noqa: E402
from hybrid_merge.merge import apply, methods  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding retrieval_s{seed} and format_s{seed}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="component2", choices=sorted(methods()))
    ap.add_argument("--scalars", type=float, nargs="+", required=True,
                    help="one value per free scalar, in the order the method lists them (TIES: density, then scale)")
    ap.add_argument("--task", default="combined", choices=["retrieval", "format", "combined"])
    ap.add_argument("--n", type=int, default=8, help="number of test items to answer")
    ap.add_argument("--prompt", default=None, help="a prompt to answer, which skips the test items")
    args = ap.parse_args()

    method = methods()[args.method]
    if len(args.scalars) != method.k:
        ap.error(f"{args.method} takes {method.k} scalars")
    tok, model = hm.load_tokenizer(), hm.load_model()
    params, base = hm.layer_params(model), hm.snapshot(model)
    vectors = [hm.load_vector(os.path.join(args.runs, f"{run}_s{args.seed}", "vector.safetensors"))
               for run in ("retrieval", "format")]
    apply(params, base, vectors, method, args.scalars)

    if args.prompt:
        print(answers(model, tok, [tasks.Item("custom", args.prompt, "", "")])[0])
        return
    items = tasks.make(args.task, "test", args.n)
    hits = 0
    for item, answer in zip(items, answers(model, tok, items)):
        ok = correct(item, answer)
        hits += ok
        print(f"{item.form or args.task:>9}  target {item.target:<14} answer {answer:<40} {'right' if ok else 'wrong'}")
    print(f"{hits} of {len(items)} right with {args.method} at {args.scalars}")


if __name__ == "__main__":
    main()
