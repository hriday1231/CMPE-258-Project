"""Fine-tunes one expert from Falcon-H1-0.5B-Base and saves its task vector (fine-tuned minus base weights)."""
import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time

import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_merge import model as hm  # noqa: E402
from hybrid_merge import tasks  # noqa: E402
from hybrid_merge.evaluate import evaluate  # noqa: E402

VAL_ITEMS = 64


def encode(tok, item):
    prompt = tok(item.prompt).input_ids
    target = tok(" " + item.target).input_ids + [tok.eos_token_id]
    return prompt + target, [-100] * len(prompt) + target


def batches(tok, items, batch_size, rng):
    # Retrieval prompts are about 1,070 tokens and format prompts about 70, so each batch holds one task only.
    by_task = {}
    for item in items:
        by_task.setdefault(item.task, []).append(encode(tok, item))
    out = []
    for seqs in by_task.values():
        rng.shuffle(seqs)
        out += [seqs[i:i + batch_size] for i in range(0, len(seqs), batch_size)]
    rng.shuffle(out)
    return out


def collate(batch, pad_id, device):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, (x, y) in enumerate(batch):
        ids[row, :len(x)], labels[row, :len(y)], mask[row, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids.to(device), labels.to(device), mask.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["retrieval", "format", "both"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="run folder for the task vector and logs")
    ap.add_argument("--n-train", type=int, default=1000, help="training items per task")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early, for a quick check of the pipeline")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tok = hm.load_tokenizer()
    # Training keeps float32 weights because a bfloat16 weight near 0.02 moves in steps of about 1e-4, which is
    # larger than one update at this learning rate, so most updates would round away.
    model = hm.load_model(dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    base = hm.snapshot(model)
    # Embeddings, lm_head and the final norm stay frozen, so the task vector lives entirely in the 36 layers.
    trainable = hm.layer_params(model)
    for name, p in model.named_parameters():
        p.requires_grad = name in trainable

    items = tasks.make(args.task, "train", args.n_train, args.seed)
    epochs = [batches(tok, items, args.batch, rng) for _ in range(args.epochs)]
    total = sum(len(e) for e in epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, total // 20)
    opt = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0)
    cosine = lambda s: 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup)))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else cosine(s))

    meta = {"command": " ".join(sys.argv), "args": vars(args), "model": hm.MODEL,
            "revision": hm.REVISION, "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
            "train_items": len(items), "trainable_parameters": sum(p.numel() for p in trainable.values()),
            "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    log = open(os.path.join(args.out, "train_log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "loss", "lr", "seconds"])
    model.train()
    step, tokens, recent, t0 = 0, 0, [], time.time()
    for epoch in epochs:
        for batch in epoch:
            ids, labels, mask = collate(batch, tok.pad_token_id, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            opt.step()
            sched.step()
            step, tokens = step + 1, tokens + int(mask.sum())
            recent = (recent + [loss.item()])[-20:]
            if step % 10 == 0 or step == total:
                writer.writerow([step, f"{sum(recent) / len(recent):.4f}", f"{sched.get_last_lr()[0]:.2e}",
                                 f"{time.time() - t0:.0f}"])
                log.flush()
            if step >= total:
                break
        if step >= total:
            break
    log.close()
    train_seconds = time.time() - t0

    with torch.no_grad():
        vector = {n: p.detach().float() - base[n] for n, p in trainable.items()}
    hm.save_vector(vector, os.path.join(args.out, "vector.safetensors"))
    # Score the expert the way every later step sees it, as base plus task vector in bfloat16.
    model = model.to(torch.bfloat16)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    val = {t: evaluate(model, tok, tasks.make(t, "val", VAL_ITEMS))[t] for t in ("retrieval", "format")}
    meta.update({"end": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": step, "train_tokens": tokens,
                 "final_loss": round(sum(recent) / len(recent), 4), "train_minutes": round(train_seconds / 60, 2),
                 "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "val_accuracy": val, "vector_norm": float(sum(v.pow(2).sum() for v in vector.values()) ** 0.5)})
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: meta[k] for k in ("steps", "train_minutes", "final_loss", "val_accuracy")}))


if __name__ == "__main__":
    main()
