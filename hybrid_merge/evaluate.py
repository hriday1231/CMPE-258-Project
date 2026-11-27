"""Generates answers and scores them, retrieval by the digits in the answer and format by an exact match."""
import re
from collections import defaultdict

import torch


@torch.no_grad()
def answers(model, tok, items, batch_size=16, max_new_tokens=16):
    model.eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i].prompt))
    out = [None] * len(items)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([items[i].prompt for i in idx], return_tensors="pt", padding=True, padding_side="left")
        enc = enc.to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(row, skip_special_tokens=True).strip().split("\n")[0].strip()
    return out


def correct(item, answer):
    # Retrieval asks only whether the model found the right code, so a code wrapped in another format still counts.
    if item.task == "retrieval":
        return re.sub(r"\D", "", answer)[:6] == item.code
    return answer == item.target


def score(items, outputs):
    hits = defaultdict(list)
    for item, answer in zip(items, outputs):
        ok = correct(item, answer)
        hits[item.task].append(ok)
        if item.form:
            hits[f"{item.task} {item.form}"].append(ok)
        if item.task == "combined":
            # Splits a combined miss into a lookup failure or a format failure.
            hits["combined right code"].append(re.sub(r"\D", "", answer)[:6] == item.code)
    result = {k: sum(v) / len(v) for k, v in hits.items()}
    result["examples"] = {t: [{"target": i.target, "answer": a} for i, a in zip(items, outputs) if i.task == t][:3]
                          for t in sorted({i.task for i in items})}
    return result


def evaluate(model, tok, items, batch_size=16):
    return score(items, answers(model, tok, items, batch_size))
