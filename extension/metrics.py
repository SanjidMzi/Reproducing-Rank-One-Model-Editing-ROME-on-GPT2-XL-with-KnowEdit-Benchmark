"""Teacher-forced scoring. `em` = every answer token is the top prediction,
which is equivalent to greedy decoding producing the answer."""
import torch


def score_pairs(model, tok, pairs, batch_size=64):
    enc = []
    for p, a in pairs:
        pi, ai = tok(p.rstrip())["input_ids"], tok(" " + a.strip())["input_ids"]
        enc.append((pi, ai))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
    out = [None] * len(enc)
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        seqs = [enc[i][0] + enc[i][1] for i in idx]
        m = max(map(len, seqs))
        ids = torch.tensor([s + [tok.eos_token_id] * (m - len(s)) for s in seqs]).cuda()
        mask = torch.tensor([[1] * len(s) + [0] * (m - len(s)) for s in seqs]).cuda()
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
        for row, i in enumerate(idx):
            pl, ai = len(enc[i][0]), enc[i][1]
            lg = logits[row, pl - 1 : pl - 1 + len(ai)].float()
            t = torch.tensor(ai).cuda()
            pred = lg.argmax(-1)
            nll = -torch.log_softmax(lg, -1).gather(1, t[:, None]).mean().item()
            ok = pred == t
            out[i] = {"em": bool(ok.all()), "acc": ok.float().mean().item(),
                      "nll": nll, "pred": pred.tolist()}
    return out


def score_items(model, tok, items):
    """items: [{prompt, answers}]; best over the accepted answers."""
    flat = [(it["prompt"], a) for it in items for a in it["answers"]]
    s, k, out = score_pairs(model, tok, flat), 0, []
    for it in items:
        c = s[k : k + len(it["answers"])]
        k += len(it["answers"])
        out.append({"em": any(x["em"] for x in c), "acc": max(x["acc"] for x in c),
                    "nll": min(x["nll"] for x in c), "pred": c[0]["pred"]})
    return out


def evaluate(model, tok, rec):
    one = lambda p, a: [{"prompt": p, "answers": a}]
    groups = {"rewrite": one(rec["prompt"], [rec["target"]])}
    if rec["rephrase"]:
        reph = rec["rephrase"] if isinstance(rec["rephrase"], list) else [rec["rephrase"]]
        groups["paraphrase"] = [x for q in reph for x in one(q, [rec["target"]])]
    if rec["old"]:
        groups["rewrite_old"] = one(rec["prompt"], rec["old"][:1])
        if rec["rephrase"]:
            groups["paraphrase_old"] = [x for q in reph for x in one(q, rec["old"][:1])]
    for k in ("aliases", "reverse", "others", "leak"):
        if rec[k]:
            groups[k] = rec[k]
    flat = [x for v in groups.values() for x in v]
    s, k, out = score_items(model, tok, flat), 0, {}
    for g, v in groups.items():
        out[g] = s[k : k + len(v)]
        k += len(v)
    return out
