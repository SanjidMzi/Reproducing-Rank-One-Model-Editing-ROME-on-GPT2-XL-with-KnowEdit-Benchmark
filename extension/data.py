"""Load the three KnowEdit datasets in one common format (read-only)."""
import json
import random
from collections import defaultdict
from pathlib import Path

FILES = {
    "wcf": "wiki_counterfact/test_cf.json",
    "recent": "wiki_recent/recent_test.json",
    "wikibio": "WikiBio/wikibio-test-all.json",
}


def variants(x):
    """Flatten nested accepted answers into a de-duplicated list of strings."""
    if isinstance(x, str):
        return [x.strip()] if x.strip() else []
    out = []
    for y in x or []:
        for v in variants(y):
            if v not in out:
                out.append(v)
    return out


def qa(items):
    out = [{"prompt": i["prompt"], "answers": variants(i["ground_truth"])} for i in items or []]
    return [x for x in out if x["answers"]]


def load_cf(root, limit):
    """CounterFact (ROME's file) in the same format, for token-accuracy scoring.
    Paraphrase: both paraphrase prompts. Others: the neighborhood prompts, whose
    correct answer is the edit's true answer."""
    out = []
    for r in json.load(open(Path(root) / "counterfact.json"))[:limit]:
        rw = r["requested_rewrite"]
        new, true = rw["target_new"]["str"], rw["target_true"]["str"]
        out.append({
            "case_id": r["case_id"], "subject": rw["subject"], "template": rw["prompt"],
            "prompt": rw["prompt"].format(rw["subject"]), "target": new.strip(), "old": [true],
            "rephrase": r["paraphrase_prompts"], "duplicate": False,
            "others": [{"prompt": q, "answers": [true]} for q in r["neighborhood_prompts"]],
            "aliases": [], "reverse": [], "leak": [],
        })
    return out


def load(name, root, tok, n_leak=10, seed=0):
    if name == "cf":
        return load_cf(root, 7500)
    raw = json.load(open(Path(root) / FILES[name]))
    records, seen = [], set()
    for i, r in enumerate(raw):
        bio = name == "wikibio"
        subject = r["concept"] if bio else r["subject"]
        prompt = r["text"] if bio else r["prompt"]
        target = r["labels"] if bio else r["target_new"]
        assert "{" not in prompt and "}" not in prompt and subject in prompt
        pre, suf = prompt.split(subject, 1)  # first mention only
        port, loc = r.get("portability") or {}, r.get("locality") or {}
        rec = {
            "case_id": i,
            "subject": subject,
            "template": pre + "{}" + suf,
            "prompt": prompt,
            "target": target.strip(),
            "old": variants(r.get("ground_truth")),
            "rephrase": r.get("rephrase"),
            "duplicate": (subject, prompt) in seen,
            "others": qa(loc.get("Relation_Specificity")),
            "aliases": [],
            "reverse": [],
            "leak": [],
        }
        seen.add((subject, prompt))
        if name == "wcf":
            last = tok(" " + subject)["input_ids"][-1]
            for a in qa(port.get("Subject_Aliasing")):
                p = a["prompt"]
                if not (p.startswith(pre) and p.endswith(suf)):
                    continue
                alias = p[len(pre) : len(p) - len(suf)]
                ids = tok(" " + alias.strip())["input_ids"]
                # "extends": the alias contains the full name and ends with it
                a.update(alias=alias, same_last_token=ids[-1] == last,
                         extends=alias != subject and alias.endswith(subject))
                rec["aliases"].append(a)
            rec["reverse"] = [
                x for x in qa(port.get("Logical_Generalization"))
                if rec["target"] in x["prompt"] and subject not in x["prompt"]
                and subject in x["answers"]
            ]
        records.append(rec)
    if name == "recent":
        pool = defaultdict(dict)
        for r in records:
            pool[r["template"]].setdefault(r["subject"], set()).add(r["target"])
        rng = random.Random(seed)
        for r in records:
            # other subjects whose own answer is not the edited answer
            c = sorted(s for s, t in pool[r["template"]].items()
                       if s != r["subject"] and r["target"] not in t)
            pick = rng.sample(c, min(n_leak, len(c)))
            r["leak"] = [{"prompt": r["template"].replace("{}", s), "answers": [r["target"]]} for s in pick]
    return records
