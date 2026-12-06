"""Summary tables. Each metric is averaged within a record, then over records;
n is the number of records that have that metric."""
import argparse
import json
from pathlib import Path

import numpy as np


def rows(d, dedup):
    rs = [json.load(open(p)) for p in sorted(Path(d).glob("case_*.json"))]
    bad = [r["case_id"] for r in rs if "error" in r]
    return [r for r in rs if "error" not in r and not (dedup and r["duplicate"])], bad


def add(T, name, vals):
    vals = [v for v in vals if v is not None]
    if vals:
        T[name] = (round(100 * float(np.mean(vals)), 2), len(vals))


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def table(rs):
    T = {}
    for ph in ("pre", "post"):
        for g in ("rewrite", "paraphrase", "reverse", "others"):
            for m in ("em", "acc"):
                add(T, f"{ph} {g} {m}", [mean(x[m] for x in r[ph].get(g, [])) for r in rs])
        for g in ("rewrite", "paraphrase"):  # CounterFact-style new vs old
            add(T, f"{ph} {g} new>old", [float(r[ph][g][0]["nll"] < r[ph][g + "_old"][0]["nll"])
                                        for r in rs if g + "_old" in r[ph]])
        for nm, f in (("all", lambda a: True), ("extends name", lambda a: a["extends"]),
                      ("same last token", lambda a: a["same_last_token"]),
                      ("different last token", lambda a: not a["same_last_token"])):
            for m in ("em", "acc"):
                add(T, f"{ph} alias [{nm}] {m}",
                    [mean(x[m] for x, a in zip(r[ph].get("aliases", []), r["alias_info"]) if f(a)) for r in rs])
        fl = [r[ph]["fluency"] for r in rs if "fluency" in r[ph]]
        if fl:
            T[f"{ph} fluency"] = (round(100 * float(np.mean(fl)), 2), len(fl))
    add(T, "others: prediction tokens unchanged", [mean(
        np.mean(np.array(a["pred"]) == np.array(b["pred"]))
        for a, b in zip(r["pre"].get("others", []), r["post"].get("others", []))) for r in rs])
    add(T, "others: kept, among correct before", [mean(
        float(b["em"]) for a, b in zip(r["pre"].get("others", []), r["post"].get("others", [])) if a["em"]) for r in rs])
    add(T, "leak: answer changed to new fact", [mean(
        float(b["em"] and not a["em"])
        for a, b in zip(r["pre"].get("leak", []), r["post"].get("leak", []))) for r in rs])
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    for d in ap.parse_args().dirs:
        for dedup in (False, True):
            rs, bad = rows(d, dedup)
            if not rs:
                continue
            groups = {"all": rs}
            if "leak" in rs[0]["post"]:
                groups["known before edit"] = [r for r in rs if r["pre"]["rewrite"][0]["em"]]
                groups["unknown before edit"] = [r for r in rs if not r["pre"]["rewrite"][0]["em"]]
            for g, x in groups.items():
                print(f"\n## {d} | {g} | {'deduplicated' if dedup else 'full'} | n={len(x)} failed={len(bad)}")
                for k, (v, n) in table(x).items():
                    print(f"{k:45s} {v:8.2f}  (n={n})")


if __name__ == "__main__":
    main()
