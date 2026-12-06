"""Prior accuracy, WikiBio intervals and leak counts. Run from the run folder."""
import glob, json
import numpy as np
load = lambda d: [json.load(open(p)) for p in sorted(glob.glob(d + "/case_*.json"))]
rng = np.random.default_rng(0)
def ci(v):
    v = np.array(v); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return f"{v.mean():.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}]"
for n in ("counterfact", "zsre"):
    r = json.load(open(f"results/ext_full/prior/{n}.json"))
    print("prior", n, len(r), "em %.2f acc %.2f" % (100*np.mean([x["em"] for x in r]), 100*np.mean([x["acc"] for x in r])),
          "first predicted token is newline:", sum(x["pred"][0] == 198 for x in r))
r = load("results/ext_full/recent")
print("prior recent em", sum(x["pre"]["rewrite"][0]["em"] for x in r), len(r))
L = [(a, b) for x in r for a, b in zip(x["pre"].get("leak", []), x["post"].get("leak", []))]
print("leak prompts", len(L), "changed", sum(b["em"] and not a["em"] for a, b in L))
r = load("results/ext_full/wcf")
print("prior wcf old answer em", sum(x["pre"]["rewrite_old"][0]["em"] for x in r), len(r))
for d in ("wcf", "recent"):
    O = [(a, b) for x in load("results/ext_full/" + d) for a, b in zip(x["pre"].get("others", []), x["post"].get("others", []))]
    print(d, "others prompts", len(O), "correct->wrong", sum(a["em"] and not b["em"] for a, b in O), "wrong->correct", sum(b["em"] and not a["em"] for a, b in O))
P = ("subject_first", "subject_last", "subject_first_after_last", "last"); X = {}
for p in P:
    X[p] = np.array([100*x["post"]["rewrite"][0]["acc"] for x in load("results/ext_full/bio_" + p)])
    print("bio", p, ci(X[p]))
for p in P:
    if p != "subject_last": print("bio paired", p, "- subject_last", ci(X[p] - X["subject_last"]))
