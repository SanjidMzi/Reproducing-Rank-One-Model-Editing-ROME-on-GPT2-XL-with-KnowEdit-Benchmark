"""Causal-tracing averages at the last subject token, following
notebooks/average_causal_effects.ipynb: mean restored probability minus mean
corrupted probability. Layers are 0-indexed. Run from the run folder."""
import collections, json
import numpy as np

A = "results/ns3_r0_gpt2-xl/causal_trace/cases"
B = "results/ext_wcf_trace/ns3_r0_gpt2-xl/cases"
F = json.load(open("review/wcf_trace_facts_frozen.json"))
ids = lambda f: [x["known_id"] for x in F if f(x)]
cit = lambda x: "citizenship" in x["template"]
A1 = "results/ct_noise01/n0.1_r0_gpt2-xl/cases"
B1 = "results/ext_wcf_trace_noise01/n0.1_r0_gpt2-xl/cases"
GROUPS = [("paper facts", A, range(1209)), ("paper facts, first 1000 rows", A, range(1000)),
          ("wcf 66", B, ids(lambda x: True)), ("wcf true", B, ids(lambda x: x["truth_note"] == "true")),
          ("wcf false", B, ids(lambda x: x["truth_note"] == "false")),
          ("wcf citizenship", B, ids(cit)), ("wcf other templates", B, ids(lambda x: not cit(x)))]
GROUPS += [(n + " @0.1", {A: A1, B: B1}[d], i) for n, d, i in GROUPS]
rng = np.random.default_rng(0)
for name, d, idx in GROUPS:
    for kind in ("", "_mlp", "_attn"):
        M, te = [], []
        for i in idx:
            r = np.load(f"{d}/knowledge_{i}{kind}.npz", allow_pickle=True)
            if not r["correct_prediction"]:
                continue
            M.append(r["scores"][r["subject_range"][1] - 1] - r["low_score"])
            te.append(float(r["high_score"] - r["low_score"]))
        M = 100 * np.array(M); m = M.mean(0)
        bs = np.array([M[rng.integers(0, len(M), len(M))].mean(0) for _ in range(1000)])
        mid = m[10:25]
        lo, hi = np.percentile(bs[:, m.argmax()], [2.5, 97.5])
        print(f"{name} | {kind[1:] or 'hidden'} | n={len(M)} total_effect={100*np.mean(te):.2f} "
              f"peak={m.max():.2f} [{lo:.2f},{hi:.2f}] layer={m.argmax()} midlayer(10-24) max={mid.max():.2f} at {mid.argmax()+10} "
              f"L15={m[15]:.2f} top_bootstrap_layers={collections.Counter(bs.argmax(1).tolist()).most_common(3)}")
