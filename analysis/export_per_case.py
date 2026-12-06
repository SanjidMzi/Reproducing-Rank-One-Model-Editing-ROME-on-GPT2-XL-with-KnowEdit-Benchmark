"""Per-edit (and per-traced-fact) results as CSV in review/per_case/.
Values are per record, computed exactly as the summaries do (percent, before
averaging over records). Run from the run folder after all runs finish."""
import csv, glob, json, math, os, re
import numpy as np

OUT = "review/per_case"; os.makedirs(OUT, exist_ok=True)
cid = lambda f: int(re.search(r"case_(\d+)\.json$", f)[1])
files = lambda d: sorted(glob.glob(f"{d}/*case_*.json"), key=cid)
pct = lambda v: round(100 * float(v), 6)

def write(name, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(name, len(rows))

# CounterFact, paper evaluation (Table 4): ROME and FT+L
def cf_row(j):
    r = {"case_id": j["case_id"], "subject": j["requested_rewrite"]["subject"],
         "prompt": j["requested_rewrite"]["prompt"].format(j["requested_rewrite"]["subject"]),
         "target_new": j["requested_rewrite"]["target_new"]["str"], "target_true": j["requested_rewrite"]["target_true"]["str"]}
    for ph in ("pre", "post"):
        d = j[ph]
        for g, k in (("ES_EM", "rewrite"), ("PS_PM", "paraphrase")):
            x = d[f"{k}_prompts_probs"]
            r[f"{ph}_{k}_success"] = pct(np.mean([p["target_true"] > p["target_new"] for p in x]))
            r[f"{ph}_{k}_magnitude"] = pct(np.mean([math.exp(-p["target_new"]) - math.exp(-p["target_true"]) for p in x]))
        x = d["neighborhood_prompts_probs"]
        r[f"{ph}_neighborhood_success"] = pct(np.mean([p["target_true"] < p["target_new"] for p in x]))
        r[f"{ph}_neighborhood_magnitude"] = pct(np.mean([math.exp(-p["target_true"]) - math.exp(-p["target_new"]) for p in x]))
        r[f"{ph}_ngram_entropy"] = pct(d["ngram_entropy"]); r[f"{ph}_reference_score"] = pct(d["reference_score"])
    return r
for alg, name in (("ROME", "counterfact_rome"), ("FT", "counterfact_ftl")):
    write(name, [cf_row(json.load(open(f))) for f in files(f"results/{alg}/cf_full")])

# zsRE (Table 1): ROME and MEND-zsRE, first 10,000 cases
def zs_row(j):
    rw = j["requested_rewrite"]
    r = {"case_id": j["case_id"], "subject": rw["subject"], "prompt": rw["prompt"].format(rw["subject"]), "target": rw["target_new"]["str"]}
    for ph in ("pre", "post"):
        for k in ("rewrite", "paraphrase", "neighborhood"):
            r[f"{ph}_{k}_token_acc"] = pct(np.mean(j[ph][f"{k}_prompts_correct"]))
    return r
for alg, name in (("ROME", "zsre_rome"), ("MEND", "zsre_mend")):
    write(name, [zs_row(json.load(open(f))) for f in files(f"results/{alg}/zsre_full") if cid(f) < 10000])

# Extension runs (our scorer)
GROUPS = ("rewrite", "paraphrase", "aliases", "reverse", "others", "leak")
def ext_row(j):
    r = {k: j.get(k) for k in ("case_id", "subject", "template", "target", "duplicate")}
    r["error"] = j.get("error", "")
    for ph in ("pre", "post"):
        d = j.get(ph, {})
        for g in GROUPS:
            x = d.get(g)
            r[f"{ph}_{g}_n"] = len(x) if x else 0
            r[f"{ph}_{g}_em"] = pct(np.mean([y["em"] for y in x])) if x else ""
            r[f"{ph}_{g}_token_acc"] = pct(np.mean([y["acc"] for y in x])) if x else ""
        for g in ("rewrite", "paraphrase"):
            n, o = d.get(g), d.get(g + "_old")
            ok = bool(n and o)
            r[f"{ph}_{g}_new_beats_old"] = pct(np.mean([a["nll"] < b["nll"] for a, b in zip(n, o)])) if ok else ""
            r[f"{ph}_{g}_magnitude"] = pct(np.mean([math.exp(-a["nll"]) - math.exp(-b["nll"]) for a, b in zip(n, o)])) if ok else ""
        r[f"{ph}_ngram_entropy"] = pct(d["fluency"]) if "fluency" in d else ""
    return r
for d in sorted(glob.glob("results/ext_full/*/")):
    run = d.rstrip("/").split("/")[-1]
    if run == "prior":
        continue
    write(f"ext_{run}", [ext_row(json.load(open(f))) for f in files(d.rstrip("/"))])

# Causal tracing: one row per fact and module; AIE at the last subject token by layer
TR = [("trace_paper_facts_noise0.1", "results/ct_noise01/n0.1_r0_gpt2-xl/cases"),
      ("trace_paper_facts_noise0.1346", "results/ns3_r0_gpt2-xl/causal_trace/cases"),
      ("trace_wcf66_noise0.1", "results/ext_wcf_trace_noise01/n0.1_r0_gpt2-xl/cases"),
      ("trace_wcf66_noise0.1346", "results/ext_wcf_trace/ns3_r0_gpt2-xl/cases")]
for name, d in TR:
    rows = []
    for f in sorted(glob.glob(f"{d}/knowledge_*.npz"), key=lambda f: (int(re.search(r"knowledge_(\d+)", f)[1]), f)):
        m = re.search(r"knowledge_(\d+)(_mlp|_attn)?\.npz$", f)
        r = np.load(f, allow_pickle=True)
        ok = "scores" in r.files  # facts the model predicts wrongly are saved without scores
        row = {"known_id": int(m[1]), "module": (m[2] or "_hidden")[1:], "answer": str(r["answer"]).strip() if "answer" in r.files else "",
               "correct_prediction": bool(r["correct_prediction"]),
               "clean_prob": pct(r["high_score"]) if ok else "", "corrupted_prob": pct(r["low_score"]) if ok else ""}
        s = r["scores"][r["subject_range"][1] - 1] if ok else [None] * 48
        row.update({f"aie_L{i}": pct(v - r["low_score"]) if ok else "" for i, v in enumerate(s)})
        rows.append(row)
    write(name, rows)
