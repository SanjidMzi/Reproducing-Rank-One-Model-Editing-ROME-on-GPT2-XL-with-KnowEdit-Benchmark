"""Tables 1 and 4 in the paper's layout (PNG + Markdown) from our runs, with one
block per dataset: the reproduced zsRE/CounterFact rows, then the KnowEdit extensions.
Extension rows: deduplicated records, averaged within each record, then over records.
Intervals: 1.96 * std over records / sqrt(n), as 95% intervals."""
import contextlib, io, json, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.summarize import main as summ
plt.rcParams["font.family"] = "Nimbus Roman"; plt.rcParams["mathtext.fontset"] = "dejavuserif"

def get(d, run, n=None):
    """Per-record values from the authors' summarize.py, averaged here without its
    2-decimal rounding, so each table cell is rounded once."""
    from scipy.stats import hmean
    with contextlib.redirect_stdout(io.StringIO()):
        u = summ(d, [run], first_n_cases=n, get_uncompressed=True)[0]
    s = {k: (100 * np.mean(v), 100 * np.std(v)) for k, v in u.items() if isinstance(v, list) and k != "time"}
    s["num_cases"] = u["num_cases"]
    for ph in ("pre", "post"):
        if f"{ph}_neighborhood_success" in s:
            s[f"{ph}_score"] = (hmean([s[f"{ph}_{k}_success"][0] for k in ("rewrite", "paraphrase", "neighborhood")]), np.nan)
    return s
def ci(s, k): return s[k][0], 1.96 * s[k][1] / math.sqrt(s["num_cases"])
Z = {"ROME": get("ROME", "zsre_full", 10000), "MEND-zsRE": get("MEND", "zsre_full", 10000)}
C = {"ROME": get("ROME", "cf_full"), "FT+L": get("FT", "cf_full")}
for n, s in {**{f"zsre {k}": v for k, v in Z.items()}, **{f"cf {k}": v for k, v in C.items()}}.items(): print(n, s["num_cases"])
t1 = ["rewrite_acc", "paraphrase_acc", "neighborhood_acc"]
t4 = ["rewrite_success", "rewrite_diff", "paraphrase_success", "paraphrase_diff", "neighborhood_success", "neighborhood_diff", "ngram_entropy", "reference_score"]
def row1(s, ph): return ["%.1f (±%.1f)" % ci(s, f"{ph}_{k}") for k in t1]
def row4(s, ph): return ["%.1f" % s[f"{ph}_score"][0]] + ["%.1f (%.1f)" % ci(s, f"{ph}_{k}") for k in t4]
import glob
def ext(name):
    rs = [json.load(open(f)) for f in glob.glob(f"results/ext_full/{name}/case_*.json")]
    return [r for r in rs if "error" not in r and not r["duplicate"]]
def stat(v): v = 100 * np.array(v, float); return v.mean(), 1.96 * v.std() / math.sqrt(len(v))
def acc(rs, ph, g):
    return stat([np.mean([x["acc"] for x in r[ph][g]]) for r in rs if r[ph].get(g)])
def pair(rs, ph, g, kind):
    f = (lambda n, o: float(o > n)) if kind == "s" else (lambda n, o: math.exp(-n) - math.exp(-o))
    return stat([np.mean([f(n["nll"], o["nll"]) for n, o in zip(r[ph][g], r[ph][g + "_old"])]) for r in rs if r[ph].get(g + "_old")])
D = "–"
def e1(rs, ph): return ["%.1f (±%.1f)" % acc(rs, ph, g) if any(r[ph].get(g) for r in rs) else D for g in ("rewrite", "paraphrase", "others")]
def e4(rs, ph):
    fl = stat([r[ph]["fluency"] for r in rs])
    return [D] + ["%.1f (%.1f)" % pair(rs, ph, g, k) for g in ("rewrite", "paraphrase") for k in "sm"] + [D, D, "%.1f (%.1f)" % fl, D]
W, R, B = ext("wcf"), ext("recent"), ext("bio_subject_last")
T1 = [("#", "zsRE (10,000 edits)"), ("GPT-2 XL", row1(Z["ROME"], "pre")), ("MEND-zsRE", row1(Z["MEND-zsRE"], "post")), ("ROME", row1(Z["ROME"], "post")),
      ("#", "WikiData_recent ({:,} edits)".format(len(R))), ("GPT-2 XL", e1(R, "pre")), ("ROME", e1(R, "post")),
      ("#", "WikiData_counterfact ({:,} edits)".format(len(W))), ("GPT-2 XL", e1(W, "pre")), ("ROME", e1(W, "post")),
      ("#", "WikiBio ({:,} edits)".format(len(B))), ("GPT-2 XL", e1(B, "pre")), ("ROME", e1(B, "post"))]
T4 = [("#", "CounterFact (7,500 edits)"), ("GPT-2 XL", row4(C["ROME"], "pre")), ("FT+L", row4(C["FT+L"], "post")), ("ROME", row4(C["ROME"], "post")),
      ("#", "WikiData_counterfact ({:,} edits)".format(len(W))), ("GPT-2 XL", e4(W, "pre")), ("ROME", e4(W, "post"))]
def val(c): return -1e9 if c == D else float(c.split()[0])
G, RD = "#009900", "#bb0000"
def draw(name, rows, xs, groups, heads, w, red=()):
    nb = sum(e == "#" for e, _ in rows)
    h = 0.27 * (len(rows) + nb * 0.3 + (3.2 if groups else 2)); fig, ax = plt.subplots(figsize=(w, h), dpi=220); ax.axis("off"); ax.set_xlim(0, 1)
    y = 0.0; L = lambda y, lw: ax.plot([0, 1], [y, y], color="k", lw=lw, clip_on=False)
    L(y, 1.6); fs = 12
    if groups:
        for t, a, b in groups:
            ax.text((a + b) / 2, y + .62, t, ha="center", va="center", fontsize=fs, weight="bold"); ax.plot([a - .035, b + .035], [y + 1.05] * 2, color="k", lw=.6)
        ax.text(.01, y + 1.1, "Editor", fontsize=fs, weight="bold", va="center"); y += 1.1
        for x, t in zip(xs, heads): ax.text(x, y + .55, t, ha="center", va="center", fontsize=fs)
    else:
        ax.text(.01, y + .6, "Editor", fontsize=fs, weight="bold", va="center")
        for x, t in zip(xs, heads): ax.text(x, y + .6, t, ha="center", va="center", fontsize=fs, weight="bold")
    y += 1.15
    blocks, cur = [], None
    for i, (e, c) in enumerate(rows):
        if e == "#": cur = []; blocks.append(cur)
        elif e != "GPT-2 XL": cur.append(i)
    best = {}
    for bl in blocks:
        for c in range(len(xs)):
            vs = [val(rows[i][1][c]) for i in bl]
            if len(bl) > 1 and max(vs) > -1e9: best[(bl[vs.index(max(vs))], c)] = 1
    for r, (ed, cells) in enumerate(rows):
        if ed == "#":
            L(y + (.15 if r else 0), .9 if r == 0 else 1.2); y += .3 if r else 0
            ax.text(.01, y + .6, cells, fontsize=fs, va="center", style="italic"); y += 1.05; L(y, .5); continue
        ax.text(.01, y + .6, ed, fontsize=fs, va="center")
        for c, (x, t) in enumerate(zip(xs, cells)):
            col = RD if (ed, c) in red and r < 4 else (G if (r, c) in best else "k")
            ax.text(x, y + .6, t, ha="center", va="center", fontsize=fs, color=col, weight="bold" if col != "k" else "normal")
        y += 1.05
    L(y + .1, 1.6); ax.set_ylim(y + .3, -.2); fig.savefig(f"figures/{name}.png", bbox_inches="tight", pad_inches=.05); plt.close(fig)
draw("our_table1", T1, [.40, .65, .89], None, ["Efficacy ↑", "Paraphrase ↑", "Specificity ↑"], 5.6)
x4 = [.135, .235, .335, .445, .545, .655, .755, .855, .955]
draw("our_table4", T4, x4, [("Score", .135, .135), ("Efficacy", .235, .335), ("Generalization", .445, .545), ("Specificity", .655, .755), ("Fluency", .855, .855), ("Consistency", .955, .955)],
     ["S ↑", "ES ↑", "EM ↑", "PS ↑", "PM ↑", "NS ↑", "NM ↑", "GE ↑", "RS ↑"], 12, red={("FT+L", 3)})
import csv
H1 = ["Efficacy", "Paraphrase", "Specificity"]; H4 = ["S", "ES", "EM", "PS", "PM", "NS", "NM", "GE", "RS"]
def md(rows, heads, name):
    out, w = [], csv.writer(open(f"review/{name}.csv", "w", newline=""))
    w.writerow(["dataset", "editor"] + sum([[h, h + "_ci95"] for h in heads], []))
    out.append("| Editor | " + " | ".join(heads) + " |"); out.append("|---" * (len(heads) + 1) + "|")
    for e, c in rows:
        if e == "#": ds = c.split(" (")[0]; out.append(f"| *{c}* |" + " |" * len(heads)); continue
        out.append(f"| {e} | " + " | ".join(c) + " |")
        w.writerow([ds, e] + sum([[x.split()[0], x.split()[1].strip("(±)")] if " " in x else ([x, ""] if x != D else ["", ""]) for x in c], []))
    open(f"review/{name}.md", "w").write("\n".join(out) + "\n")
md(T1, H1, "table1_extended"); md(T4, H4, "table4_extended")
# Cross-dataset table: Table 4 columns, one block per dataset (ROME only).
# "–" = the dataset lacks the field the metric needs (see REPORT.md, Section 4).
N4 = [D] * 9
T4D = [("#", "zsRE (10,000 edits)"), ("GPT-2 XL", N4), ("ROME", N4),
       ("#", "CounterFact (7,500 edits)"), ("GPT-2 XL", row4(C["ROME"], "pre")), ("ROME", row4(C["ROME"], "post")),
       ("#", "WikiData_counterfact ({:,} edits)".format(len(W))), ("GPT-2 XL", e4(W, "pre")), ("ROME", e4(W, "post")),
       ("#", "WikiBio ({:,} edits)".format(len(B))), ("GPT-2 XL", N4), ("ROME", N4),
       ("#", "WikiData_recent ({:,} edits)".format(len(R))), ("GPT-2 XL", N4), ("ROME", N4)]
draw("our_table4_datasets", T4D, x4, [("Score", .135, .135), ("Efficacy", .235, .335), ("Generalization", .445, .545), ("Specificity", .655, .755), ("Fluency", .855, .855), ("Consistency", .955, .955)],
     ["S ↑", "ES ↑", "EM ↑", "PS ↑", "PM ↑", "NS ↑", "NM ↑", "GE ↑", "RS ↑"], 12)
md(T4D, H4, "table4_datasets")
# Cross-dataset table: Table 1 columns (token accuracy), one block per dataset (ROME only).
CF = ext("cf")
T1D = [("#", "zsRE (10,000 edits)"), ("GPT-2 XL", row1(Z["ROME"], "pre")), ("ROME", row1(Z["ROME"], "post")),
       ("#", "CounterFact ({:,} edits)".format(len(CF))), ("GPT-2 XL", e1(CF, "pre")), ("ROME", e1(CF, "post")),
       ("#", "WikiData_counterfact ({:,} edits)".format(len(W))), ("GPT-2 XL", e1(W, "pre")), ("ROME", e1(W, "post")),
       ("#", "WikiBio ({:,} edits)".format(len(B))), ("GPT-2 XL", e1(B, "pre")), ("ROME", e1(B, "post")),
       ("#", "WikiData_recent ({:,} edits)".format(len(R))), ("GPT-2 XL", e1(R, "pre")), ("ROME", e1(R, "post"))]
draw("our_table1_datasets", T1D, [.40, .65, .89], None, ["Efficacy ↑", "Paraphrase ↑", "Specificity ↑"], 5.6)
md(T1D, H1, "table1_datasets")
json.dump({"T1": T1, "T4": T4}, open("review/paper_tables.json", "w"), indent=1)
for t in (T1, T4):
    for e, c in t: print("|", e, "|", c if e == "#" else " | ".join(c), "|")
