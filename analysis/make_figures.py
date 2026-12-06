"""Run the authors' notebooks/average_causal_effects.ipynb code on our traces.
Changes: results folder, fact count, font, absolute-probability line plot (as in
the paper's Figure 7), PNG output. Usage: make_figures.py NOTEBOOK
"""
import json, math, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy
nb = json.load(open(sys.argv[1]))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
FONT = "Nimbus Roman"
def shared(arch, root):
    src = code[0].split("the_count = 1208")[0].replace('"Times New Roman"', f'"{FONT}"')
    src = src.replace('arch = "gpt2-xl"', f'arch = "{arch}"', 1)
    src = src.replace('dirname = f"results/{arch}/causal_trace/cases/"', f'dirname = "{root}"')
    g = {}; exec(src, g); return g
def run(tag, root, count):
    g = shared("gpt2-xl", root); rk = g["read_knowlege"]
    D = {k: rk(count, k, "gpt2-xl") for k in (None, "mlp", "attn")}
    n = D[None]["size"]
    # ---- Figure 2: three heatmaps side by side, one shared color scale
    vm = numpy.clip(D[None]["result"] - D[None]["low_score"], 0, None).max()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 2.2), dpi=200)
    long = ["First subject token", "Middle subject tokens", "Last subject token", "First subsequent token", "Further tokens", "Last token"]
    short = ["1st subj", "Mid subj", "Last subj", "1st after", "Further", "Last"]
    for i, (k, what, cm) in enumerate([(None, "$h_i^{(l)}$", "Purples"), ("mlp", "MLP", "Greens"), ("attn", "Attn", "Reds")]):
        ax = axes[i]; d = D[k]; diff = numpy.clip(d["result"] - d["low_score"], 0, None)
        h = ax.pcolor(diff, cmap=cm, vmin=0, vmax=vm); ax.invert_yaxis()
        ax.set_yticks([0.5 + j for j in range(6)]); ax.set_yticklabels(long if k is None else short)
        ax.set_xticks([0.5 + j for j in range(0, diff.shape[1] - 6, 5)]); ax.set_xticklabels(list(range(0, diff.shape[1] - 6, 5)))
        ax.set_xlabel("single patched layer within GPT-2-XL" if k is None else f"center of interval of 10 patched {k} layers")
        ax.set_title(f"({'abc'[i]})  Avg Indirect Effect of {what} over {n} prompts", fontsize=11)
        cb = plt.colorbar(h, ax=ax); cb.ax.set_title("AIE", y=-0.16, fontsize=10)
    plt.tight_layout(); fig.savefig(f"figures/{tag}_figure2.png", bbox_inches="tight"); plt.close(fig)
    # ---- Figure 7: line plots of probability after restoration
    labels = ["First entity token", "Middle entity tokens", "Last entity token", "First subsequent word", "Further words", "Last word"]
    order = [0, 1, 2, 4, 5, 3]; cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), dpi=200)
    for j, (k, title) in enumerate([(None, "a single hidden vector"), ("mlp", "a run of 10 MLP lookups"), ("attn", "a run of 10 Attn modules")]):
        d = D[k]; x = list(range(d["result"].shape[1]))
        for i, lab in enumerate(labels):
            y = d["result"][i]; err = d["result_std"][i] * 1.96 / math.sqrt(n)
            axes[j].fill_between(x, y - err, y + err, alpha=0.3, color=cmap.colors[order[i]])
            axes[j].plot(x, y, label=lab, color=cmap.colors[order[i]])
        axes[j].set_title(f"({'abc'[j]})  Causal effects of {title}"); axes[j].set_xlabel("Layer number")
        axes[j].set_ylabel("Mean correct prediction after intervention")
    if tag.startswith("wcf"): axes[0].set_ylim(top=0.30)
    axes[0].legend(frameon=False, loc="upper left"); plt.tight_layout(); fig.savefig(f"figures/{tag}_figure7.png"); plt.close(fig)
    print(tag, n)
run("paper_facts_noise0.135", "results/ns3_r0_gpt2-xl/causal_trace/cases", 1209)
run("paper_facts_noise0.1", "results/ct_noise01/n0.1_r0_gpt2-xl/cases", 1209)
run("wcf66_noise0.1", "results/ext_wcf_trace_noise01/n0.1_r0_gpt2-xl/cases", 1209)
