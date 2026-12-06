"""ROME on one KnowEdit dataset, or pre-edit accuracy (--dataset prior)."""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.py.eval_utils_counterfact import n_gram_entropy
from rome import ROMEHyperParams, apply_rome_to_model
from util import nethook
from util.generate import generate_fast

from . import data, metrics

POSITIONS = ["subject_first", "subject_last", "subject_first_after_last", "last"]


def fix_last_position():
    """Make fact_token='last' mean the prompt's real last token. The original
    uses index -1, which can be an answer token or padding."""
    import rome.compute_v, rome.repr_tools  # noqa
    cv, rt = sys.modules["rome.compute_v"], sys.modules["rome.repr_tools"]
    orig_find, orig_reprs, orig_v = cv.find_fact_lookup_idx, rt.get_reprs_at_idxs, cv.compute_v
    state = {"suffix": ""}

    def compute_v(model, tok, request, *a, **k):
        ids = tok(request["target_new"]["str"])["input_ids"]
        state["suffix"] = tok.decode(ids[:-1])
        return orig_v(model, tok, request, *a, **k)

    def find(prompt, subject, tok, strategy, verbose=True):
        if strategy != "last":
            return orig_find(prompt, subject, tok, strategy, verbose)
        sfx = state["suffix"]
        if prompt != "{} is a" and sfx:
            assert prompt.endswith(sfx)
            prompt = prompt[: -len(sfx)]
        ids = tok(prompt.format(subject))["input_ids"]
        if verbose:
            print("Lookup index (prompt end):", len(ids) - 1, repr(tok.decode(ids[-1:])))
        return len(ids) - 1

    def reprs(model, tok, contexts, idxs, *a, **k):
        idxs = [[len(tok(c)["input_ids"]) - 1] if i == [-1] else i for c, i in zip(contexts, idxs)]
        return orig_reprs(model, tok, contexts, idxs, *a, **k)

    cv.find_fact_lookup_idx, rt.get_reprs_at_idxs = find, reprs
    sys.modules["rome.rome_main"].compute_v = compute_v


def prior(model, tok, args, out):
    cf = json.load(open("data/counterfact.json"))[: args.limit or 7500]
    zs = json.load(open("data/zsre_mend_eval.json"))[: args.limit or 10000]
    sets = {
        "counterfact": [{"prompt": r["requested_rewrite"]["prompt"].format(r["requested_rewrite"]["subject"]),
                         "answers": [r["requested_rewrite"]["target_true"]["str"]]} for r in cf],
        "zsre": [{"prompt": r["src"], "answers": r["answers"][:1]} for r in zs],
    }
    for n, items in sets.items():
        json.dump(metrics.score_items(model, tok, items), open(out / f"{n}.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["wcf", "recent", "wikibio", "cf", "prior"], required=True)
    ap.add_argument("--position", choices=POSITIONS, default="subject_last")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1", help="i/n: run records whose position %% n == i")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl").cuda()
    if args.dataset == "prior":
        return prior(model, tok, args, out)
    hp = replace(ROMEHyperParams.from_json("hparams/ROME/gpt2-xl.json"), fact_token=args.position)
    fix_last_position()
    si, sn = map(int, args.shard.split("/"))
    for k, rec in enumerate(data.load(args.dataset, args.data_root, tok)[: args.limit]):
        if k % sn != si:
            continue
        path = out / f"case_{rec['case_id']}.json"
        if path.exists():
            continue
        gen = lambda: generate_fast(model, tok, [rec["prompt"]], max_out_len=100)
        pre = metrics.evaluate(model, tok, rec)
        if args.dataset == "wcf":
            pre["fluency"] = n_gram_entropy(gen())
        res = {k: rec[k] for k in ("case_id", "subject", "template", "target", "duplicate")}
        res["alias_info"] = [{k: a[k] for k in ("alias", "same_last_token", "extends")} for a in rec["aliases"]]
        res["pre"] = pre
        weights = {}
        try:
            _, weights = apply_rome_to_model(
                model, tok,
                [{"prompt": rec["template"], "subject": rec["subject"], "target_new": {"str": rec["target"]}}],
                hp, copy=False, return_orig_weights=True)
            post = metrics.evaluate(model, tok, rec)
            if args.dataset == "wcf":
                post["fluency"] = n_gram_entropy(gen())
            res["post"] = post
        except (AssertionError, IndexError, RuntimeError) as e:
            res["error"] = f"{type(e).__name__}: {e}"
            print("EDIT FAILED", rec["case_id"], res["error"])
        finally:
            with torch.no_grad():
                for k, v in weights.items():
                    nethook.get_parameter(model, k)[...] = v
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.rename(path)


if __name__ == "__main__":
    main()
