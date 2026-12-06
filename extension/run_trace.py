"""Select WikiData_counterfact facts whose original answer is one token that
GPT-2 XL predicts, then run the repo's causal tracing on them unchanged."""
import argparse
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments import causal_trace

from . import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--facts", required=True, help="output: selected facts")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--select_only", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl").cuda().eval()
    n, facts, skipped = {"records": 0, "single_token": 0}, [], 0
    for r in data.load("wcf", a.data_root, tok):
        if r["duplicate"]:
            continue
        n["records"] += 1
        old = r["old"][0]
        if len(tok(" " + old)["input_ids"]) != 1:
            continue
        n["single_token"] += 1
        with torch.no_grad():
            ids = tok(r["prompt"], return_tensors="pt")["input_ids"].cuda()
            pred = tok.decode([model(ids).logits[0, -1].argmax().item()]).strip()
        if pred != old:
            continue
        try:
            causal_trace.find_token_range(tok, ids[0], r["subject"])
        except ValueError:  # subject with characters split across tokens
            skipped += 1
            continue
        facts.append({"known_id": r["case_id"], "subject": r["subject"], "attribute": old,
                      "prompt": r["prompt"], "template": r["template"]})
    print("SELECTED", n, "known", len(facts), "unlocatable subject", skipped)
    json.dump(facts[: a.limit], open(a.facts, "w"))
    del model
    torch.cuda.empty_cache()
    if not a.select_only and facts:
        sys.argv = ["causal_trace", "--fact_file", a.facts, "--output_dir", a.output_dir]
        causal_trace.main()


if __name__ == "__main__":
    main()
