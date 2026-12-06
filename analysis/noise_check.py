"""Mean probability of the answer after corruption, for two noise levels
(no restoration, so it is quick). Paper: clean 27.0%, corrupted 8.47%."""
import json, numpy as np, torch
from experiments.causal_trace import ModelAndTokenizer, make_inputs, predict_from_input, find_token_range, trace_with_patch, decode_tokens, collect_embedding_std
mt = ModelAndTokenizer("gpt2-xl", torch_dtype=None)
K = json.load(open("data/known_1000.json"))
s3 = 3 * collect_embedding_std(mt, [k["subject"] for k in K])
out = {s3: [], 0.1: []}; hi = []
for k in K:
    inp = make_inputs(mt.tokenizer, [k["prompt"]] * 11)
    with torch.no_grad(): a, b = [d[0] for d in predict_from_input(mt.model, inp)]
    if decode_tokens(mt.tokenizer, [a])[0].strip() != k["attribute"]: continue
    e = find_token_range(mt.tokenizer, inp["input_ids"][0], k["subject"]); hi.append(b.item())
    for n in out: out[n].append(trace_with_patch(mt.model, inp, [], a, e, noise=n).item())
print("facts", len(hi), "clean %.4f" % np.mean(hi)); [print("noise %.4f corrupted %.4f" % (n, np.mean(v))) for n, v in out.items()]
