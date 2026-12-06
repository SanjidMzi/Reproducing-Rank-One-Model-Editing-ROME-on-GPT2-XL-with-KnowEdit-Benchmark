"""Run the unmodified experiments.evaluate for MEND with two fixes:
1. allow GPT2Config, the one settings class stored in the authors' checkpoint
   (newer torch otherwise refuses the file; nothing else is allowed);
2. the learned step sizes are stored in config order (c_proj, c_fc per layer),
   but mend_main.py consumes them in named_parameters order (c_fc, c_proj).
   Reorder them once. Without this, zsRE efficacy is about 43% instead of 99%.
"""
import runpy

import torch
from transformers.models.gpt2.configuration_gpt2 import GPT2Config

torch.serialization.add_safe_globals([GPT2Config])
from baselines.mend.mend_main import MendRewriteExecutor

_init = MendRewriteExecutor.init_model


def init_model(self, model, tok, params):
    _init(self, model, tok, params)
    names = list(self.alg.config.model.inner_params)
    order = [n for n, _ in self.model.named_parameters() if n in names]
    perm = [names.index(n) for n in order]
    lrs = self.alg.edit_lrs
    lrs.data = lrs.data[perm].clone()
    print("MEND step sizes reordered:", perm)


MendRewriteExecutor.init_model = init_model
runpy.run_module("experiments.evaluate", run_name="__main__")
