# Reproducing ROME (Rank-One Model Editing) on GPT-2 XL with the KnowEdit Benchmark

Reproduction of ROME (*Locating and Editing Factual Associations in GPT*, Meng et al., 2022) on GPT-2 XL, extended to the KnowEdit datasets (WikiData_counterfact, WikiData_recent, WikiBio). Results and discussion are in [REPORT.md](REPORT.md).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SanjidMzi/Reproducing-Rank-One-Model-Editing-ROME-on-GPT2-XL-with-KnowEdit-Benchmark/blob/main/ROME_repro_colab.ipynb)

`ROME_repro_colab.ipynb` sets up the environment on Google Colab, rebuilds the tables and figures from the included results, and can rerun the experiments.

## Contents
- `rome/` upstream kmeng01/rome at 0874014, unmodified (its MIT license is included)
- `extension/` our code (data loading, editing, metrics, tracing selection, summaries)
- `stubs/` placeholder for the allennlp import (only needed by unused baselines)
- `helper_scripts/` scripts used for the prediction listing and labels
- `analysis/` tracing averages, paper-layout tables and figures, MEND launcher with its fix, extra numbers
- `figures/` our tables and figures, and crops of the paper's for comparison (`paper_table*`, `paper_figure*`)
- `review/` labels, the frozen 66 facts, summaries, code checksums, and result CSVs (tables, tracing, extension metrics)
- `REPORT.md`, `environment.txt` (pip freeze)

`results/` holds the raw per-case results of every run, in the layout the scripts expect, so the tables, figures and CSVs can be rebuilt without rerunning any edit:
- `ROME/cf_full`, `FT/cf_full`: CounterFact (Table 4); `ROME/zsre_full`, `MEND/zsre_full`: zsRE (Table 1, first 10,000 cases are used)
- `ct_noise01`, `ns3_r0_gpt2-xl`: causal tracing of the paper's facts at noise 0.1 and 0.1346
- `ext_wcf_trace_noise01`, `ext_wcf_trace`: tracing of the 66 WikiData_counterfact facts at noise 0.1 and 0.1346
- `ext_full`: extension runs (cf, wcf, recent, bio_* positions, prior)
- `smoke_*`, `ext_smoke`, `*/smoke`: small test runs, not used in the report

Not included: GPT-2 XL weights, datasets (ROME data from its site, KnowEdit), the MEND checkpoint (checksum in `review/`).

Per-case results as CSV, in `review/per_case/` (values in percent, one row per edit unless noted):
- `counterfact_rome.csv`, `counterfact_ftl.csv`: Table 4 metrics per edit, before and after (success, magnitude, n-gram entropy, reference score)
- `zsre_rome.csv`, `zsre_mend.csv`: Table 1 token accuracy per edit (first 10,000 cases)
- `ext_cf.csv`, `ext_wcf.csv`, `ext_recent.csv`, `ext_bio_*.csv`: extension runs; exact match and token accuracy per prompt group, new-beats-old and magnitude where an old answer exists, n-gram entropy (WikiData_counterfact only). Rows with `duplicate` = True are excluded from the report's averages.
- `trace_*.csv`: one row per fact and module (hidden, mlp, attn): clean and corrupted probability, and the indirect effect at the last subject token for layers 0 to 47. Averages in the report use rows with `correct_prediction` = True.

Averaging a column over its rows reproduces the report's numbers.

Set `PYTHONPATH` to `rome:stubs:<this folder>`; run from a folder with `data`, `results`, `hparams`, `globals.yml` and a `gpt2-xl` model link (`results/` is included here).

    python -m experiments.evaluate --alg_name ROME --model_name gpt2-xl --hparams_fname gpt2-xl.json --ds_name cf --dataset_size_limit 7500
    python -m experiments.causal_trace
    python -m extension.run_edit --dataset wcf --data_root <knowedit> --out results/ext_full/wcf
    python -m extension.run_edit --dataset wikibio --position subject_first_after_last --data_root <knowedit> --out results/ext_full/bio_subject_first_after_last
    python -m experiments.causal_trace --fact_file review/wcf_trace_facts_frozen.json --output_dir results/ext_wcf_trace/{model_name}
    python -m extension.run_edit --dataset cf --data_root data --out results/ext_full/cf --shard 0/4   # shards 0/4 to 3/4 can run in parallel
    python -m extension.summarize results/ext_full/wcf
    python -m experiments.evaluate --alg_name FT --model_name gpt2-xl --hparams_fname gpt2-xl_constr.json --ds_name cf --dataset_size_limit 7500
    python analysis/run_mend.py --alg_name MEND --model_name gpt2-xl --hparams_fname gpt2-xl_zsRE.json --ds_name zsre --skip_generation_tests
    python -m experiments.causal_trace --noise_level 0.1 --output_dir results/ct_noise01/{model_name}
    python -m experiments.causal_trace --fact_file review/wcf_trace_facts_frozen.json --noise_level 0.1 --output_dir results/ext_wcf_trace_noise01/{model_name}
    python analysis/trace_average.py
    python analysis/make_tables.py
    python analysis/export_csv.py
    python analysis/export_per_case.py
    python analysis/make_figures.py rome/notebooks/average_causal_effects.ipynb

The zsRE loader ignores the size limit: stop after case 9999 (the notebook does this). `make_tables.py` expects run folders named `cf_full` and `zsre_full` (`--continue_from_run`). MEND needs the authors' `mend-1tok-zsre-gpt2-xl.pt` in `baselines/mend/weights` (checksum in `review/`).

The 66 facts were chosen with `helper_scripts/` plus manual labeling. `extension/run_trace.py` is an earlier selection rule and was not used for the final trace. See `ROME_repro_colab.ipynb` for the exact reproduction commands.
