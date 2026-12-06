# Reproducibility: Locating and Editing Factual Associations in GPT

Model: GPT-2 XL (48 layers). Method: ROME, plus the best baseline in each paper table: MEND-zsRE for Table 1 and FT+L for Table 4. Other baselines were not run. The extensions use ROME only.

## 1. Summary

1. **ROME's editing results reproduce.** The CounterFact score is 89.2 (paper: 89.2). On zsRE, efficacy is 99.8 (99.8) and specificity 24.2 (24.2). zsRE paraphrase is 86.6, which is 1.5 points below the paper's 88.1.
2. **Both baselines reproduce, with one exception and one code fix.** MEND-zsRE matches Table 1 to the decimal, but only after we corrected an ordering error in the released code (Section 3.1). FT+L matches Table 4 closely except for paraphrase magnitude (PM): 0.5 against 28.9, which we cannot explain (Section 3.2).
3. **Causal tracing reproduces at the noise level used by the authors' script (0.1).** The hidden-state peak is 8.65% (paper: 8.7%) and the MLP peak is 6.41% (6.6%). The repository's default noise (0.1346) gives different numbers.
4. **On WikiData_counterfact, edits succeed but generalize poorly.** Exact-match efficacy is 90.5% and paraphrase 27.6%. Aliases ending in a different token give 11.4%, and reverse questions give 0%. Other facts about the same subject are also disturbed.
5. **On WikiData_recent, ROME inserts unknown facts (97.9%) with almost no complete-answer leakage to other subjects (0.1%).**
6. **On WikiBio sentences, the last subject token is not the best position.** The first token after the subject is better (85.9% vs 82.2% token accuracy).

## 2. Setup and terms

| Item | Value |
|---|---|
| Code | `kmeng01/rome`, commit `0874014`, no tracked file changed; extension code is separate |
| Edit location | MLP `c_proj` at layer index 17, the paper's "layer 18"; repository hyperparameters |
| Edit position | Last subject token, except in the WikiBio sweep |
| Software | Python 3.9, torch 2.8.0, transformers 4.15.0, numpy 1.23.5 |

Edits are independent: the original weights are restored after each one.

**Terms**
- **Exact match (EM):** every answer token is the model's top prediction, given the prompt and the preceding answer tokens. The published zsRE metric instead averages over tokens.
- **Token accuracy:** the share of answer tokens that are the top prediction, given the preceding answer tokens. If the answer is "New York City" and the model's top predictions are "New", "York", "Town", then token accuracy is 2/3 and exact match is 0. This is the per-token score the released zsRE code uses.
- **New > old:** the new answer has a lower average per-token loss than the old one. This is CounterFact's success criterion.
- **Efficacy, paraphrase, neighborhood:** success on the edited prompt, on rewordings, and on prompts about other subjects.
- **Table 4 columns:** S score, ES/EM efficacy score and magnitude, PS/PM paraphrase, NS/NM neighborhood, GE fluency, RS consistency. Here EM is *efficacy magnitude*; in Section 4, EM is *exact match*.
- **Average indirect effect (AIE):** how much of the answer's probability returns when one clean state (or a run of 10 MLP or attention modules) is restored while the subject is corrupted by noise. Layers are counted from 0.

## 3. Reproduction

Our Tables 1 and 4 add one block of rows per dataset. The first block is the reproduction; the others are the KnowEdit extensions, scored with the same metric as the paper table they appear in. Each table is given as an image in the paper's style and as plain text. The numbers are also in `review/table1_extended.csv` and `review/table4_extended.csv`.

In our tables, parentheses are 95% intervals (1.96 × standard deviation / √n). Green marks the best edited row within a block, among the editors we ran, so it can differ from the paper, which compares more. Red copies the paper's marking of FT+L's PS.

### 3.1 Table 1: zsRE (10,000 edits), extended

All columns are token accuracy (%), the zsRE metric (Section 2).

**Ours**

![Our Table 1](figures/our_table1.png)

| Editor | Efficacy | Paraphrase | Specificity |
|---|---|---|---|
| *zsRE (10,000 edits)* | | | |
| GPT-2 XL | 22.2 (±0.5) | 21.3 (±0.5) | 24.2 (±0.5) |
| MEND-zsRE | 99.4 (±0.1) | 99.3 (±0.1) | 24.1 (±0.5) |
| ROME | 99.8 (±0.0) | 86.6 (±0.5) | 24.2 (±0.5) |
| *WikiData_recent (1,264 edits)* | | | |
| GPT-2 XL | 28.9 (±1.6) | 28.2 (±1.5) | 41.8 (±1.0) |
| ROME | 99.4 (±0.3) | 76.8 (±1.8) | 42.7 (±1.1) |
| *WikiData_counterfact (819 edits)* | | | |
| GPT-2 XL | 18.0 (±1.4) | 18.6 (±1.4) | 48.2 (±1.0) |
| ROME | 96.8 (±0.8) | 59.5 (±2.4) | 41.0 (±1.0) |
| *WikiBio (306 edits)* | | | |
| GPT-2 XL | 49.1 (±1.3) | – | 29.5 (±3.1) |
| ROME | 82.2 (±1.7) | – | 26.0 (±2.8) |

Notes on the extension blocks:
- **Specificity** for the KnowEdit datasets is token accuracy on other facts about the *edited subject* (KnowEdit's locality prompts). zsRE's specificity uses unrelated questions, so the two are not the same test.
- **WikiBio** has no paraphrases.
- Extension blocks use deduplicated records, averaged within each record and then over records.

**Paper**

![Paper Table 1](figures/paper_table1.png)

| Editor | Efficacy, ours / paper | Paraphrase, ours / paper | Specificity, ours / paper |
|---|---|---|---|
| GPT-2 XL | 22.2 / 22.2 | 21.3 / 21.3 | 24.2 / 24.2 |
| MEND-zsRE | 99.4 / 99.4 | 99.3 / 99.3 | 24.1 / 24.1 |
| ROME | 99.8 / 99.8 | **86.6 / 88.1** | 24.2 / 24.2 |

**ROME paraphrase.** The gap is about 5.6 standard errors (standard error 0.27), so sampling over records alone does not explain it. We did not identify the cause. Candidates are the software versions and ROME's unseeded, randomly generated context templates.

**MEND ordering error.** With the released code, MEND-zsRE reached only about 43% efficacy in a small test. The authors' checkpoint stores its learned step sizes in one layer order (`c_proj`, `c_fc`), but `mend_main.py` applies them in another (`c_fc`, `c_proj`). Reordering them gave 99.15% on 200 edits and the full results above. Evaluation mode was ruled out (43.3% against 43.7%). The fix is in `analysis/run_mend.py`; the repository is unmodified.

### 3.2 Table 4: CounterFact (7,500 edits), extended

**Ours**

![Our Table 4](figures/our_table4.png)

| Editor | S | ES | EM | PS | PM | NS | NM | GE | RS |
|---|---|---|---|---|---|---|---|---|---|
| *CounterFact (7,500 edits)* | | | | | | | | | |
| GPT-2 XL | 30.5 | 22.2 (0.9) | -4.8 (0.3) | 24.7 (0.8) | -4.1 (0.2) | 78.1 (0.6) | 5.0 (0.2) | 626.5 (0.3) | 31.9 (0.2) |
| FT+L | 66.9 | 99.1 (0.2) | 91.6 (0.4) | 48.7 (1.0) | 0.5 (0.3) | 70.4 (0.7) | 3.5 (0.3) | 621.8 (1.0) | 37.3 (0.3) |
| ROME | 89.2 | 100.0 (0.0) | 97.8 (0.2) | 96.3 (0.4) | 61.7 (0.8) | 75.5 (0.7) | 4.3 (0.2) | 622.5 (0.5) | 42.0 (0.3) |
| *WikiData_counterfact (819 edits)* | | | | | | | | | |
| GPT-2 XL | – | 24.4 (2.9) | -5.5 (0.7) | 23.9 (2.9) | -4.4 (0.6) | – | – | 608.3 (3.9) | – |
| ROME | – | 99.4 (0.5) | 88.6 (1.6) | 80.2 (2.7) | 29.1 (2.4) | – | – | 592.2 (4.7) | – |

Notes on the WikiData_counterfact block:
- ES/EM and PS/PM use the paper's formulas: success is P(new) > P(old), and magnitude is P(new) − P(old) in points. Each probability comes from the average per-token loss, as in CounterFact. The old answer is the first original answer listed.
- GE is the n-gram entropy of one 100-token generation from the edit prompt. CounterFact instead generates from several prompts about the subject, so GE is not directly comparable across blocks.
- The dataset has no neighborhood prompts or reference texts, so NS, NM, RS, and the score S (which needs NS) are not available.
- Only WikiData_counterfact has an old answer, so the other KnowEdit datasets cannot be scored in this table.

**Paper** (our CounterFact block corresponds to its GPT-2 XL block)

![Paper Table 4](figures/paper_table4.png)

| Editor | | S | ES | EM | PS | PM | NS | NM | GE | RS |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 XL | ours | 30.5 | 22.2 | -4.8 | 24.7 | **-4.1** | 78.1 | 5.0 | 626.5 | 31.9 |
| | paper | 30.5 | 22.2 | -4.8 | 24.7 | **-5.0** | 78.1 | 5.0 | 626.6 | 31.9 |
| FT+L | ours | 66.9 | 99.1 | 91.6 | 48.7 | **0.5** | 70.4 | 3.5 | 621.8 | 37.3 |
| | paper | 66.9 | 99.1 | 91.5 | 48.7 | **28.9** | 70.3 | 3.5 | 621.4 | 37.4 |
| ROME | ours | 89.2 | 100.0 | 97.8 | 96.3 | **61.7** | 75.5 | 4.3 | 622.5 | 42.0 |
| | paper | 89.2 | 100.0 | 97.9 | 96.4 | **62.7** | 75.4 | 4.2 | 621.9 | 41.9 |

**PM is the only column that does not reproduce.**
- FT+L's PM is 0.5, although its PS matches exactly (48.7). Recomputing from the raw per-case probabilities of all 7,500 edits agrees: on paraphrases, the mean probability is 4.40% for the new answer and 3.93% for the true one.
- The unedited model also differs (-4.1 against -5.0). That row involves no editing or training randomness, so the difference points to how PM was computed, or to the software or data version, rather than to the edits. We did not identify which.

### 3.3 Causal tracing (Figures 2 and 7)

**Noise level.** The paper's text gives noise as three times the embedding standard deviation, which the repository default computes as 0.1346. The authors' script `scripts/causal_trace.sh` passes 0.1. We ran both. The mean corrupted probability is 8.61% at 0.1 and 3.87% at 0.1346; the paper reports 8.47%. Noise 0.1 is therefore our main result.

The released file has 1,209 facts, against the paper's 1,000. One was skipped as incorrectly predicted, leaving 1,208. Averaging is the authors' notebook code. Our figures are drawn in the paper's layout.

**Figure 2, ours (noise 0.1)**

![Our Figure 2](figures/paper_facts_noise0.1_figure2.png)

**Figure 2, paper** (its orange annotations are the paper's)

![Paper Figure 2](figures/paper_figure2.png)

**Figure 7, ours (noise 0.1)**

![Our Figure 7](figures/paper_facts_noise0.1_figure7.png)

**Figure 7, paper (GPT-2 XL row)**

![Paper Figure 7](figures/paper_figure7.png)

Values are at the last subject token. Intervals are 95% bootstrap over facts at the observed peak layer.

| Measure | Noise 0.1, 1,208 facts | Noise 0.1, first 1,000 rows (999 facts) | Noise 0.1346, 1,208 facts | Paper |
|---|---|---|---|---|
| Average total effect | 18.14% | 18.41% | 22.88% | 18.6% |
| Hidden-state peak AIE | **8.65%** [7.89, 9.46], layer 14 | 8.72%, layer 14 | 9.50% [8.68, 10.40], layer 13 | 8.7%, layer 15 |
| MLP peak AIE | **6.41%** [5.75, 7.12], layer 16 | 6.61%, layer 16 | 5.65% [5.13, 6.21], layer 17 | 6.6%, layer 17 |
| Attention peak AIE | **1.58%** [1.30, 1.89], layer 0 | 1.57%, layer 0 | 1.39% [1.19, 1.60], layer 0 | 1.6% |

- At noise 0.1, all three peak sizes are within 0.2 points of the paper.
- Peak layers are one earlier than the paper's. The curves are nearly flat there (hidden state: 8.65% at layer 14, 8.61% at layer 15), and bootstrap samples split among layers 13, 14, and 15.
- MLP exceeds attention by about 4 to 1, as in the paper.
- At the last prompt token, restored attention peaks at layer 32 (probability 16.4%), matching the paper's layer 32 (16.5%).

## 4. Extensions

The main extension results are the extra blocks of Tables 1 and 4 (Sections 3.1 and 3.2). This section adds tests those tables cannot show: causal tracing on new facts, aliases, reverse questions, leakage, and the edit-position sweep. It uses two measures: exact match (EM, all answer tokens correct) and token accuracy.

Scores are percentages over deduplicated records, averaged within each record and then over records. No edit failed in any run. Duplicates removed: 20 in WikiData_counterfact, 2 in WikiData_recent, 0 in WikiBio. Full and deduplicated tables for every run are in `review/summary_*.txt`.

### 4.0 All datasets in one table

**Table 1 format (token accuracy).** ROME on every dataset, in the columns of the paper's Table 1. GPT-2 XL rows are before editing. This is the table for comparing datasets: every dataset has the correct answer that token accuracy needs. Numbers are also in `review/table1_datasets.csv`.

![All datasets, Table 1 format](figures/our_table1_datasets.png)

| Editor | Efficacy | Paraphrase | Specificity |
|---|---|---|---|
| *zsRE (10,000 edits)* | | | |
| GPT-2 XL | 22.2 (±0.5) | 21.3 (±0.5) | 24.2 (±0.5) |
| ROME | 99.8 (±0.0) | 86.6 (±0.5) | 24.2 (±0.5) |
| *CounterFact (7,500 edits)* | | | |
| GPT-2 XL | 0.3 (±0.1) | 0.5 (±0.1) | 10.5 (±0.4) |
| ROME | 99.6 (±0.1) | 72.1 (±0.8) | 10.4 (±0.4) |
| *WikiData_counterfact (819 edits)* | | | |
| GPT-2 XL | 18.0 (±1.4) | 18.6 (±1.4) | 48.2 (±1.0) |
| ROME | 96.8 (±0.8) | 59.5 (±2.4) | 41.0 (±1.0) |
| *WikiBio (306 edits)* | | | |
| GPT-2 XL | 49.1 (±1.3) | – | 29.5 (±3.1) |
| ROME | 82.2 (±1.7) | – | 26.0 (±2.8) |
| *WikiData_recent (1,264 edits)* | | | |
| GPT-2 XL | 28.9 (±1.6) | 28.2 (±1.5) | 41.8 (±1.0) |
| ROME | 99.4 (±0.3) | 76.8 (±1.8) | 42.7 (±1.1) |

How to read it:
- **The GPT-2 XL rows differ by design.** In zsRE and WikiData_recent the edit target is a true fact, so the unedited model sometimes already predicts it. In CounterFact and WikiData_counterfact the target is false, so it rarely does. WikiBio targets are long sentences, and token accuracy gives partial credit for common words.
- **Specificity is a different test on each dataset**, so compare the change from GPT-2 XL to ROME, not the level. zsRE asks unrelated questions; CounterFact asks about other subjects with the same relation (scored against their true answer); the KnowEdit datasets ask about other facts of the edited subject.
- **CounterFact** targets are one token, so token accuracy equals exact match. This is a separate ROME run from Table 4, scored with our extension code, because the released evaluation saves probabilities but not the top predictions. ROME's random context templates differ between the two runs.
- **Paraphrase** (top prediction must be the new answer) is stricter than the paper's PS (new answer more likely than old). That is why CounterFact gives 72.1 here and 96.3 in Table 4.

**Table 4 format.** The same datasets in the columns of the paper's Table 4. GPT-2 XL rows are before editing. Numbers are also in `review/table4_datasets.csv`.

![All datasets, Table 4 format](figures/our_table4_datasets.png)

| Editor | S | ES | EM | PS | PM | NS | NM | GE | RS |
|---|---|---|---|---|---|---|---|---|---|
| *zsRE (10,000 edits)* | | | | | | | | | |
| GPT-2 XL | – | – | – | – | – | – | – | – | – |
| ROME | – | – | – | – | – | – | – | – | – |
| *CounterFact (7,500 edits)* | | | | | | | | | |
| GPT-2 XL | 30.5 | 22.2 (0.9) | -4.8 (0.3) | 24.7 (0.8) | -4.1 (0.2) | 78.1 (0.6) | 5.0 (0.2) | 626.5 (0.3) | 31.9 (0.2) |
| ROME | 89.2 | 100.0 (0.0) | 97.8 (0.2) | 96.3 (0.4) | 61.7 (0.8) | 75.5 (0.7) | 4.3 (0.2) | 622.5 (0.5) | 42.0 (0.3) |
| *WikiData_counterfact (819 edits)* | | | | | | | | | |
| GPT-2 XL | – | 24.4 (2.9) | -5.5 (0.7) | 23.9 (2.9) | -4.4 (0.6) | – | – | 608.3 (3.9) | – |
| ROME | – | 99.4 (0.5) | 88.6 (1.6) | 80.2 (2.7) | 29.1 (2.4) | – | – | 592.2 (4.7) | – |
| *WikiBio (306 edits)* | | | | | | | | | |
| GPT-2 XL | – | – | – | – | – | – | – | – | – |
| ROME | – | – | – | – | – | – | – | – | – |
| *WikiData_recent (1,264 edits)* | | | | | | | | | |
| GPT-2 XL | – | – | – | – | – | – | – | – | – |
| ROME | – | – | – | – | – | – | – | – | – |

A dash means the dataset lacks a field that the metric needs:
- **ES, EM, PS, PM** compare the new answer with the old true answer. zsRE has none (ROME's loader uses a placeholder), and WikiData_recent's facts are new. WikiBio has no old continuation and no paraphrases.
- **NS and NM** need prompts about other subjects that share the relation. Only CounterFact has them.
- **RS** needs reference texts, which only CounterFact has. **GE** was computed for CounterFact and WikiData_counterfact only.
- **S** combines ES, PS, and NS, so it exists only for CounterFact.

For all five datasets with real numbers, see the extended Table 1 (Section 3.1), which uses token accuracy.

### 4.1 Causal tracing on WikiData_counterfact (66 facts)

**Selection.** Of 819 distinct prompts, an AI assistant labeled whether GPT-2 XL's own top next token was an answer (knowledge) or filler such as a quotation mark. We kept the 66 clear knowledge cases and traced the model's own predicted token, **whether or not it was true**. Of these, 34 are true, 30 false, and 2 borderline. This differs from the paper, whose code keeps only facts the model predicts correctly. The 34 true facts are the closest comparison.

**Results at noise 0.1**, the same setting as Section 3.3:

![66 facts, Figure 2 layout](figures/wcf66_noise0.1_figure2.png)

![66 facts, Figure 7 layout](figures/wcf66_noise0.1_figure7.png)

| Group | n | Total effect | Hidden peak | MLP peak, all layers | MLP best in layers 10–24 | Attention peak |
|---|---|---|---|---|---|---|
| Paper's facts | 1,208 | 18.14 | 8.65 (L14) | 6.41 (L16) | 6.41 (L16) | 1.58 (L0) |
| All | 66 | 7.83 | 6.45 (L12) | 4.28 (L16) | 4.28 (L16) | 1.85 (L2) |
| True only | 34 | 7.12 | 7.49 (L12) | 6.13 (L11) | 6.13 (L11) | 2.24 (L2) |
| False only | 30 | 7.33 | 5.08 (L12) | 2.95 (L1) | 2.60 (L17) | 1.43 (L2) |
| Citizenship template | 32 | 3.94 | 4.79 (L12) | 4.07 (L19) | 4.07 (L19) | 1.50 (L17) |
| Other 17 templates | 34 | 11.48 | 8.07 (L15) | 6.28 (L2) | 4.85 (L16) | 2.86 (L1) |

**Results at the repository's default noise (0.1346):**

| Group | n | Total effect | Hidden peak | MLP peak, all layers | MLP best in layers 10–24 | Attention peak |
|---|---|---|---|---|---|---|
| Paper's facts | 1,208 | 22.88 | 9.50 (L13) | 5.65 (L17) | 5.65 (L17) | 1.39 (L0) |
| All | 66 | 11.96 | 8.71 (L13) | 4.99 (L1) | 4.96 (L17) | 1.88 (L1) |
| True only | 34 | 13.38 | 11.92 (L13) | 7.54 (L16) | 7.54 (L16) | 2.85 (L1) |
| False only | 30 | 9.01 | 5.18 (L13) | 2.24 (L18) | 2.24 (L18) | 1.08 (L5) |
| Citizenship template | 32 | 7.19 | 6.15 (L12) | 4.41 (L19) | 4.41 (L19) | 1.22 (L17) |
| Other 17 templates | 34 | 16.44 | 11.12 (L13) | 7.79 (L5) | 5.79 (L15) | 2.72 (L2) |

- **The hidden-state peak persists.** It is in layers 12 to 15 in every group at both noise levels.
- **MLP above attention persists** in every group at both noise levels.
- **A distinct mid-layer MLP peak is only partly supported.** Over all 66 facts it is at layer 16 (noise 0.1), or tied between layers 1 and 17 (noise 0.1346). Outside the citizenship template the MLP peak is early at both noise levels (layers 2 and 5). Samples are small, and MLP peak layers are unstable under bootstrap.
- A peak can exceed its group's total effect, because restoring a state can raise the probability above the clean run's.
- In the figures, the "first subsequent" and "last" rows look alike because many prompts have few tokens after the subject. "Middle" rows average only facts whose subject has middle tokens.

### 4.2 ROME on WikiData_counterfact (819 edits)

| Metric | n | Before EM | After EM | Before token acc. | After token acc. |
|---|---|---|---|---|---|
| Efficacy | 819 | 0.00 | **90.48** | 17.96 | 96.85 |
| Paraphrase | 819 | 0.00 | **27.59** | 18.61 | 59.46 |
| Alias: all | 641 | 0.18 | 32.10 | 29.03 | 56.50 |
| Alias: extends the original name | 75 | 0.00 | **49.78** | 28.78 | 70.16 |
| Alias: same last token | 500 | 0.00 | 45.47 | 28.91 | 67.23 |
| Alias: different last token | 398 | 0.42 | **11.38** | 29.09 | 40.84 |
| Reverse questions | 143 | 0.00 | **0.00** | 28.09 | 27.94 |
| Other facts about the subject | 810 | 4.32 | 1.97 | 48.18 | 41.00 |

| CounterFact-style metric | Before | After |
|---|---|---|
| Efficacy, new > old | 24.42 | 99.39 |
| Paraphrase, new > old | 23.93 | 80.22 |
| Fluency (n-gram entropy ×100) | 608.27 | 592.21 |

- **Paraphrase depends on the criterion:** 80.2% by new > old, but 27.6% must produce the complete answer.
- **Aliases work mainly when they share the edited token.** Sharing the last token gives 45.5%, a different last token 11.4%. The alias categories overlap: name-extending aliases normally share the last token.
- **Reverse questions never succeed,** which directly supports the one-directional limitation the paper admits.
- **Other facts are disturbed.** Only 43.4% of predicted tokens stay unchanged. Among the few facts answered correctly before the edit, 17.95% stay correct (221 records). GPT-2 XL knew few of these facts, so the token measures are better supported. Over all 5,486 prompts (full set), 199 went from correct to wrong and 61 from wrong to correct.

### 4.3 ROME on WikiData_recent (1,264 edits)

"Known" means GPT-2 XL produced the exact target before the edit.

| Metric | All (1,264) | Known (33) | Unknown (1,231) |
|---|---|---|---|
| Efficacy EM, before → after | 2.61 → 97.94 | 100 → 100 | 0.00 → **97.89** |
| Paraphrase EM, before → after | 1.58 → 51.82 | 33.33 → 72.73 | 0.73 → **51.26** |
| Other facts, token acc., before → after | 41.80 → 42.69 | 53.02 → 55.12 | 41.48 → 42.35 |
| Other facts, predicted tokens unchanged | 38.88 | 45.82 | 38.68 |
| Other facts kept, among correct before | 26.64 (n=147) | 25.00 (n=4) | 26.69 (n=143) |
| Leak: other subject's answer became the new fact | **0.09** | 0.00 | 0.10 |

- ROME inserts facts the model did not know, and complete-answer leakage is negligible: 12 of 12,133 prompts (full set).
- Average accuracy on other facts hides real change. It is stable, yet only 39% of predicted tokens are unchanged. Over 5,363 prompts (full set), 114 went from correct to wrong and 231 from wrong to correct.
- The known group is too small (33) for firm conclusions.

### 4.4 ROME on WikiBio: token-position sweep (306 edits)

| Edit position | After EM | After token acc. [95% CI] | Paired difference vs last subject token | Other facts, tokens unchanged |
|---|---|---|---|---|
| First subject token | 5.88 | 60.72 [58.91, 62.60] | −21.46 [−23.25, −19.52] | 95.55 |
| Last subject token (paper) | 20.59 | 82.19 [80.50, 83.87] | reference | 62.52 |
| **First token after subject** | **31.37** | **85.93** [84.26, 87.51] | **+3.74 [2.40, 5.19]** | 96.38 |
| Last prompt token | 24.51 | 76.30 [73.83, 78.70] | −5.89 [−8.20, −3.70] | 99.28 |

Before editing: EM 0.00, token accuracy 49.13. Token accuracy is the main measure, because every token of a long sentence rarely matches.

The first token after the subject is best on both measures and preserves more than the last subject token (96.4% vs 62.5% unchanged). That preservation figure compares predictions before and after the edit; it is not accuracy, since GPT-2 XL almost never knew these facts (EM 0.82%). The edit may also barely affect other prompts if the edited position's input does not recur there.

### 4.5 Prior knowledge (before editing)

| Dataset | n | EM | Token acc. | Answer tested |
|---|---|---|---|---|
| CounterFact | 7,500 | 10.25 | 10.25 | true answer (one token) |
| zsRE | 10,000 | 0.00 | 22.20 | dataset answer |
| WikiData_recent | 1,264 | 2.61 | 28.90 | edit target |
| WikiData_counterfact | 839 | 2.74 | 31.40 | original answer |

**The zsRE exact-match value does not show a lack of knowledge.** Its prompts are bare questions, and in 9,983 of 10,000 cases the model's first predicted token is a line break. EM cannot measure its knowledge with this format. Formatting may also lower the other rows.

## 5. Deviations and limitations

1. **WikiData_counterfact lacks fields for some paper metrics.** There are no neighborhood prompts or consistency reference texts, so neighborhood, consistency, and an overall score are not reported.
2. **Alias and reverse tests cover part of the data.** Aliases exist for 641 and reverse questions for 143 of the 819 distinct records.
3. **Leak test sampling.** Each edit is tested on up to 10 other subjects with the same template (seed 0).
4. **Last prompt token.** The original code uses index −1, which can point to an answer token or padding. We changed it to the prompt's real last token in the extension code, for this position only. The paper's results use the last subject token and are unaffected.
5. **Tracing labels.** One reviewer (an AI assistant) labeled the 819 predictions with no second annotator. 637 cases with a filler first token were labeled from that token alone. The sample is small and 32 of 66 facts share one template.
6. **No fixed seed** for the editing runs, as in the original code. Each was run once, so run-to-run variation is not measured. CounterFact runs were split between two workers (for ROME, with different random context templates). Tracing was also split among workers.
7. **Baselines.** Only the best baseline per table was run. MEND-zsRE uses the authors' released checkpoint (checksum in `review/`) and the ordering fix in Section 3.1. The fix assumes the stored order is the configuration order, which the recovered results support.
8. **zsRE loader.** It ignores the size limit, so the job stopped after 10,000 cases and was summarized with that limit.
9. **Environment.** A newer torch replaces the original torch.
10. **Reported intervals** cover sampling over records only. The 66-fact tracing intervals are wide (see `review/trace_summary.txt`).

## 6. Files

`README.md` gives the commands. Summaries behind every table are in `review/`. CSV files:
- `review/table1_extended.csv`, `review/table4_extended.csv`: Tables 1 and 4 (mean and 95% interval)
- `review/table1_datasets.csv`, `review/table4_datasets.csv`: the all-dataset tables
- `review/causal_tracing.csv`: tracing peaks for every group and noise level
- `review/results_extensions.csv`: every extension metric, full and deduplicated
- `review/per_case/`: one row per edit or traced fact, for every run (see `README.md`)
- `review/wcf_predictions.csv`, `review/wcf_labels_proposed.csv`: predictions and labels for the 66-fact selection
