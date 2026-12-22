# Replication package: Algorithmic attention under model uncertainty

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25503892.svg)](https://doi.org/10.5281/zenodo.25503892)

**Version 1.2.0.** See [`CHANGELOG.md`](CHANGELOG.md) for what changed and [`PROVENANCE.md`](PROVENANCE.md) for which analyses were frozen and which were added after the results were known.

Data, code and results for

> Siddiqui, M. H. (2026). *Algorithmic attention under model uncertainty: Evidence from 31 large language models and 344,000 complaint ratings.* Manuscript.

The package recomputes the results of Studies 1–5, the held-out replication, the robustness analyses and the post hoc checks from the model ratings. No model inference is needed: the ratings were collected in October 2026, and this paper analyses them.

Two things are taken as given and not recomputed: which models passed the precursor study's qualification checks (recorded in `code/revision.py` and used for the nested sets of Section 4.6), and the timestamps and hashes in `protocol/`.

## Quick start

```bash
pip install -r requirements.txt
python replicate.py --check
```

The script verifies the frozen code hashes, runs the analysis on both samples and then the post hoc scripts, writes everything to `reproduced/`, and compares the new results with the published ones in `results/`. The two tiers are reported separately. The last step compares 103 numbers printed in the paper (Section 4.8, Table 4 and the other values added in v1.1.0 and v1.2.0) with the computed results. A full run takes about ten minutes on a laptop.

## What is in the package

| Folder | Contents |
|---|---|
| `data/scores_long.csv` | All 344,000 ratings, one row per model × prompt × complaint (see the data dictionary below). |
| `data/complaints.csv` | The 500 complaints: CFPB complaint ID, sample (screening or held-out), product stratum, and whether the company granted relief. No narratives. |
| `data/models.csv` | The 31 models: Hugging Face repository, pinned revision, developer, family, parameters, run, held-out membership, qualification status in the precursor study. |
| `data/prompts.csv` | The 32 prompt templates (16 stems × neutral or rubric wording). `{narrative}` marks where the complaint text was inserted. |
| `data/free_answer/` | Free-text answers of the 12 held-out models on a 50-complaint subset (used for the readout check). |
| `data/raw/` | The per-model score files as written by the scoring runs, zipped: all seven next-token logits and probabilities for digits 1–7, the expected digit, the greedy digit, digit mass, seed and timestamp for every rating. |
| `code/` | The v1.0.0 analysis code, unchanged, with `FROZEN_HASHES.txt`. |
| `posthoc/` | Post hoc scripts added in v1.1.0 and v1.2.0, and the check of printed values. Not part of the frozen analysis. |
| `results/` | The published outputs: `screening`, `held_out`, `screening12` (the 12 held-out models on the screening sample), `revision` (robustness analyses of Sections 4.6 and 4.7 and Appendix C), and `posthoc` (added in v1.1.0 and v1.2.0). |
| `figures/` | `Fig1` to `Fig6` as they appear in the paper (PDF and PNG). `figures/source/` holds what draws them: LaTeX files for the diagrams (Figs. 1, 2 and 6) and `data_figures.py` for the charts (Figs. 3 to 5). `figures/earlier/` keeps the figures released in v1.0.0 and v1.1.0, two of which the paper no longer uses because Tables 3 and 6 give the same results. |
| `protocol/` | The record behind Table 1 of the paper (see below). |
| `scripts/fetch_narratives.py` | Joins the public complaint narratives to `data/complaints.csv` by ID. |

### Data dictionary: `data/scores_long.csv`

| Column | Meaning |
|---|---|
| `sample` | `screening` (31 models, 250 complaints) or `held_out` (12 models, 250 new complaints) |
| `model` | Model key, as in `data/models.csv` |
| `repo_id` | Hugging Face repository |
| `prompt_id` | `sNN_neutral` or `sNN_rubric`, as in `data/prompts.csv` |
| `spec_level`, `paraphrase` | Wording block and stem number of the prompt |
| `complaint_id` | CFPB complaint ID |
| `expected_score` | Σ d·p(d) over the next-token probabilities of the digits 1–7, renormalised; 7 = strongest case for a remedy. This is the score analysed in the paper. |
| `greedy_score` | The most probable digit |
| `digit_mass` | Total probability on the digits 1–7 before renormalising |
| `input_tokens` | Prompt length in tokens |

Screening: 31 models × 32 prompts × 250 complaints = 248,000 ratings. Held-out: 12 models × 32 prompts × 250 complaints = 96,000 ratings.

## How the analysis was frozen

`code/FROZEN_HASHES.txt` holds the SHA-256 hashes of `core.py`, `analysis.py` and `load.py`, taken before these files were run on the held-out sample and the matched 12-model screening subset. `replicate.py` checks the hashes and stops if any file differs. `addendum.py` and `revision.py` were written afterwards and are labelled as post-freeze in their headers and in the paper. The scripts in `posthoc/` were written later still, after all main results were known. [`PROVENANCE.md`](PROVENANCE.md) sets out the full order. The scripts were written for the author's workspace; `replicate.py` redirects their two data paths to `data/` and changes nothing else.

## The protocol record (`protocol/`)

- `freeze_record.csv`: each stage in Table 1 of the paper, with the file frozen, its full SHA-256 hash, and where the hash was recorded. The prompt templates in the frozen prompt file (hash beginning `21b7e52da0e9`) are reproduced verbatim in `data/prompts.csv`.
- `session_records/`: for each of the four scoring runs, the run log written by the scoring kit (start time, software versions, GPUs, model revisions, kit manifest hash and sample hash), the run summary, and the resolved model list.

The run kits themselves are not included because they contain the complaint narratives. Their hashes are listed in `freeze_record.csv`.

## Complaint narratives

The narratives are public in the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), where the CFPB removes personal details before publication. This package does not redistribute them. To attach them:

```bash
python scripts/fetch_narratives.py            # downloads the CFPB bulk file
python scripts/fetch_narratives.py --zip complaints.csv.zip   # or use a local copy
```

The CFPB can withdraw a narrative after publication; the script lists any ID whose narrative is no longer public.

## Software

Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18 and matplotlib 3.11. Any recent versions should work; `scipy.optimize.milp` needs scipy 1.9 or later. Random seeds are fixed in the code (20261221 to 20261226, and 1 for the random panels in `scarcity_floor.py`).

## Licences

- Data, results, figures and documentation: [CC BY 4.0](LICENSE-DATA.md).
- Code (`code/`, `posthoc/*.py`, `figures/source/`, `figures/earlier/*.py`, `replicate.py`, `scripts/`): [MIT](LICENSE).
- The complaint IDs and product categories come from the CFPB Consumer Complaint Database, a public US government dataset.

## Citation

Please cite the paper and this package:

> Siddiqui, M. H. (2026). *Replication package for: Algorithmic attention under model uncertainty: Evidence from 31 large language models and 344,000 complaint ratings* (Version 1.2.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25503892

This DOI always resolves to the latest version. Each version also has its own DOI, shown on its Zenodo page; version 1.0.0 is https://doi.org/10.5281/zenodo.25503893 and version 1.1.0 is https://doi.org/10.5281/zenodo.25505651. Citation details are also in [`CITATION.cff`](CITATION.cff).

## Contact

Mohammad Hamza Siddiqui, Indian Institute of Management Ranchi. mohammad.hamzasiddiqui24i@iimranchi.ac.in
