# What was fixed when

The package holds analyses made at different points. They should not be read as equally confirmatory.

| Tier | Files | When written | What was already known | Status |
|---|---|---|---|---|
| 1. Frozen analysis | `code/core.py`, `code/analysis.py`, `code/load.py` | Hashed 21 Dec 2026, 10:20 UTC (`code/FROZEN_HASHES.txt`) | The ratings existed (October 2026). The code had been run on the screening sample. For the held-out sample, only the overall overlap statistic had been computed. | Screening results: exploratory. Held-out results: replication run with frozen code. |
| 2. Post-freeze additions | `code/addendum.py`, `code/revision.py`, `code/figures.py` | 21-22 Dec 2026, after tier 1 was run | All tier 1 results | Post hoc. Released in v1.0.0. |
| 3. Post hoc checks | `posthoc/robustness_checks.py`, `posthoc/relief.py` | 22 Dec 2026, after tiers 1 and 2 | All tier 1 and 2 results for both samples | Post hoc and exploratory. Added in v1.1.0. Reported in Section 4.8 of the paper. |
| Supplementary | `posthoc/supplementary_values.py` | 22 Dec 2026 | All of the above | Recomputes descriptive values that the paper reports but the v1.0.0 scripts did not write out. Tests nothing new. |

Notes

- None of the analyses was preregistered on a public registry. This paper's hypotheses were specified after the ratings were collected.
- Nothing in tiers 1 and 2 changed between v1.0.0 and v1.1.0: every file in `code/`, and every file in `results/screening`, `results/held_out`, `results/screening12` and `results/revision`, is byte-identical.
- For tier 3, the measures were written down in each script before it was first run, but by then the main results were known. Relief rates by selection class were already part of the tier 1 output. Every check that was run is reported, including the null results.
- Version 1.0.0 stays available at https://doi.org/10.5281/zenodo.25503893.
