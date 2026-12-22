# What was fixed when

The package holds analyses made at different points. They should not be read as equally confirmatory.

| Tier | Files | When written | What was already known | Status |
|---|---|---|---|---|
| 1. Frozen analysis | `code/core.py`, `code/analysis.py`, `code/load.py` | Hashed 21 Dec 2026, 10:20 UTC (`code/FROZEN_HASHES.txt`) | The ratings existed (October 2026). The code had been run on the screening sample. For the held-out sample, only the overall overlap statistic had been computed. | Screening results: exploratory. Held-out results: replication run with frozen code. |
| 2. Post-freeze additions | `code/addendum.py`, `code/revision.py`, `code/figures.py` | 21-22 Dec 2026, after tier 1 was run | All tier 1 results | Post hoc. Released in v1.0.0. |
| 3. Post hoc checks | `posthoc/robustness_checks.py`, `posthoc/relief.py` | 22 Dec 2026, after tiers 1 and 2 | All tier 1 and 2 results for both samples | Post hoc and exploratory. Added in v1.1.0. Reported in Section 4.8 of the paper. |
| 3b. Further post hoc checks | `posthoc/scarcity_floor.py` | 22 Dec 2026, after tiers 1 to 3 | All results of tiers 1 to 3 for both samples | Post hoc and exploratory. Added in v1.2.0. Reported as the last two checks of Section 4.8. |
| Supplementary | `posthoc/supplementary_values.py` | 22 Dec 2026 | All of the above | Recomputes descriptive values that the paper reports but the v1.0.0 scripts did not write out. Tests nothing new. |

Notes

- None of the analyses was preregistered on a public registry. This paper's hypotheses were specified after the ratings were collected.
- The paper now states two hypotheses (scarcity, H1, and diversification, H2) and three research questions. Earlier drafts stated the agreement-decision gap as a hypothesis as well. It became a research question because the median rank correlation and the median overlap between models were known before it was written. The analyses themselves did not change.
- Conclusions about H1 and H2 rest on the held-out sample.
- Lemma 2 of the paper was added after all results were known. It is a mathematical statement and does not depend on the data; `scarcity_floor.py` shows how close the computed optimum comes to it.
- Nothing in tiers 1 and 2 changed between v1.0.0 and v1.2.0: every file in `code/`, and every file in `results/screening`, `results/held_out`, `results/screening12` and `results/revision`, is byte-identical.
- For tier 3, the measures were written down in each script before it was first run, but by then the main results were known. Relief rates by selection class were already part of the tier 1 output. Every check that was run is reported, including the null results.
- Version 1.0.0 stays available at https://doi.org/10.5281/zenodo.25503893 and version 1.1.0 at https://doi.org/10.5281/zenodo.25505651.
