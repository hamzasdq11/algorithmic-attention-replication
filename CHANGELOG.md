# Changelog

## 1.2.0 (22 December 2026)

Added
- `posthoc/scarcity_floor.py`, with results in `results/posthoc/scarcity_floor.json`: the last two checks of Section 4.8. The first compares the effect of scarcity with what the models' rank correlations imply. The second compares the exact minimax queue with the floor on worst-case turnover given by Lemma 2 of the paper.
- 27 rows in `posthoc/paper_values.csv` for the numbers these checks add to the paper (103 rows in all).
- `figures/Fig1` to `Fig6`: the figures as they now appear in the paper, and `figures/source/`, which draws them.

Changed
- `replicate.py` also runs the new script.
- The figures of v1.0.0 and v1.1.0 moved to `figures/earlier/`.
- `PROVENANCE.md` records the new analyses and a change of label in the paper.

Unchanged
- All data, all files in `code/`, and all result files of v1.0.0 and v1.1.0.

## 1.1.0 (22 December 2026)

https://doi.org/10.5281/zenodo.25505651

Added
- `posthoc/robustness_checks.py` and `posthoc/relief.py`: the post hoc checks of Section 4.8 (noise, near-ties, small panels, complaint length, relief), with results in `results/posthoc/`.
- `posthoc/supplementary_values.py`: the variance shares (Sections 4 and 5), Table 4, the log-linear fit of Section 4.1 and the digit-mass figures of Section 3.4. The paper reported these, but the v1.0.0 scripts did not write them out.
- `posthoc/check_paper_values.py` and `posthoc/paper_values.csv`: compare 76 numbers printed in the paper with the computed results.
- `PROVENANCE.md`: which analyses were frozen, which were not, and what was known when each was written.
- `figures/conceptual_model.*`: Fig. 1 of the paper.

Changed
- `replicate.py` also runs the post hoc scripts and reports the two tiers separately.
- README: v1.0.0 said that the package reproduces every number in the paper. That was too broad, because the values listed under "Added" had no script. The README now states what is covered and what is not.

Unchanged
- All data, all files in `code/`, and all v1.0.0 result files.

## 1.0.0 (22 December 2026)

First release. https://doi.org/10.5281/zenodo.25503893
