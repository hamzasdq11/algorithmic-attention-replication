# Changelog

## 1.1.0 (22 December 2026)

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
