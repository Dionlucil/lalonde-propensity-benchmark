# Can observational data recover a randomised job-training effect?

Propensity-score estimates of the effect of the National Supported Work (NSW) programme on 1978 earnings, checked against the randomised result.

**Data.** NSW treated and randomised control workers (Dehejia-Wahba sample, 185 treated, 260 control) and the PSID comparison group (2,490 people), from https://users.nber.org/~rdehejia/data. The notebook downloads them into `data/`.

**Question.** If the randomised controls are replaced by the PSID, can regression adjustment, inverse-probability weighting, doubly robust estimation or propensity matching get back to the randomised estimate of the effect on the treated?

**Results (US dollars, 1978 earnings).**

| Estimate | Value | 95% bootstrap interval |
|---|---|---|
| Randomised benchmark | 1,794 | 558 to 3,161 |
| Naive, NSW treated vs PSID | -15,205 | -16,578 to -13,991 |
| Regression adjustment | 275 | -1,471 to 1,949 |
| Inverse-probability weighting | 2,768 | 680 to 4,332 |
| Doubly robust (AIPW) | 2,685 | 682 to 4,536 |
| Matching, 1 nearest neighbour | 1,637 | -1,263 to 3,848 |

Weighting reduced the largest standardised mean difference from 1.84 to 0.25.

**Caveats.** One dataset and one outcome year. The benchmark is itself an estimate with a wide interval. Overlap is poor: the weighted PSID group has an effective sample size of about 10. Changing the propensity model or restricting to common support moved estimates by up to about $1,000. Ignorability cannot be tested.

**Files.** `lalonde_propensity.ipynb` (analysis with outputs), `build.py` (builds the notebook), `cards.py` and `cards/` (summary images), `figures/`, CSV outputs.

Run: `pip install pandas numpy scipy scikit-learn matplotlib nbconvert`, then `python build.py` and execute the notebook.
