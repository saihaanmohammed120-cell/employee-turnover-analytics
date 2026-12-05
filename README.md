# Employee Turnover Analytics | When a good score is misleading

A reproducible **synthetic-data** experiment inspired by an employee attrition course project. The experiments use a seeded synthetic generator. No course files, real employee data, or LMS submission content are included. Not for employment decisions.

## What happened in the seeded run

| Check | Result |
|---|---|
| Ordinary row split | 369 exact-feature profiles crossed partitions |
| Grouped split | Zero profile overlaps; 400 unique historical test profiles |
| Same test, same Random Forest recipe | Average precision 0.400 with clean repeats vs 0.937 with intentionally leaked copies (invalid) |
| Independently generated later cohorts | The selected Logistic Regression had AP 0.480 historically, 0.380 under lower turnover, and 0.278 under changed conditions |
| Historical threshold trade-off | Raising the cutoff from 0.50 to development-selected 0.68 cut false flags from 100 to 38 and increased missed positives from 20 to 38 |

AP summarizes precision and recall across thresholds. It is not accuracy and varies with prevalence. The contaminated score is a deliberately exaggerated diagnostic, not an improvement. The drift experiment changes both feature distributions and the relationship to the label. None of these results estimates real employee risk or a causal effect.

![Two-panel comparison showing inflated AP with leakage and fixed-threshold precision and recall across cohorts](evaluation_comparison.png)

## Five-seed SMOTE sensitivity check

On matched group-disjoint test profiles, Logistic Regression without SMOTE averaged AP **0.4997** (range 0.4792–0.5323); with SMOTE it averaged **0.4985** (range 0.4796–0.5378). SMOTE won 3/5 seeds, but its losses were larger than its gains on average. The paired mean difference was **−0.0013 AP**, with a range of −0.0071 to +0.0055. This shows no consistent practical benefit in this simulation, not that SMOTE never helps.

## Reproduce

1. Use Python 3.12 and install the pinned dependencies: `python -m pip install -r requirements.txt`.
2. Open `Employee_Turnover_Analytics_Portfolio.ipynb` in a Jupyter environment and run all cells from a fresh session. No data downloads, secrets, or GPU.
3. Check the displayed table and regenerated PNG. Seeds and split assertions are in the notebook. The packaged outputs and chart use the pinned Python versions. A separate clean Colab CPU run also completed under its preinstalled NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, imbalanced-learn 0.14.2 and Matplotlib 3.10.0. Grouped partitions and exact scores differed under that runtime, so use the pinned versions for the README numbers. See below.

The notebook compares a dummy baseline, Logistic Regression, Random Forest, and Gradient Boosting using grouped development folds and fold-local SMOTE. Threshold tuning uses development out-of-fold scores, never the test. For the leakage demonstration, the clean and contaminated training arms have equal added row counts and labels and use exactly the same test population.

References: [grouped splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html), [resampling leakage](https://imbalanced-learn.org/stable/common_pitfalls.html), [threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html).

## Cross-environment check

The fresh Colab run reproduced the direction of the leakage experiment (AP **0.394 clean vs 0.903 deliberately contaminated**, compared with **0.400 vs 0.937** in the pinned run) and the zero-overlap grouped split. Colab’s five-seed mean AP was 0.4575 without SMOTE and 0.4542 with it; SMOTE won 1/5 seeds, versus 3/5 in the pinned run, yet neither environment showed a worthwhile average gain in this particular simulation. These are distinct environments and scores; do not mix them.
