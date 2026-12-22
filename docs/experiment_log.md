# Experiment log

All numbers are 5-fold validation ROC-AUC on the training set unless stated. Every tuning trial is in `results/exp3_all_trials.csv`.

| # | Trial | Result | Decision |
|---|---|---|---|
| 0 | Add semester 2 columns (LR) | 0.876 -> 0.902 | Rejected: unknown at prediction time (leakage) |
| 0 | Add debt / fees columns (LR) | 0.876 -> 0.896 | Rejected: recording date undocumented, possible leakage |
| 0 | Add gender, nationality, parents (LR) | 0.876 -> 0.882 | Rejected: small gain, sensitive data |
| 1 | KNN raw / standard / min-max | 0.773 / 0.795 / 0.734 | Standard scaling. **Min-max was worse than raw** |
| 1 | SVM raw / standard / min-max | 0.830 / 0.868 / 0.849 | Standard scaling |
| 1 | Decision tree (control) | 0.709 / 0.709 / 0.710 | Scaling is irrelevant to trees, as expected |
| 2 | KNN, SelectKBest k=20 | 0.795 -> 0.816 | Helps default KNN (fewer noisy dimensions) |
| 2 | LR, SelectKBest k=20 / PCA 95% | 0.876 -> 0.869 / 0.866 | **Unsuccessful**: keep all features |
| 2 | RF, SelectKBest k=20 / PCA 95% | 0.866 -> 0.853 / 0.849 | **Unsuccessful**: keep all features |
| 3 | KNN K=1 | train 1.000, validation 0.700 | Overfitting |
| 3 | Tree depth 1 / 20 | validation 0.759 / 0.708 (train 0.759 / 1.000) | Underfitting / overfitting |
| 3 | Naive Bayes tuned | 0.805 | **Weakest model**; best smoothing is at the edge of the grid |
| 4 | Threshold 0.50 (LR) | cost 0.668, recall 0.615 | **Unsuccessful**: barely beats flagging everybody (0.679) |
| 4 | Threshold 0.17 (LR) | cost 0.418, recall 0.892 | Chosen. RF (0.431) and SVM (0.420) are practically tied |
| final | LR on the test set | AUC 0.890, recall 0.891, precision 0.549, cost 0.410 | Reported once; model not changed afterwards |

Technical notes:
- `LogisticRegression(C=...)` is deprecated in scikit-learn 1.10, so the code uses `alpha = 1/C`. Results were identical.
- On the test set RF had a slightly lower cost (0.395). We did not switch: that would be selecting a model on the test set.
