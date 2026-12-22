# Student Early-Warning Decision Support

Data Mining & Machine Learning semester project, An-Najah National University.

- **Decision:** at the end of semester 1, which students should an academic advisor contact?
- **User:** academic advisor. **Target:** 1 = Dropout, 0 = Graduate or still Enrolled.
- **Cost of errors (assumption):** missed dropout (FN) = 5, unnecessary contact (FP) = 1.
- **Data:** [UCI 697, Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), 4,424 students. See [data dictionary](docs/data_dictionary.md).

## Setup (PowerShell, inside this folder)

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

| Command (prefix `.venv\Scripts\python.exe -m`) | What it does |
|---|---|
| `pytest -q` | tests, including our KNN versus scikit-learn |
| `src.experiments eda` | data checks and data dictionary |
| `src.experiments 0` | leakage / feature availability |
| `src.experiments 1` | raw versus scaled |
| `src.experiments 2` | all features versus selection versus PCA |
| `src.experiments 3` | tuning, underfitting and overfitting |
| `src.experiments 4` | metrics, calibration, threshold, model choice (needs 3) |
| `src.final_eval` | test set, error analysis, robustness, saves the model (needs 4) |
| `src.experiments figures` | coefficient and robustness figures (needs final_eval) |
| `streamlit run app/streamlit_app.py` | the application |

## Code map

| File | Content |
|---|---|
| `src/config.py` | features, seed, error costs |
| `src/data.py` | loading and the fixed 80/20 stratified split |
| `src/knn_scratch.py` | KNN with NumPy |
| `src/models.py` | preprocessing pipeline, classifiers, grids |
| `src/experiments.py` | experiments 0-4, training data only |
| `src/final_eval.py` | the only analysis script that evaluates on the test set |

Results are in `results/`, figures in `reports/figures/`, and the trial history in [docs/experiment_log.md](docs/experiment_log.md).

## Disclosure

The initial code was written with an AI assistant (Claude Code). Individual project by Laith Mustafa.
