# Comparative Data Mining for Imbalanced Road Crash Severity Prediction

Research project for INSE 6180, Concordia University.

This study evaluates machine learning classifiers, imbalance treatments and decision rules for classifying fatal or serious crashes using the 2022 Québec SAAQ accident reports. It is a retrospective crash-severity classification study, not a model of crash occurrence or a causal analysis.

## Data and experimental design

- 108,186 police-reported crashes; 1,397 fatal or serious (1.29%).
- 19 categorical predictors; separate stratified 80/20 splits for binary and three-class tasks (seed 42).
- Nine binary classifier families, with additional weighting, resampling, threshold, soft-voting and extended search experiments.
- Severe-class F1, precision, recall, balanced accuracy, ROC-AUC and average precision (AP); macro F1 for multiclass decisions.
- Grouped SHAP analysis for the selected binary XGBoost model.

## Reported results

| Classifier | Severe F1 | AP |
|---|---:|---:|
| XGBoost | 0.2449 | 0.1301 |
| CatBoost | 0.2336 | 0.1189 |
| LightGBM | 0.2218 | 0.1293 |
| Logistic Regression | 0.2090 | 0.1156 |
| Balanced Random Forest | 0.1836 | 0.1117 |
| Decision Tree | 0.1801 | 0.0830 |
| EasyEnsemble | 0.1780 | 0.0956 |
| RUSBoost | 0.1628 | 0.0659 |
| SVM (RBF) | 0.1333 | 0.0616 |

The selected XGBoost operating point identified 78 of 279 severe test crashes, with 280 false positives. The multiclass macro F1 increased from 0.4276 to 0.4962 using refined decision weights. These are archived results from the original analysis.

![Classifier comparison](figures/fig01_classifier_comparison.png)

## Repository contents

- `notebooks/crash_severity_analysis.ipynb` — analysis notebook.
- `run_analysis.py` — equivalent Python script.
- `results/` — aggregate results from the original experiments.
- `figures/` — four archived figures.
- `data/README.md` — source, attribution and input file instructions.
- `requirements.txt` — recorded versions of the core Python packages (not a complete environment lockfile).

## Reproducing the analysis

1. Obtain `Rapport_Accident_2022.csv` from the [official SAAQ dataset page](https://www.donneesquebec.ca/recherche/dataset/rapports-d-accident/resource/be702e5c-a25e-421e-b00d-0360c73525f1). Place the unmodified CSV in `data/`.
2. With Python 3.13.9, create a virtual environment from the repository root and install dependencies.

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   On Linux/macOS:

   ```bash
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. Run from the repository root:

   ```bash
   python run_analysis.py
   ```

   Alternatively, open `notebooks/crash_severity_analysis.ipynb` in JupyterLab, restart its kernel and run the cells in order. The notebook resolves the dataset relative to the current folder or the project data folder.

4. Regenerated tables and local row-level predictions are written to `outputs/`, models to `models/`, and generated figures to `figures/final_report/`. These generated files are excluded from version control. Archived results and figures remain unchanged.

The original environment uses Python 3.13.9 (64-bit Windows, Anaconda). Core package versions are recorded in `requirements.txt`; IPython, JupyterLab and transitive dependencies are not pinned. Search and resampling experiments are computationally intensive, particularly SVM and SMOTEN. Results may vary across environments; input row-count and test-index checks are included. Archived results are provided for comparison with regenerated outputs. The notebook and Python script are distributed with matching analysis code. Syntax checks have been completed, but full independent execution verification remains pending.

## Methodological notes

The fixed XGBoost imbalance experiment selects its threshold using an internal holdout subset; the main tuned classifiers use out-of-fold predictions. The primary one-hot encoder in the original advanced-model workflow is fitted on the full training set before cross-validation; the final conventional benchmark pipelines fit their encoders inside folds. These procedures differ across model families. Hyperparameter search budgets differ between model families, and the same test set is used to compare completed binary configurations. Rankings should be interpreted in that context. Independent temporal and geographical validation is needed.

Historical output column names containing `PR_AUC` or `PR-AUC` denote average precision, calculated with `average_precision_score`. They do not denote trapezoidal integration of the PR curve.

## Data attribution

Société de l'assurance automobile du Québec (SAAQ), *Rapports d'accident, 2022*, Données Québec. The official source identifies the data licence as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original dataset is not redistributed here. See `data/README.md`.

A code licence has not been specified.
