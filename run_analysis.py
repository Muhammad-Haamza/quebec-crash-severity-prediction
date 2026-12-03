# %%
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display
import os

possible_paths = [
    Path("Rapport_Accident_2022.csv"),
    Path("data/Rapport_Accident_2022.csv"),
    Path("../data/Rapport_Accident_2022.csv"),
    Path("notebooks/Rapport_Accident_2022.csv")
]

DATA_PATH = next(
    (path.resolve() for path in possible_paths if path.is_file()),
    None
)

if DATA_PATH is None:
    raise FileNotFoundError("Rapport_Accident_2022.csv not found.")

if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig", low_memory=False)
df.columns = df.columns.str.strip().str.replace('"', '', regex=False)

y = (
    df["GRAVITE"].astype("string").str.strip().str.lower()
    .str.contains(r"mortel|grave|fatal|serious", regex=True, na=False)
    .astype(int)
)

assert len(df) == 108186
assert y.sum() == 1397

Path("outputs").mkdir(exist_ok=True)

print("Dataset loaded successfully.")
print("Dataset dimensions:", df.shape)
print("Total crashes:", len(df))
print("Severe crashes:", y.sum())

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

df.columns = (
    df.columns
    .str.strip()
    .str.replace('"', '', regex=False)
)

print("Cleaned columns:")
print(df.columns.tolist())

predictors = [
    "MS_ACCDN",
    "HR_ACCDN",
    "JR_SEMN_ACCDN",
    "NB_VEH_IMPLIQUES_ACCDN",
    "REG_ADM",
    "VITESSE_AUTOR",
    "CD_GENRE_ACCDN",
    "CD_ETAT_SURFC",
    "CD_ECLRM",
    "CD_ENVRN_ACCDN",
    "CD_CATEG_ROUTE",
    "CD_ASPCT_ROUTE",
    "CD_LOCLN_ACCDN",
    "CD_CONFG_ROUTE",
    "CD_COND_METEO",
    "IND_AUTO_CAMION_LEGER",
    "IND_VEH_LOURD",
    "IND_MOTO_CYCLO",
    "IND_VELO"
]

missing_cols = [c for c in predictors if c not in df.columns]

if missing_cols:
    raise ValueError(f"Still missing columns: {missing_cols}")

print("\nAll 19 predictors found.")

X_cat = df[predictors].copy()

# Missing-value category
X_cat = X_cat.fillna("Missing").astype(str)

print("Predictor matrix shape:", X_cat.shape)

X_train_cat, X_test_cat, y_train, y_test = train_test_split(
    X_cat,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nTraining set:")
print(y_train.value_counts().sort_index())

print("\nTest set:")
print(y_test.value_counts().sort_index())

assert len(y_train) == 86548
assert len(y_test) == 21638

assert (y_train == 0).sum() == 85430
assert (y_train == 1).sum() == 1118

assert (y_test == 0).sum() == 21359
assert (y_test == 1).sum() == 279

try:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )
except TypeError:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=True
    )

X_train = encoder.fit_transform(X_train_cat)
X_test = encoder.transform(X_test_cat)

print("\nEncoded training shape:", X_train.shape)
print("Encoded test shape:", X_test.shape)

print("\nPreprocessing complete.")

# %%
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

n_negative = (y_train == 0).sum()
n_positive = (y_train == 1).sum()

scale_pos_weight = n_negative / n_positive

print("Non-fatal training cases:", n_negative)
print("Fatal/serious training cases:", n_positive)
print(f"scale_pos_weight: {scale_pos_weight:.4f}")

print("\nTraining weighted XGBoost...")

xgb_weighted = XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1
)

xgb_weighted.fit(X_train, y_train)

y_prob_weighted = xgb_weighted.predict_proba(X_test)[:, 1]

y_pred_weighted = (y_prob_weighted >= 0.50).astype(int)

accuracy = accuracy_score(y_test, y_pred_weighted)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_weighted
)

precision = precision_score(
    y_test,
    y_pred_weighted,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_weighted,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_weighted,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_weighted
)

pr_auc = average_precision_score(
    y_test,
    y_prob_weighted
)

cm = confusion_matrix(
    y_test,
    y_pred_weighted
)

print("\nweighted XGBoost:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

ros = RandomOverSampler(random_state=42)

X_train_ros, y_train_ros = ros.fit_resample(
    X_train,
    y_train
)

print("Original training distribution:")
print(y_train.value_counts().sort_index())

print("\nAfter random oversampling:")
print(y_train_ros.value_counts().sort_index())

print("\nOriginal training size:", len(y_train))
print("Oversampled training size:", len(y_train_ros))

print("\nTraining XGBoost with random oversampling...")

xgb_ros = XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_ros.fit(
    X_train_ros,
    y_train_ros
)

y_prob_ros = xgb_ros.predict_proba(X_test)[:, 1]

y_pred_ros = (
    y_prob_ros >= 0.50
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_ros
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_ros
)

precision = precision_score(
    y_test,
    y_pred_ros,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_ros,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_ros,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_ros
)

pr_auc = average_precision_score(
    y_test,
    y_prob_ros
)

cm = confusion_matrix(
    y_test,
    y_pred_ros
)

print("\nXGBoost + Random Oversampling:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
from imblearn.over_sampling import SMOTEN
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# SMOTEN before encoding
smoten = SMOTEN(
    random_state=42,
    k_neighbors=5
)

print("Applying SMOTEN...")

X_train_smoten_cat, y_train_smoten = smoten.fit_resample(
    X_train_cat,
    y_train
)

print("\nOriginal training distribution:")
print(y_train.value_counts().sort_index())

print("\nAfter SMOTEN:")
print(y_train_smoten.value_counts().sort_index())

print("\nOriginal training size:", len(y_train))
print("SMOTEN training size:", len(y_train_smoten))

# Reuse training encoder
X_train_smoten = encoder.transform(
    X_train_smoten_cat
)

print("\nEncoded SMOTEN training shape:", X_train_smoten.shape)
print("Test shape:", X_test.shape)

print("\nTraining XGBoost with SMOTEN...")

xgb_smoten = XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_smoten.fit(
    X_train_smoten,
    y_train_smoten
)

y_prob_smoten = xgb_smoten.predict_proba(X_test)[:, 1]

y_pred_smoten = (
    y_prob_smoten >= 0.50
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_smoten
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_smoten
)

precision = precision_score(
    y_test,
    y_pred_smoten,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_smoten,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_smoten,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_smoten
)

pr_auc = average_precision_score(
    y_test,
    y_prob_smoten
)

cm = confusion_matrix(
    y_test,
    y_pred_smoten
)

print("\nXGBoost + SMOTEN:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)
from xgboost import XGBClassifier

# Holdout threshold selection
X_train_main_cat, X_val_cat, y_train_main, y_val = train_test_split(
    X_train_cat,
    y_train,
    test_size=0.20,
    stratify=y_train,
    random_state=42
)

print("Main training distribution:")
print(y_train_main.value_counts().sort_index())

print("\nValidation distribution:")
print(y_val.value_counts().sort_index())

try:
    from sklearn.preprocessing import OneHotEncoder

    encoder_threshold = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )

except TypeError:

    encoder_threshold = OneHotEncoder(
        handle_unknown="ignore",
        sparse=True
    )

X_train_main = encoder_threshold.fit_transform(X_train_main_cat)
X_val = encoder_threshold.transform(X_val_cat)

print("\nTraining validation model...")

xgb_threshold_val = XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_threshold_val.fit(
    X_train_main,
    y_train_main
)

y_val_prob = xgb_threshold_val.predict_proba(X_val)[:, 1]

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_val,
    y_val_prob
)

# Precision and recall have one extra element
precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_index = np.argmax(f1_vals)
best_threshold = thresholds[best_index]

print(f"\nBest validation threshold: {best_threshold:.6f}")
print(f"Validation precision: {precision_vals[best_index]:.4f}")
print(f"Validation recall: {recall_vals[best_index]:.4f}")
print(f"Validation F1: {f1_vals[best_index]:.4f}")

print("\nTraining final XGBoost on full training set...")

xgb_threshold = XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_threshold.fit(
    X_train,
    y_train
)

y_prob_threshold = xgb_threshold.predict_proba(X_test)[:, 1]

y_pred_threshold = (
    y_prob_threshold >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_threshold
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_threshold
)

precision = precision_score(
    y_test,
    y_pred_threshold,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_threshold,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_threshold,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_threshold
)

pr_auc = average_precision_score(
    y_test,
    y_prob_threshold
)

cm = confusion_matrix(
    y_test,
    y_pred_threshold
)

print("\nXGBoost + Threshold Moving:")
print(f"Selected threshold: {best_threshold:.6f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
y_pred_current_baseline = (
    y_prob_threshold >= 0.50
).astype(int)

baseline_accuracy = accuracy_score(
    y_test,
    y_pred_current_baseline
)

baseline_balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_current_baseline
)

baseline_precision = precision_score(
    y_test,
    y_pred_current_baseline,
    zero_division=0
)

baseline_recall = recall_score(
    y_test,
    y_pred_current_baseline,
    zero_division=0
)

baseline_f1 = f1_score(
    y_test,
    y_pred_current_baseline,
    zero_division=0
)

baseline_roc_auc = roc_auc_score(
    y_test,
    y_prob_threshold
)

baseline_pr_auc = average_precision_score(
    y_test,
    y_prob_threshold
)

baseline_cm = confusion_matrix(
    y_test,
    y_pred_current_baseline
)

print("Baseline XGBoost:")
print(f"Accuracy: {baseline_accuracy:.4f}")
print(f"Balanced accuracy: {baseline_balanced_acc:.4f}")
print(f"Fatal/serious precision: {baseline_precision:.4f}")
print(f"Fatal/serious recall: {baseline_recall:.4f}")
print(f"Fatal/serious F1: {baseline_f1:.4f}")
print(f"ROC-AUC: {baseline_roc_auc:.4f}")
print(f"PR-AUC: {baseline_pr_auc:.4f}")

print("\nConfusion matrix:")
print(baseline_cm)

# %%
from xgboost import XGBClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

xgb_tune = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

param_distributions = {
    "n_estimators": [200, 300, 500, 700, 1000],
    "max_depth": [3, 4, 5, 6, 8, 10],
    "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.10],
    "min_child_weight": [1, 3, 5, 7],
    "gamma": [0, 0.1, 0.3, 0.5],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=xgb_tune,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    return_train_score=False
)

print("Starting XGBoost hyperparameter tuning...")
print("10 parameter combinations x 3 folds = 30 model fits\n")

search.fit(
    X_train,
    y_train
)

print("\nBest hyperparameters:")

for key, value in search.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search.best_score_:.4f}"
)

best_xgb = search.best_estimator_

print("\nTuning complete.")

# %%
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

tuned_xgb = clone(best_xgb)

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Generating out-of-fold probabilities for threshold tuning...")

oof_prob = cross_val_predict(
    tuned_xgb,
    X_train,
    y_train,
    cv=cv_threshold,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)
best_threshold_tuned = thresholds[best_idx]

print("\nBest OOF threshold:")
print(f"Threshold: {best_threshold_tuned:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

print("\nTraining final tuned XGBoost on full training set...")

tuned_xgb.fit(
    X_train,
    y_train
)

y_prob_tuned = tuned_xgb.predict_proba(X_test)[:, 1]

y_pred_default = (
    y_prob_tuned >= 0.50
).astype(int)

print("\nTUNED XGBOOST - DEFAULT THRESHOLD 0.50")

print(f"Accuracy: {accuracy_score(y_test, y_pred_default):.4f}")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_default):.4f}"
)
print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_default, zero_division=0):.4f}"
)
print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_default, zero_division=0):.4f}"
)
print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_default, zero_division=0):.4f}"
)
print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_tuned):.4f}"
)
print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_tuned):.4f}"
)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred_default))

y_pred_tuned_threshold = (
    y_prob_tuned >= best_threshold_tuned
).astype(int)

print("\nTUNED XGBOOST + TUNED THRESHOLD")

print(f"Threshold: {best_threshold_tuned:.6f}")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, y_pred_tuned_threshold):.4f}"
)
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_tuned_threshold):.4f}"
)
print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_tuned_threshold, zero_division=0):.4f}"
)
print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_tuned_threshold, zero_division=0):.4f}"
)
print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_tuned_threshold, zero_division=0):.4f}"
)
print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_tuned):.4f}"
)
print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_tuned):.4f}"
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred_tuned_threshold
    )
)

# %%
import numpy as np

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

n_negative = (y_train == 0).sum()
n_positive = (y_train == 1).sum()

scale_pos_weight = n_negative / n_positive

print(f"scale_pos_weight: {scale_pos_weight:.4f}")

xgb_tuned_weighted = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.08,
    min_child_weight=3,
    gamma=0.3,
    subsample=0.8,
    colsample_bytree=0.7,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating OOF probabilities...")

oof_prob_weighted = cross_val_predict(
    xgb_tuned_weighted,
    X_train,
    y_train,
    cv=cv_threshold,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_weighted
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)
best_threshold_weighted = thresholds[best_idx]

print("\nBest weighted OOF threshold:")
print(f"Threshold: {best_threshold_weighted:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

print("\nTraining final tuned weighted XGBoost...")

xgb_tuned_weighted.fit(
    X_train,
    y_train
)

y_prob_tuned_weighted = (
    xgb_tuned_weighted.predict_proba(X_test)[:, 1]
)

y_pred_tuned_weighted = (
    y_prob_tuned_weighted >= best_threshold_weighted
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_tuned_weighted
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_tuned_weighted
)

precision = precision_score(
    y_test,
    y_pred_tuned_weighted,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_tuned_weighted,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_tuned_weighted,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_tuned_weighted
)

pr_auc = average_precision_score(
    y_test,
    y_prob_tuned_weighted
)

cm = confusion_matrix(
    y_test,
    y_pred_tuned_weighted
)

print("\nTUNED XGBOOST + CLASS WEIGHTING + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_weighted:.6f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
import numpy as np

from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Resample within training folds
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob_ros = np.zeros(len(y_train))

print("Generating OOF probabilities with random oversampling...")

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):

    X_tr = X_train[train_idx]
    X_val = X_train[val_idx]

    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    ros = RandomOverSampler(random_state=42)

    X_tr_ros, y_tr_ros = ros.fit_resample(
        X_tr,
        y_tr
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.08,
        min_child_weight=3,
        gamma=0.3,
        subsample=0.8,
        colsample_bytree=0.7,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_tr_ros,
        y_tr_ros
    )

    oof_prob_ros[val_idx] = (
        model.predict_proba(X_val)[:, 1]
    )

    print(f"Fold {fold} complete")

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_ros
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)

best_threshold_ros = thresholds[best_idx]

print("\nBest ROS OOF threshold:")
print(f"Threshold: {best_threshold_ros:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

ros_final = RandomOverSampler(
    random_state=42
)

X_train_ros, y_train_ros = ros_final.fit_resample(
    X_train,
    y_train
)

xgb_tuned_ros = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.08,
    min_child_weight=3,
    gamma=0.3,
    subsample=0.8,
    colsample_bytree=0.7,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

print("\nTraining final tuned XGBoost + ROS...")

xgb_tuned_ros.fit(
    X_train_ros,
    y_train_ros
)

y_prob_tuned_ros = (
    xgb_tuned_ros.predict_proba(X_test)[:, 1]
)

y_pred_tuned_ros = (
    y_prob_tuned_ros >= best_threshold_ros
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_tuned_ros
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_tuned_ros
)

precision = precision_score(
    y_test,
    y_pred_tuned_ros,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_tuned_ros,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_tuned_ros,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_tuned_ros
)

pr_auc = average_precision_score(
    y_test,
    y_prob_tuned_ros
)

cm = confusion_matrix(
    y_test,
    y_pred_tuned_ros
)

print("\nTUNED XGBOOST + ROS + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_ros:.6f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
import numpy as np

from imblearn.over_sampling import SMOTEN
from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob_smoten = np.zeros(len(y_train))

print("Generating OOF probabilities with SMOTEN...")

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_train_cat, y_train),
    start=1
):

    X_tr_cat = X_train_cat.iloc[train_idx].copy()
    X_val_cat = X_train_cat.iloc[val_idx].copy()

    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    # Resample before encoding

    smoten = SMOTEN(
        random_state=42,
        k_neighbors=5
    )

    X_tr_smoten_cat, y_tr_smoten = smoten.fit_resample(
        X_tr_cat,
        y_tr
    )


    try:
        fold_encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        )
    except TypeError:
        fold_encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=True
        )

    fold_encoder.fit(X_tr_cat)

    X_tr_smoten = fold_encoder.transform(
        X_tr_smoten_cat
    )

    X_val = fold_encoder.transform(
        X_val_cat
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.08,
        min_child_weight=3,
        gamma=0.3,
        subsample=0.8,
        colsample_bytree=0.7,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_tr_smoten,
        y_tr_smoten
    )

    oof_prob_smoten[val_idx] = (
        model.predict_proba(X_val)[:, 1]
    )

    print(f"Fold {fold} complete")

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_smoten
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)

best_threshold_smoten = thresholds[best_idx]

print("\nBest SMOTEN OOF threshold:")
print(f"Threshold: {best_threshold_smoten:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

smoten_final = SMOTEN(
    random_state=42,
    k_neighbors=5
)

print("\nApplying SMOTEN to full training data...")

X_train_smoten_cat, y_train_smoten = (
    smoten_final.fit_resample(
        X_train_cat,
        y_train
    )
)

print("\nSMOTEN training distribution:")
print(y_train_smoten.value_counts().sort_index())

try:
    encoder_smoten_final = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )
except TypeError:
    encoder_smoten_final = OneHotEncoder(
        handle_unknown="ignore",
        sparse=True
    )

encoder_smoten_final.fit(X_train_cat)

X_train_smoten = encoder_smoten_final.transform(
    X_train_smoten_cat
)

X_test_smoten = encoder_smoten_final.transform(
    X_test_cat
)

xgb_tuned_smoten = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.08,
    min_child_weight=3,
    gamma=0.3,
    subsample=0.8,
    colsample_bytree=0.7,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

print("\nTraining final tuned XGBoost + SMOTEN...")

xgb_tuned_smoten.fit(
    X_train_smoten,
    y_train_smoten
)

y_prob_tuned_smoten = (
    xgb_tuned_smoten.predict_proba(
        X_test_smoten
    )[:, 1]
)

y_pred_tuned_smoten = (
    y_prob_tuned_smoten >= best_threshold_smoten
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_tuned_smoten
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_tuned_smoten
)

precision = precision_score(
    y_test,
    y_pred_tuned_smoten,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_tuned_smoten,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_tuned_smoten,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_tuned_smoten
)

pr_auc = average_precision_score(
    y_test,
    y_prob_tuned_smoten
)

cm = confusion_matrix(
    y_test,
    y_pred_tuned_smoten
)

print("\nTUNED XGBOOST + SMOTEN + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_smoten:.6f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Fatal/serious precision: {precision:.4f}")
print(f"Fatal/serious recall: {recall:.4f}")
print(f"Fatal/serious F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

# %%
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

cat_feature_indices = list(range(X_train_cat.shape[1]))

print("Number of categorical predictors:", len(cat_feature_indices))

cat_base = CatBoostClassifier(
    loss_function="Logloss",
    random_seed=42,
    verbose=0,
    thread_count=1,
    allow_writing_files=False
)

param_distributions = {
    "iterations": [300, 500, 700, 1000],
    "depth": [4, 5, 6, 7, 8],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
    "l2_leaf_reg": [1, 3, 5, 7, 10],
    "random_strength": [0.5, 1, 2, 5],
    "bagging_temperature": [0, 0.5, 1, 2, 5]
}

cv_search = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_cat = RandomizedSearchCV(
    estimator=cat_base,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=cv_search,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("\nStarting CatBoost tuning...")
print("10 parameter combinations x 3 folds = 30 fits\n")

search_cat.fit(
    X_train_cat,
    y_train,
    cat_features=cat_feature_indices
)

print("\nBest CatBoost parameters:")
for key, value in search_cat.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search_cat.best_score_:.4f}"
)

best_cat_params = search_cat.best_params_

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob_cat = np.zeros(len(y_train))

print("\nGenerating CatBoost OOF probabilities...")

for fold, (train_idx, val_idx) in enumerate(
    cv_threshold.split(X_train_cat, y_train),
    start=1
):

    X_tr = X_train_cat.iloc[train_idx]
    X_val = X_train_cat.iloc[val_idx]

    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    model = CatBoostClassifier(
        **best_cat_params,
        loss_function="Logloss",
        random_seed=42,
        verbose=0,
        thread_count=-1,
        allow_writing_files=False
    )

    model.fit(
        X_tr,
        y_tr,
        cat_features=cat_feature_indices
    )

    oof_prob_cat[val_idx] = model.predict_proba(
        X_val
    )[:, 1]

    print(f"Fold {fold} complete")

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_cat
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)
best_threshold_cat = thresholds[best_idx]

print("\nBest CatBoost OOF threshold:")
print(f"Threshold: {best_threshold_cat:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

final_cat = CatBoostClassifier(
    **best_cat_params,
    loss_function="Logloss",
    random_seed=42,
    verbose=0,
    thread_count=-1,
    allow_writing_files=False
)

print("\nTraining final CatBoost...")

final_cat.fit(
    X_train_cat,
    y_train,
    cat_features=cat_feature_indices
)

y_prob_cat = final_cat.predict_proba(
    X_test_cat
)[:, 1]

y_pred_cat = (
    y_prob_cat >= best_threshold_cat
).astype(int)

print("\nCATBOOST + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_cat:.6f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_cat):.4f}")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_cat):.4f}"
)
print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_cat, zero_division=0):.4f}"
)
print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_cat, zero_division=0):.4f}"
)
print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_cat, zero_division=0):.4f}"
)
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_cat):.4f}")
print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_cat):.4f}"
)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred_cat))

# %%
import numpy as np

from lightgbm import LGBMClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

lgbm_base = LGBMClassifier(
    objective="binary",
    random_state=42,
    n_jobs=1,
    verbosity=-1
)

param_distributions = {
    "n_estimators": [200, 300, 500, 700, 1000],
    "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.10],
    "num_leaves": [15, 31, 47, 63, 95],
    "max_depth": [-1, 4, 6, 8, 10],
    "min_child_samples": [10, 20, 30, 50, 100],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [0, 0.1, 0.5, 1.0]
}

cv_search = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_lgbm = RandomizedSearchCV(
    estimator=lgbm_base,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=cv_search,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("Starting LightGBM tuning...")
print("10 parameter combinations x 3 folds = 30 fits\n")

search_lgbm.fit(
    X_train,
    y_train
)

print("\nBest LightGBM parameters:")
for key, value in search_lgbm.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search_lgbm.best_score_:.4f}"
)

best_lgbm_params = search_lgbm.best_params_

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob_lgbm = np.zeros(len(y_train))

print("\nGenerating LightGBM OOF probabilities...")

for fold, (train_idx, val_idx) in enumerate(
    cv_threshold.split(X_train, y_train),
    start=1
):

    X_tr = X_train[train_idx]
    X_val = X_train[val_idx]

    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    model = LGBMClassifier(
        **best_lgbm_params,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    model.fit(
        X_tr,
        y_tr
    )

    oof_prob_lgbm[val_idx] = (
        model.predict_proba(X_val)[:, 1]
    )

    print(f"Fold {fold} complete")

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_lgbm
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)
best_threshold_lgbm = thresholds[best_idx]

print("\nBest LightGBM OOF threshold:")
print(f"Threshold: {best_threshold_lgbm:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

final_lgbm = LGBMClassifier(
    **best_lgbm_params,
    objective="binary",
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

print("\nTraining final LightGBM...")

final_lgbm.fit(
    X_train,
    y_train
)

y_prob_lgbm = final_lgbm.predict_proba(
    X_test
)[:, 1]

y_pred_lgbm = (
    y_prob_lgbm >= best_threshold_lgbm
).astype(int)

print("\nLIGHTGBM + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_lgbm:.6f}")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, y_pred_lgbm):.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_lgbm):.4f}"
)

print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_lgbm, zero_division=0):.4f}"
)

print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_lgbm, zero_division=0):.4f}"
)

print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_lgbm, zero_division=0):.4f}"
)

print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_lgbm):.4f}"
)

print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_lgbm):.4f}"
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred_lgbm
    )
)

# %%
import numpy as np

from imblearn.ensemble import BalancedRandomForestClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

brf_base = BalancedRandomForestClassifier(
    random_state=42,
    n_jobs=1,
    sampling_strategy="all",
    replacement=True,
    bootstrap=False
)

param_distributions = {
    "n_estimators": [200, 300, 500, 700],
    "max_depth": [None, 5, 8, 12, 16, 20],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_features": ["sqrt", "log2", 0.5, 0.8]
}

cv_search = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_brf = RandomizedSearchCV(
    estimator=brf_base,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=cv_search,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("Starting Balanced Random Forest tuning...")
print("10 combinations x 3 folds = 30 fits\n")

search_brf.fit(
    X_train,
    y_train
)

print("\nBest Balanced Random Forest parameters:")

for key, value in search_brf.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search_brf.best_score_:.4f}"
)

best_brf = search_brf.best_estimator_

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating Balanced RF OOF probabilities...")

oof_prob_brf = cross_val_predict(
    best_brf,
    X_train,
    y_train,
    cv=cv_threshold,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_brf
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)

best_threshold_brf = thresholds[best_idx]

print("\nBest Balanced RF OOF threshold:")
print(f"Threshold: {best_threshold_brf:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

print("\nTraining final Balanced Random Forest...")

best_brf.fit(
    X_train,
    y_train
)

y_prob_brf = best_brf.predict_proba(
    X_test
)[:, 1]

y_pred_brf = (
    y_prob_brf >= best_threshold_brf
).astype(int)

print("\nBALANCED RANDOM FOREST + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_brf:.6f}")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, y_pred_brf):.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_brf):.4f}"
)

print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_brf, zero_division=0):.4f}"
)

print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_brf, zero_division=0):.4f}"
)

print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_brf, zero_division=0):.4f}"
)

print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_brf):.4f}"
)

print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_brf):.4f}"
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred_brf
    )
)

# %%
import numpy as np

from imblearn.ensemble import RUSBoostClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

rus_base = RUSBoostClassifier(
    random_state=42
)

param_distributions = {
    "n_estimators": [50, 100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0],
    "sampling_strategy": [0.25, 0.5, 0.75, 1.0],
    "replacement": [False, True]
}

cv_search = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_rus = RandomizedSearchCV(
    estimator=rus_base,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=cv_search,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("Starting RUSBoost tuning...")
print("10 combinations x 3 folds = 30 fits\n")

search_rus.fit(
    X_train,
    y_train
)

print("\nBest RUSBoost parameters:")

for key, value in search_rus.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search_rus.best_score_:.4f}"
)

best_rus = search_rus.best_estimator_

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating RUSBoost OOF probabilities...")

oof_prob_rus = cross_val_predict(
    best_rus,
    X_train,
    y_train,
    cv=cv_threshold,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_rus
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)

best_threshold_rus = thresholds[best_idx]

print("\nBest RUSBoost OOF threshold:")
print(f"Threshold: {best_threshold_rus:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

print("\nTraining final RUSBoost...")

best_rus.fit(
    X_train,
    y_train
)

y_prob_rus = best_rus.predict_proba(
    X_test
)[:, 1]

y_pred_rus = (
    y_prob_rus >= best_threshold_rus
).astype(int)

print("\nRUSBOOST + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_rus:.6f}")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, y_pred_rus):.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_rus):.4f}"
)

print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_rus, zero_division=0):.4f}"
)

print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_rus, zero_division=0):.4f}"
)

print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_rus, zero_division=0):.4f}"
)

print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_rus):.4f}"
)

print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_rus):.4f}"
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred_rus
    )
)

# %%
import numpy as np

from imblearn.ensemble import EasyEnsembleClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

easy_base = EasyEnsembleClassifier(
    random_state=42,
    n_jobs=1
)

param_distributions = {
    "n_estimators": [5, 10, 15, 20, 30, 50],
    "sampling_strategy": [0.25, 0.5, 0.75, 1.0],
    "replacement": [False, True]
}

cv_search = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_easy = RandomizedSearchCV(
    estimator=easy_base,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=cv_search,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("Starting EasyEnsemble tuning...")
print("10 combinations x 3 folds = 30 fits\n")

search_easy.fit(
    X_train,
    y_train
)

print("\nBest EasyEnsemble parameters:")

for key, value in search_easy.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search_easy.best_score_:.4f}"
)

best_easy = search_easy.best_estimator_

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating EasyEnsemble OOF probabilities...")

oof_prob_easy = cross_val_predict(
    best_easy,
    X_train,
    y_train,
    cv=cv_threshold,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    oof_prob_easy
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)

best_threshold_easy = thresholds[best_idx]

print("\nBest EasyEnsemble OOF threshold:")
print(f"Threshold: {best_threshold_easy:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

print("\nTraining final EasyEnsemble...")

best_easy.fit(
    X_train,
    y_train
)

y_prob_easy = best_easy.predict_proba(
    X_test
)[:, 1]

y_pred_easy = (
    y_prob_easy >= best_threshold_easy
).astype(int)

print("\nEASYENSEMBLE + TUNED THRESHOLD")
print(f"Threshold: {best_threshold_easy:.6f}")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, y_pred_easy):.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_easy):.4f}"
)

print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_easy, zero_division=0):.4f}"
)

print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_easy, zero_division=0):.4f}"
)

print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_easy, zero_division=0):.4f}"
)

print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_easy):.4f}"
)

print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_easy):.4f}"
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred_easy
    )
)

# %%
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

required = [
    "oof_prob",
    "oof_prob_cat",
    "oof_prob_lgbm",
    "y_prob_tuned",
    "y_prob_cat",
    "y_prob_lgbm"
]

missing = [x for x in required if x not in globals()]

if missing:
    raise ValueError(
        f"Missing variables: {missing}"
    )

print("All required predictions found.")

# OOF ensemble weights
best_pr_auc = -1
best_weights = None
best_oof_ensemble = None

weight_values = np.arange(0, 1.01, 0.05)

print("\nSearching ensemble weights...")

for w_xgb in weight_values:

    for w_cat in weight_values:

        w_lgbm = 1.0 - w_xgb - w_cat

        if w_lgbm < -1e-9:
            continue

        if w_lgbm > 1.0:
            continue

        ensemble_prob = (
            w_xgb * oof_prob
            + w_cat * oof_prob_cat
            + w_lgbm * oof_prob_lgbm
        )

        pr_auc = average_precision_score(
            y_train,
            ensemble_prob
        )

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_weights = (
                w_xgb,
                w_cat,
                w_lgbm
            )
            best_oof_ensemble = ensemble_prob.copy()

w_xgb, w_cat, w_lgbm = best_weights

print("\nBest ensemble weights:")
print(f"XGBoost:  {w_xgb:.2f}")
print(f"CatBoost: {w_cat:.2f}")
print(f"LightGBM: {w_lgbm:.2f}")

print(
    f"\nBest OOF ensemble PR-AUC: "
    f"{best_pr_auc:.4f}"
)

precision_vals, recall_vals, thresholds = precision_recall_curve(
    y_train,
    best_oof_ensemble
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2 * precision_vals * recall_vals /
    (precision_vals + recall_vals + 1e-12)
)

best_idx = np.argmax(f1_vals)

best_threshold_ensemble = thresholds[best_idx]

print("\nBest ensemble OOF threshold:")
print(f"Threshold: {best_threshold_ensemble:.6f}")
print(f"OOF precision: {precision_vals[best_idx]:.4f}")
print(f"OOF recall: {recall_vals[best_idx]:.4f}")
print(f"OOF F1: {f1_vals[best_idx]:.4f}")

y_prob_ensemble = (
    w_xgb * y_prob_tuned
    + w_cat * y_prob_cat
    + w_lgbm * y_prob_lgbm
)

y_pred_ensemble = (
    y_prob_ensemble >= best_threshold_ensemble
).astype(int)

print("\nSOFT-VOTING ENSEMBLE + TUNED THRESHOLD")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, y_pred_ensemble):.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred_ensemble):.4f}"
)

print(
    f"Fatal/serious precision: "
    f"{precision_score(y_test, y_pred_ensemble, zero_division=0):.4f}"
)

print(
    f"Fatal/serious recall: "
    f"{recall_score(y_test, y_pred_ensemble, zero_division=0):.4f}"
)

print(
    f"Fatal/serious F1: "
    f"{f1_score(y_test, y_pred_ensemble, zero_division=0):.4f}"
)

print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, y_prob_ensemble):.4f}"
)

print(
    f"PR-AUC: "
    f"{average_precision_score(y_test, y_prob_ensemble):.4f}"
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred_ensemble
    )
)

# %%
import numpy as np

from scipy.stats import randint, uniform, loguniform

from xgboost import XGBClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

xgb_deep = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=1,
    tree_method="hist"
)

param_distributions = {
    "n_estimators": randint(200, 1001),

    "max_depth": randint(2, 9),

    "learning_rate": loguniform(
        0.01,
        0.15
    ),

    "min_child_weight": randint(
        1,
        11
    ),

    "gamma": uniform(
        0.0,
        1.0
    ),

    "subsample": uniform(
        0.60,
        0.40
    ),

    "colsample_bytree": uniform(
        0.60,
        0.40
    ),

    "reg_alpha": loguniform(
        1e-4,
        10
    ),

    "reg_lambda": loguniform(
        1e-3,
        20
    ),

    "scale_pos_weight": loguniform(
        1,
        80
    ),

    "max_delta_step": [
        0,
        1,
        3,
        5
    ]
}

cv_search = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_deep = RandomizedSearchCV(
    estimator=xgb_deep,
    param_distributions=param_distributions,
    n_iter=50,
    scoring="average_precision",
    cv=cv_search,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    return_train_score=False
)

print("Starting deep XGBoost optimization...")
print("50 combinations x 3 folds = 150 fits\n")

search_deep.fit(
    X_train,
    y_train
)

print("\nBest deep XGBoost hyperparameters:")

for key, value in search_deep.best_params_.items():
    print(f"{key}: {value}")

print(
    f"\nBest mean 3-fold CV PR-AUC: "
    f"{search_deep.best_score_:.4f}"
)

best_xgb_deep_params = search_deep.best_params_

cv_threshold = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob_deep = np.zeros(
    len(y_train)
)

print(
    "\nGenerating 5-fold OOF probabilities "
    "for threshold optimization..."
)

for fold, (train_idx, val_idx) in enumerate(
    cv_threshold.split(X_train, y_train),
    start=1
):

    X_tr = X_train[train_idx]
    X_val = X_train[val_idx]

    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    model = XGBClassifier(
        **best_xgb_deep_params,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(
        X_tr,
        y_tr
    )

    oof_prob_deep[val_idx] = (
        model.predict_proba(X_val)[:, 1]
    )

    print(f"Fold {fold} complete")

precision_vals, recall_vals, thresholds = (
    precision_recall_curve(
        y_train,
        oof_prob_deep
    )
)

precision_vals = precision_vals[:-1]
recall_vals = recall_vals[:-1]

f1_vals = (
    2
    * precision_vals
    * recall_vals
    / (
        precision_vals
        + recall_vals
        + 1e-12
    )
)

best_idx = np.argmax(
    f1_vals
)

best_threshold_deep = thresholds[
    best_idx
]

print("\nBest deep-XGB OOF threshold:")

print(
    f"Threshold: "
    f"{best_threshold_deep:.6f}"
)

print(
    f"OOF precision: "
    f"{precision_vals[best_idx]:.4f}"
)

print(
    f"OOF recall: "
    f"{recall_vals[best_idx]:.4f}"
)

print(
    f"OOF F1: "
    f"{f1_vals[best_idx]:.4f}"
)

print(
    f"OOF PR-AUC: "
    f"{average_precision_score(y_train, oof_prob_deep):.4f}"
)

final_xgb_deep = XGBClassifier(
    **best_xgb_deep_params,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

print(
    "\nTraining final deep-tuned XGBoost "
    "on full training set..."
)

final_xgb_deep.fit(
    X_train,
    y_train
)

y_prob_xgb_deep = (
    final_xgb_deep.predict_proba(
        X_test
    )[:, 1]
)

y_pred_xgb_deep = (
    y_prob_xgb_deep
    >= best_threshold_deep
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_xgb_deep
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred_xgb_deep
)

precision = precision_score(
    y_test,
    y_pred_xgb_deep,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_xgb_deep,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_xgb_deep,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_xgb_deep
)

pr_auc = average_precision_score(
    y_test,
    y_prob_xgb_deep
)

cm = confusion_matrix(
    y_test,
    y_pred_xgb_deep
)

print(
    "\nDEEP-TUNED XGBOOST + "
    "OOF-TUNED THRESHOLD"
)

print(
    f"Threshold: "
    f"{best_threshold_deep:.6f}"
)

print(
    f"Accuracy: "
    f"{accuracy:.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_acc:.4f}"
)

print(
    f"Fatal/serious precision: "
    f"{precision:.4f}"
)

print(
    f"Fatal/serious recall: "
    f"{recall:.4f}"
)

print(
    f"Fatal/serious F1: "
    f"{f1:.4f}"
)

print(
    f"ROC-AUC: "
    f"{roc_auc:.4f}"
)

print(
    f"PR-AUC: "
    f"{pr_auc:.4f}"
)

print("\nConfusion matrix:")
print(cm)

# %%
def binary_metrics(name, pred, prob, label="Model"):
    return {
        label: name,
        "Accuracy": accuracy_score(y_test, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, pred),
        "Precision_Severe": precision_score(y_test, pred, zero_division=0),
        "Recall_Severe": recall_score(y_test, pred, zero_division=0),
        "F1_Severe": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, prob),
        "PR_AUC": average_precision_score(y_test, prob),
    }

binary_specs = [
    ("Tuned XGBoost + threshold", y_pred_tuned_threshold, y_prob_tuned),
    ("CatBoost + threshold", y_pred_cat, y_prob_cat),
    ("LightGBM + threshold", y_pred_lgbm, y_prob_lgbm),
    ("Balanced Random Forest", y_pred_brf, y_prob_brf),
    ("RUSBoost", y_pred_rus, y_prob_rus),
    ("EasyEnsemble", y_pred_easy, y_prob_easy),
    ("Soft-voting ensemble", y_pred_ensemble, y_prob_ensemble),
    ("Deep-tuned XGBoost", y_pred_xgb_deep, y_prob_xgb_deep),
]
binary_results = pd.DataFrame([binary_metrics(*spec) for spec in binary_specs])
binary_results.to_csv("outputs/binary_model_comparison.csv", index=False)

imbalance_specs = [
    ("Baseline XGBoost", y_pred_current_baseline, y_prob_threshold),
    ("Class weighting", y_pred_weighted, y_prob_weighted),
    ("Random oversampling", y_pred_ros, y_prob_ros),
    ("SMOTEN", y_pred_smoten, y_prob_smoten),
    ("Threshold moving", y_pred_threshold, y_prob_threshold),
    ("Tuned XGBoost + threshold", y_pred_tuned_threshold, y_prob_tuned),
    ("Tuned weighted XGBoost", y_pred_tuned_weighted, y_prob_tuned_weighted),
    ("Tuned XGBoost + ROS", y_pred_tuned_ros, y_prob_tuned_ros),
    ("Tuned XGBoost + SMOTEN", y_pred_tuned_smoten, y_prob_tuned_smoten),
]
imbalance_results = pd.DataFrame([
    binary_metrics(*spec, label="Method") for spec in imbalance_specs
])
imbalance_results.to_csv("outputs/binary_imbalance_treatment_comparison.csv", index=False)

binary_predictions = pd.DataFrame({
    "row_index": X_test_cat.index.to_numpy(),
    "actual": y_test.to_numpy(),
    "prob_fatal_serious": y_prob_tuned,
    "predicted": y_pred_tuned_threshold,
})
binary_predictions.to_csv("outputs/binary_final_test_predictions.csv", index=False)
display(binary_results.round(4))
display(imbalance_results.round(4))

# %%
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

data = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig",
    low_memory=False
)

# String-coded target
y_old = np.where(
    data["GRAVITE"] == "Mortel ou grave",
    "Fatal/serious",
    "Non-fatal"
)

# Numeric target
y_final = (
    data["GRAVITE"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.contains(
        r"mortel|grave|fatal|serious",
        regex=True,
        na=False
    )
    .astype(int)
)

indices = np.arange(len(data))

train_old, test_old = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y_old
)

train_final, test_final = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y_final
)

common_test = np.intersect1d(test_old, test_final)

print("TRAIN-TEST SPLIT AUDIT")
print("-" * 50)

print("Total observations:", len(data))
print("Identical target labels:",
      np.array_equal(y_old == "Fatal/serious", y_final == 1))

print("Preliminary test size:", len(test_old))
print("Final test size:", len(test_final))

print("Identical training records:",
      np.array_equal(np.sort(train_old), np.sort(train_final)))

print("Identical test records:",
      np.array_equal(np.sort(test_old), np.sort(test_final)))

print("Identical test order:",
      np.array_equal(test_old, test_final))

print("Common test observations:", len(common_test))
print("Test overlap (%):",
      round(100 * len(common_test) / len(test_final), 4))

saved_path = Path("outputs/binary_final_test_predictions.csv")

if saved_path.exists():
    saved = pd.read_csv(saved_path)

    print("Matches saved final test records:",
          np.array_equal(
              np.sort(saved["row_index"].to_numpy()),
              np.sort(test_final)
          ))
else:
    print("Saved final predictions file not found.")

# %%
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix
)

lr_data = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

lr_data.columns = (
    lr_data.columns.str.strip()
    .str.replace('"', '', regex=False)
)

lr_predictors = [
    "MS_ACCDN",
    "HR_ACCDN",
    "JR_SEMN_ACCDN",
    "NB_VEH_IMPLIQUES_ACCDN",
    "REG_ADM",
    "VITESSE_AUTOR",
    "CD_GENRE_ACCDN",
    "CD_ETAT_SURFC",
    "CD_ECLRM",
    "CD_ENVRN_ACCDN",
    "CD_CATEG_ROUTE",
    "CD_ASPCT_ROUTE",
    "CD_LOCLN_ACCDN",
    "CD_CONFG_ROUTE",
    "CD_COND_METEO",
    "IND_AUTO_CAMION_LEGER",
    "IND_VEH_LOURD",
    "IND_MOTO_CYCLO",
    "IND_VELO"
]

X_lr = (
    lr_data[lr_predictors]
    .copy()
    .fillna("Missing")
    .astype(str)
)

y_lr = (
    lr_data["GRAVITE"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.contains(
        r"mortel|grave|fatal|serious",
        regex=True,
        na=False
    )
    .astype(int)
)

X_lr_train, X_lr_test, y_lr_train, y_lr_test = (
    train_test_split(
        X_lr,
        y_lr,
        test_size=0.20,
        random_state=42,
        stratify=y_lr
    )
)

# Verify test indices and labels
lr_saved = pd.read_csv(
    "outputs/binary_final_test_predictions.csv"
)

assert np.array_equal(
    lr_saved["row_index"].to_numpy(),
    X_lr_test.index.to_numpy()
)

assert np.array_equal(
    lr_saved["actual"].to_numpy(),
    y_lr_test.to_numpy()
)

print("Final test split verified.")

lr_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

lr_results = []

for model_name, class_weight in [
    ("Logistic Regression", None),
    ("Weighted Logistic Regression", "balanced")
]:

    print(f"\nTraining {model_name}...")

    lr_pipeline = Pipeline([
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        )),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=42
        ))
    ])

    lr_oof_prob = cross_val_predict(
        lr_pipeline,
        X_lr_train,
        y_lr_train,
        cv=lr_cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    p, r, thresholds = precision_recall_curve(
        y_lr_train,
        lr_oof_prob
    )

    oof_f1 = (
        2 * p[:-1] * r[:-1]
        / (p[:-1] + r[:-1] + 1e-12)
    )

    best_idx = np.argmax(oof_f1)
    lr_threshold = thresholds[best_idx]

    print("OOF-selected threshold:",
          round(lr_threshold, 6))

    print("OOF F1:",
          round(oof_f1[best_idx], 4))

    print("OOF PR-AUC:",
          round(average_precision_score(
              y_lr_train, lr_oof_prob
          ), 4))

    lr_pipeline.fit(X_lr_train, y_lr_train)

    lr_test_prob = lr_pipeline.predict_proba(
        X_lr_test
    )[:, 1]

    for threshold_name, threshold in [
        ("Default", 0.50),
        ("OOF threshold", lr_threshold)
    ]:

        lr_pred = (
            lr_test_prob >= threshold
        ).astype(int)

        lr_results.append({
            "Model": model_name,
            "Decision": threshold_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_lr_test, lr_pred
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                y_lr_test, lr_pred
            ),
            "Precision": precision_score(
                y_lr_test, lr_pred,
                zero_division=0
            ),
            "Recall": recall_score(
                y_lr_test, lr_pred
            ),
            "F1": f1_score(
                y_lr_test, lr_pred
            ),
            "ROC-AUC": roc_auc_score(
                y_lr_test, lr_test_prob
            ),
            "PR-AUC": average_precision_score(
                y_lr_test, lr_test_prob
            )
        })

        print(f"\n{model_name} - {threshold_name}")
        print(confusion_matrix(y_lr_test, lr_pred))

lr_results_df = pd.DataFrame(lr_results)

print("\nFINAL LOGISTIC REGRESSION COMPARISON")
display(lr_results_df.round(4))

# %%
from sklearn.tree import DecisionTreeClassifier

dt_results = []

for model_name, class_weight in [
    ("Decision Tree", None),
    ("Weighted Decision Tree", "balanced")
]:

    print(f"\nTraining {model_name}...")

    dt_pipeline = Pipeline([
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        )),
        ("model", DecisionTreeClassifier(
            max_depth=6,
            class_weight=class_weight,
            random_state=42
        ))
    ])

    dt_oof_prob = cross_val_predict(
        dt_pipeline,
        X_lr_train,
        y_lr_train,
        cv=lr_cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    p, r, thresholds = precision_recall_curve(
        y_lr_train,
        dt_oof_prob
    )

    oof_f1 = (
        2 * p[:-1] * r[:-1]
        / (p[:-1] + r[:-1] + 1e-12)
    )

    best_idx = np.argmax(oof_f1)
    dt_threshold = thresholds[best_idx]

    print("OOF-selected threshold:",
          round(dt_threshold, 6))

    print("OOF F1:",
          round(oof_f1[best_idx], 4))

    print("OOF PR-AUC:",
          round(average_precision_score(
              y_lr_train, dt_oof_prob
          ), 4))

    dt_pipeline.fit(X_lr_train, y_lr_train)

    dt_test_prob = dt_pipeline.predict_proba(
        X_lr_test
    )[:, 1]

    for threshold_name, threshold in [
        ("Default", 0.50),
        ("OOF threshold", dt_threshold)
    ]:

        dt_pred = (
            dt_test_prob >= threshold
        ).astype(int)

        dt_results.append({
            "Model": model_name,
            "Decision": threshold_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_lr_test, dt_pred
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                y_lr_test, dt_pred
            ),
            "Precision": precision_score(
                y_lr_test, dt_pred,
                zero_division=0
            ),
            "Recall": recall_score(
                y_lr_test, dt_pred
            ),
            "F1": f1_score(
                y_lr_test, dt_pred
            ),
            "ROC-AUC": roc_auc_score(
                y_lr_test, dt_test_prob
            ),
            "PR-AUC": average_precision_score(
                y_lr_test, dt_test_prob
            )
        })

        print(f"\n{model_name} - {threshold_name}")
        print(confusion_matrix(y_lr_test, dt_pred))

dt_results_df = pd.DataFrame(dt_results)

print("\nFINAL DECISION TREE COMPARISON")
display(dt_results_df.round(4))

# %%
from sklearn.svm import SVC

svm_results = []

svm_pipeline = Pipeline([
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    )),
    ("model", SVC(
        kernel="rbf",
        probability=True,
        random_state=42,
        cache_size=2000
    ))
])

print("Generating SVM OOF predictions...")

svm_oof_prob = cross_val_predict(
    svm_pipeline,
    X_lr_train,
    y_lr_train,
    cv=lr_cv,
    method="predict_proba",
    n_jobs=2
)[:, 1]

p, r, thresholds = precision_recall_curve(
    y_lr_train,
    svm_oof_prob
)

oof_f1 = (
    2 * p[:-1] * r[:-1]
    / (p[:-1] + r[:-1] + 1e-12)
)

best_idx = np.argmax(oof_f1)
svm_threshold = thresholds[best_idx]

print("OOF-selected threshold:",
      round(svm_threshold, 6))

print("OOF F1:",
      round(oof_f1[best_idx], 4))

print("OOF PR-AUC:",
      round(average_precision_score(
          y_lr_train, svm_oof_prob
      ), 4))

print("\nTraining final SVM...")

svm_pipeline.fit(X_lr_train, y_lr_train)

svm_test_prob = svm_pipeline.predict_proba(
    X_lr_test
)[:, 1]

for threshold_name, threshold in [
    ("Default", 0.50),
    ("OOF threshold", svm_threshold)
]:

    svm_pred = (
        svm_test_prob >= threshold
    ).astype(int)

    svm_results.append({
        "Model": "SVM (RBF)",
        "Decision": threshold_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_lr_test, svm_pred
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_lr_test, svm_pred
        ),
        "Precision": precision_score(
            y_lr_test, svm_pred,
            zero_division=0
        ),
        "Recall": recall_score(
            y_lr_test, svm_pred
        ),
        "F1": f1_score(
            y_lr_test, svm_pred
        ),
        "ROC-AUC": roc_auc_score(
            y_lr_test, svm_test_prob
        ),
        "PR-AUC": average_precision_score(
            y_lr_test, svm_test_prob
        )
    })

    print(f"\nSVM - {threshold_name}")
    print(confusion_matrix(y_lr_test, svm_pred))

svm_results_df = pd.DataFrame(svm_results)

print("\nFINAL SVM COMPARISON")
display(svm_results_df.round(4))

# %%
from pathlib import Path

baseline_results_df = pd.concat(
    [
        lr_results_df,
        dt_results_df,
        svm_results_df
    ],
    ignore_index=True
)

Path("outputs").mkdir(exist_ok=True)

baseline_results_df.to_csv(
    "outputs/binary_extended_baseline_comparison.csv",
    index=False
)

display(baseline_results_df.round(4))

print("Results saved successfully.")

# %%
winning_xgb = search.best_estimator_
name_encoder = encoder
feature_names = name_encoder.get_feature_names_out(X_train_cat.columns)
assert len(feature_names) == X_train.shape[1] == 121

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from pathlib import Path

rng = np.random.default_rng(42)

n_shap = min(5000, X_test.shape[0])

shap_idx = rng.choice(
    X_test.shape[0],
    size=n_shap,
    replace=False
)

X_shap = X_test[shap_idx]

if hasattr(X_shap, "toarray"):
    X_shap_dense = X_shap.toarray()
else:
    X_shap_dense = np.asarray(X_shap)

print("SHAP sample size:", X_shap_dense.shape)

print("\nComputing SHAP values...")

explainer = shap.TreeExplainer(winning_xgb)

shap_values = explainer.shap_values(
    X_shap_dense
)

# SHAP output formats
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

print("SHAP values shape:", shap_values.shape)

fig_dir = Path("figures")
fig_dir.mkdir(exist_ok=True)

plt.figure()

shap.summary_plot(
    shap_values,
    X_shap_dense,
    feature_names=feature_names,
    max_display=20,
    show=False
)

plt.tight_layout()

plt.savefig(
    fig_dir / "xgboost_shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Group SHAP values by predictor
group_importance = []

start = 0

for predictor, categories in zip(
    X_train_cat.columns,
    name_encoder.categories_
):

    end = start + len(categories)

    grouped_shap = shap_values[:, start:end].sum(axis=1)

    importance = np.mean(
        np.abs(grouped_shap)
    )

    group_importance.append({
        "Predictor": predictor,
        "Mean_abs_SHAP": importance
    })

    start = end

assert start == shap_values.shape[1]

shap_original = pd.DataFrame(
    group_importance
).sort_values(
    "Mean_abs_SHAP",
    ascending=False
).reset_index(drop=True)

print("\nORIGINAL-PREDICTOR SHAP IMPORTANCE")
print(
    shap_original.to_string(
        index=False
    )
)

plot_df = shap_original.sort_values(
    "Mean_abs_SHAP",
    ascending=True
)

plt.figure(figsize=(9, 7))

plt.barh(
    plot_df["Predictor"],
    plot_df["Mean_abs_SHAP"]
)

plt.xlabel("Mean absolute SHAP value")
plt.ylabel("Predictor")
plt.title(
    "XGBoost Predictor Importance Based on SHAP"
)

plt.tight_layout()

plt.savefig(
    fig_dir / "xgboost_shap_predictor_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "\nSaved:"
    "\nfigures/xgboost_shap_beeswarm.png"
    "\nfigures/xgboost_shap_predictor_importance.png"
)

# %%
import numpy as np
import pandas as pd

category_results = []

for j, feature in enumerate(feature_names):

    active = X_shap_dense[:, j] > 0.5
    n_active = active.sum()

    # Exclude rare categories
    if n_active < 20:
        continue

    category_results.append({
        "Category": feature,
        "N_present": int(n_active),
        "Mean_abs_SHAP": np.mean(np.abs(shap_values[:, j])),
        "Mean_SHAP_when_present": np.mean(shap_values[active, j])
    })

shap_categories = pd.DataFrame(
    category_results
).sort_values(
    "Mean_abs_SHAP",
    ascending=False
).reset_index(drop=True)

print("TOP 30 CATEGORY-LEVEL SHAP RESULTS\n")

print(
    shap_categories.head(30).to_string(
        index=False
    )
)

# %%
import joblib
from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(
    winning_xgb,
    model_dir / "winning_xgboost_binary.pkl"
)

shap_original.to_csv(
    output_dir / "shap_original_predictor_importance.csv",
    index=False
)

shap_categories.to_csv(
    output_dir / "shap_category_importance.csv",
    index=False
)

print("Binary model and SHAP outputs saved successfully.")

# %%
import pandas as pd

gravity = (
    df["GRAVITE"]
    .astype("string")
    .str.strip()
    .str.lower()
)

def make_three_class(value):
    if pd.isna(value):
        return pd.NA

    if "mortel" in value or "grave" in value:
        return 2

    if "léger" in value or "leger" in value:
        return 1

    if "dommages matériels" in value or "dommages materiels" in value:
        return 0

    return pd.NA

y_3class = gravity.apply(make_three_class).astype("Int64")

print("3-class severity distribution:")
print(y_3class.value_counts().sort_index())

print("\nPercentages:")
print(
    (
        y_3class.value_counts(normalize=True)
        .sort_index()
        * 100
    ).round(4)
)

print("\nMissing/unclassified:", y_3class.isna().sum())

# %%
from sklearn.model_selection import train_test_split

y3 = y_3class.astype(int)

X3_cat = X_cat.copy()

X_train3_cat, X_test3_cat, y_train3, y_test3 = train_test_split(
    X3_cat,
    y3,
    test_size=0.20,
    random_state=42,
    stratify=y3
)

print("Training size:", len(y_train3))
print(y_train3.value_counts().sort_index())

print("\nTest size:", len(y_test3))
print(y_test3.value_counts().sort_index())

print("\nTest percentages:")
print(
    (
        y_test3.value_counts(normalize=True)
        .sort_index()
        * 100
    ).round(4)
)

# %%
from sklearn.preprocessing import OneHotEncoder

encoder3 = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_train3 = encoder3.fit_transform(
    X_train3_cat
)

X_test3 = encoder3.transform(
    X_test3_cat
)

feature_names3 = encoder3.get_feature_names_out(
    X_train3_cat.columns
)

print("X_train3 shape:", X_train3.shape)
print("X_test3 shape:", X_test3.shape)
print("Number of encoded features:", len(feature_names3))

print("\nClass labels:")
print("0 = Property damage")
print("1 = Light injury")
print("2 = Fatal/serious")

# %%
import numpy as np
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

xgb3_base = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",

    n_estimators=300,
    max_depth=3,
    learning_rate=0.08,
    min_child_weight=3,
    gamma=0.3,
    subsample=0.8,
    colsample_bytree=0.7,

    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

print("Training unweighted multiclass XGBoost...")

xgb3_base.fit(
    X_train3,
    y_train3
)

y_prob3_base = xgb3_base.predict_proba(
    X_test3
)

y_pred3_base = np.argmax(
    y_prob3_base,
    axis=1
)

accuracy3 = accuracy_score(
    y_test3,
    y_pred3_base
)

balanced_acc3 = balanced_accuracy_score(
    y_test3,
    y_pred3_base
)

macro_f1_3 = f1_score(
    y_test3,
    y_pred3_base,
    average="macro"
)

weighted_f1_3 = f1_score(
    y_test3,
    y_pred3_base,
    average="weighted"
)

roc_auc_macro3 = roc_auc_score(
    y_test3,
    y_prob3_base,
    multi_class="ovr",
    average="macro"
)

y_test3_severe = (
    y_test3 == 2
).astype(int)

severe_pr_auc3 = average_precision_score(
    y_test3_severe,
    y_prob3_base[:, 2]
)

print("\nUNWEIGHTED MULTICLASS XGBOOST")

print(f"Accuracy: {accuracy3:.4f}")
print(f"Balanced accuracy: {balanced_acc3:.4f}")
print(f"Macro F1: {macro_f1_3:.4f}")
print(f"Weighted F1: {weighted_f1_3:.4f}")
print(f"Macro ROC-AUC (OvR): {roc_auc_macro3:.4f}")
print(f"Fatal/serious PR-AUC: {severe_pr_auc3:.4f}")

print("\nPer-class results:")
print(
    classification_report(
        y_test3,
        y_pred3_base,
        target_names=[
            "Property damage",
            "Light injury",
            "Fatal/serious"
        ],
        digits=4,
        zero_division=0
    )
)

print("Confusion matrix:")
print(
    confusion_matrix(
        y_test3,
        y_pred3_base
    )
)

# %%
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

classes = np.array([0, 1, 2])

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train3
)

weight_map = dict(
    zip(classes, class_weights)
)

print("Class weights:")
for cls, weight in weight_map.items():
    print(f"Class {cls}: {weight:.4f}")

sample_weights3 = (
    y_train3.map(weight_map)
    .astype(float)
    .to_numpy()
)

xgb3_weighted = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",

    n_estimators=300,
    max_depth=3,
    learning_rate=0.08,
    min_child_weight=3,
    gamma=0.3,
    subsample=0.8,
    colsample_bytree=0.7,

    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

print("\nTraining weighted multiclass XGBoost...")

xgb3_weighted.fit(
    X_train3,
    y_train3,
    sample_weight=sample_weights3
)

y_prob3_weighted = (
    xgb3_weighted.predict_proba(
        X_test3
    )
)

y_pred3_weighted = np.argmax(
    y_prob3_weighted,
    axis=1
)

accuracy3_w = accuracy_score(
    y_test3,
    y_pred3_weighted
)

balanced_acc3_w = balanced_accuracy_score(
    y_test3,
    y_pred3_weighted
)

macro_f1_3_w = f1_score(
    y_test3,
    y_pred3_weighted,
    average="macro"
)

weighted_f1_3_w = f1_score(
    y_test3,
    y_pred3_weighted,
    average="weighted"
)

roc_auc_macro3_w = roc_auc_score(
    y_test3,
    y_prob3_weighted,
    multi_class="ovr",
    average="macro"
)

y_test3_severe = (
    y_test3 == 2
).astype(int)

severe_pr_auc3_w = average_precision_score(
    y_test3_severe,
    y_prob3_weighted[:, 2]
)

print("\nWEIGHTED MULTICLASS XGBOOST")

print(f"Accuracy: {accuracy3_w:.4f}")
print(f"Balanced accuracy: {balanced_acc3_w:.4f}")
print(f"Macro F1: {macro_f1_3_w:.4f}")
print(f"Weighted F1: {weighted_f1_3_w:.4f}")
print(f"Macro ROC-AUC (OvR): {roc_auc_macro3_w:.4f}")
print(f"Fatal/serious PR-AUC: {severe_pr_auc3_w:.4f}")

print("\nPer-class results:")

print(
    classification_report(
        y_test3,
        y_pred3_weighted,
        target_names=[
            "Property damage",
            "Light injury",
            "Fatal/serious"
        ],
        digits=4,
        zero_division=0
    )
)

print("Confusion matrix:")

print(
    confusion_matrix(
        y_test3,
        y_pred3_weighted
    )
)

# %%
import numpy as np

from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

cv3 = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob3 = np.zeros(
    (len(y_train3), 3)
)

print("Generating multiclass OOF probabilities...")

for fold, (train_idx, val_idx) in enumerate(
    cv3.split(X_train3, y_train3),
    start=1
):

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",

        n_estimators=300,
        max_depth=3,
        learning_rate=0.08,
        min_child_weight=3,
        gamma=0.3,
        subsample=0.8,
        colsample_bytree=0.7,

        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(
        X_train3[train_idx],
        y_train3.iloc[train_idx]
    )

    oof_prob3[val_idx] = model.predict_proba(
        X_train3[val_idx]
    )

    print(f"Fold {fold} complete")

thresholds = np.arange(
    0.02,
    0.501,
    0.005
)

results = []

for threshold in thresholds:

    pred = np.zeros(
        len(y_train3),
        dtype=int
    )

    severe_mask = (
        oof_prob3[:, 2] >= threshold
    )

    pred[severe_mask] = 2

    # Non-severe class with highest probability
    non_severe_mask = ~severe_mask

    pred[non_severe_mask] = np.argmax(
        oof_prob3[non_severe_mask, :2],
        axis=1
    )

    macro_f1 = f1_score(
        y_train3,
        pred,
        average="macro"
    )

    severe_f1 = f1_score(
        (y_train3 == 2).astype(int),
        (pred == 2).astype(int)
    )

    results.append(
        (
            threshold,
            macro_f1,
            severe_f1
        )
    )

best_threshold3, best_macro_f1, best_severe_f1 = max(
    results,
    key=lambda x: x[1]
)

print("\nBest OOF severe-class threshold:")
print(f"Threshold: {best_threshold3:.3f}")
print(f"OOF Macro F1: {best_macro_f1:.4f}")
print(f"OOF severe F1: {best_severe_f1:.4f}")

y_pred3_threshold = np.zeros(
    len(y_test3),
    dtype=int
)

severe_mask_test = (
    y_prob3_base[:, 2]
    >= best_threshold3
)

y_pred3_threshold[
    severe_mask_test
] = 2

non_severe_mask_test = (
    ~severe_mask_test
)

y_pred3_threshold[
    non_severe_mask_test
] = np.argmax(
    y_prob3_base[
        non_severe_mask_test,
        :2
    ],
    axis=1
)

accuracy = accuracy_score(
    y_test3,
    y_pred3_threshold
)

balanced_acc = balanced_accuracy_score(
    y_test3,
    y_pred3_threshold
)

macro_f1 = f1_score(
    y_test3,
    y_pred3_threshold,
    average="macro"
)

weighted_f1 = f1_score(
    y_test3,
    y_pred3_threshold,
    average="weighted"
)

macro_roc_auc = roc_auc_score(
    y_test3,
    y_prob3_base,
    multi_class="ovr",
    average="macro"
)

severe_pr_auc = average_precision_score(
    (y_test3 == 2).astype(int),
    y_prob3_base[:, 2]
)

print("\nMULTICLASS XGBOOST + OOF SEVERE THRESHOLD")

print(f"Threshold: {best_threshold3:.3f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Macro ROC-AUC: {macro_roc_auc:.4f}")
print(f"Fatal/serious PR-AUC: {severe_pr_auc:.4f}")

print("\nPer-class results:")

print(
    classification_report(
        y_test3,
        y_pred3_threshold,
        target_names=[
            "Property damage",
            "Light injury",
            "Fatal/serious"
        ],
        digits=4,
        zero_division=0
    )
)

print("Confusion matrix:")

print(
    confusion_matrix(
        y_test3,
        y_pred3_threshold
    )
)

# %%
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

w1_values = np.arange(
    1.0,
    3.01,
    0.10
)

w2_values = np.arange(
    1.0,
    10.01,
    0.25
)

search_results = []

best_macro_f1 = -1
best_w1 = None
best_w2 = None

print("Searching OOF class decision weights...")

for w1 in w1_values:
    for w2 in w2_values:

        adjusted = oof_prob3.copy()

        adjusted[:, 1] *= w1
        adjusted[:, 2] *= w2

        pred = np.argmax(
            adjusted,
            axis=1
        )

        macro_f1 = f1_score(
            y_train3,
            pred,
            average="macro"
        )

        balanced_acc = balanced_accuracy_score(
            y_train3,
            pred
        )

        severe_f1 = f1_score(
            (y_train3 == 2).astype(int),
            (pred == 2).astype(int)
        )

        search_results.append({
            "w1": w1,
            "w2": w2,
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced_acc,
            "severe_f1": severe_f1
        })

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_w1 = w1
            best_w2 = w2

print("\nBest OOF decision weights:")
print(f"Class 0 weight: 1.00")
print(f"Class 1 weight: {best_w1:.2f}")
print(f"Class 2 weight: {best_w2:.2f}")
print(f"OOF Macro F1: {best_macro_f1:.4f}")

test_adjusted = y_prob3_base.copy()

test_adjusted[:, 1] *= best_w1
test_adjusted[:, 2] *= best_w2

y_pred3_adjusted = np.argmax(
    test_adjusted,
    axis=1
)

accuracy = accuracy_score(
    y_test3,
    y_pred3_adjusted
)

balanced_acc = balanced_accuracy_score(
    y_test3,
    y_pred3_adjusted
)

macro_f1 = f1_score(
    y_test3,
    y_pred3_adjusted,
    average="macro"
)

weighted_f1 = f1_score(
    y_test3,
    y_pred3_adjusted,
    average="weighted"
)

macro_roc_auc = roc_auc_score(
    y_test3,
    y_prob3_base,
    multi_class="ovr",
    average="macro"
)

severe_pr_auc = average_precision_score(
    (y_test3 == 2).astype(int),
    y_prob3_base[:, 2]
)

print("\nMULTICLASS XGBOOST + OOF DECISION WEIGHTS")

print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Macro ROC-AUC: {macro_roc_auc:.4f}")
print(f"Fatal/serious PR-AUC: {severe_pr_auc:.4f}")

print("\nPer-class results:")

print(
    classification_report(
        y_test3,
        y_pred3_adjusted,
        target_names=[
            "Property damage",
            "Light injury",
            "Fatal/serious"
        ],
        digits=4,
        zero_division=0
    )
)

print("Confusion matrix:")

print(
    confusion_matrix(
        y_test3,
        y_pred3_adjusted
    )
)

# %%
import numpy as np
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

w1_values = np.arange(
    1.5,
    4.01,
    0.05
)

w2_values = np.arange(
    5.0,
    30.01,
    0.25
)

best_macro_f1_ext = -1
best_w1_ext = None
best_w2_ext = None

print("Running extended OOF decision-weight search...")

for w1 in w1_values:

    for w2 in w2_values:

        adjusted = oof_prob3.copy()

        adjusted[:, 1] *= w1
        adjusted[:, 2] *= w2

        pred = np.argmax(
            adjusted,
            axis=1
        )

        macro_f1 = f1_score(
            y_train3,
            pred,
            average="macro"
        )

        if macro_f1 > best_macro_f1_ext:

            best_macro_f1_ext = macro_f1
            best_w1_ext = w1
            best_w2_ext = w2

print("\nBest extended OOF weights:")
print("Class 0 weight: 1.00")
print(f"Class 1 weight: {best_w1_ext:.2f}")
print(f"Class 2 weight: {best_w2_ext:.2f}")
print(f"OOF Macro F1: {best_macro_f1_ext:.4f}")

test_adjusted_ext = y_prob3_base.copy()

test_adjusted_ext[:, 1] *= best_w1_ext
test_adjusted_ext[:, 2] *= best_w2_ext

y_pred3_adjusted_ext = np.argmax(
    test_adjusted_ext,
    axis=1
)

print("\nEXTENDED OOF DECISION-WEIGHT MODEL")

print(
    f"Accuracy: "
    f"{accuracy_score(y_test3, y_pred3_adjusted_ext):.4f}"
)

print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test3, y_pred3_adjusted_ext):.4f}"
)

print(
    f"Macro F1: "
    f"{f1_score(y_test3, y_pred3_adjusted_ext, average='macro'):.4f}"
)

print(
    f"Weighted F1: "
    f"{f1_score(y_test3, y_pred3_adjusted_ext, average='weighted'):.4f}"
)

print("\nPer-class results:")

print(
    classification_report(
        y_test3,
        y_pred3_adjusted_ext,
        target_names=[
            "Property damage",
            "Light injury",
            "Fatal/serious"
        ],
        digits=4,
        zero_division=0
    )
)

print("Confusion matrix:")

print(
    confusion_matrix(
        y_test3,
        y_pred3_adjusted_ext
    )
)

# %%
def multiclass_metrics(name, pred):
    actual_severe = (y_test3 == 2).astype(int)
    pred_severe = (pred == 2).astype(int)
    return {
        "Method": name,
        "Accuracy": accuracy_score(y_test3, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_test3, pred),
        "Macro_F1": f1_score(y_test3, pred, average="macro"),
        "Severe_Precision": precision_score(actual_severe, pred_severe, zero_division=0),
        "Severe_Recall": recall_score(actual_severe, pred_severe, zero_division=0),
        "Severe_F1": f1_score(actual_severe, pred_severe, zero_division=0),
    }

multiclass_results = pd.DataFrame([
    multiclass_metrics("Standard argmax", y_pred3_base),
    multiclass_metrics("Balanced class weighting", y_pred3_weighted),
    multiclass_metrics("OOF severe threshold", y_pred3_threshold),
    multiclass_metrics(f"OOF decision weights 1/{best_w1:.2f}/{best_w2:g}", y_pred3_adjusted),
    multiclass_metrics(f"OOF decision weights 1/{best_w1_ext:.2f}/{best_w2_ext:g}", y_pred3_adjusted_ext),
])
multiclass_results.to_csv("outputs/multiclass_model_comparison.csv", index=False)
joblib.dump(encoder3, model_dir / "multiclass_encoder.pkl")
display(multiclass_results.round(4))

# %%
import joblib
import pandas as pd
from pathlib import Path

output_dir = Path("outputs")
model_dir = Path("models")

output_dir.mkdir(exist_ok=True)
model_dir.mkdir(exist_ok=True)

joblib.dump(
    xgb3_base,
    model_dir / "winning_xgboost_multiclass.pkl"
)

decision_weights = pd.DataFrame({
    "Class": [
        "Property damage",
        "Light injury",
        "Fatal/serious"
    ],
    "Decision_weight": [
        1.00,
        best_w1_ext,
        best_w2_ext
    ]
})

decision_weights.to_csv(
    output_dir / "multiclass_decision_weights.csv",
    index=False
)

cm3 = confusion_matrix(
    y_test3,
    y_pred3_adjusted_ext
)

cm3_df = pd.DataFrame(
    cm3,
    index=[
        "Actual_Property_damage",
        "Actual_Light_injury",
        "Actual_Fatal_serious"
    ],
    columns=[
        "Pred_Property_damage",
        "Pred_Light_injury",
        "Pred_Fatal_serious"
    ]
)

cm3_df.to_csv(
    output_dir / "multiclass_confusion_matrix.csv"
)

print("Multiclass model and outputs saved successfully.")

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.ticker import MultipleLocator

report_figures = Path("figures/final_report")
report_figures.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42
})

BURGUNDY = "#912338"
BLUE = "#416788"
GRAY = "#A5ABB3"

def save_report_figure(fig, name):
    fig.tight_layout()

    for extension in ["png", "pdf"]:
        fig.savefig(
            report_figures / f"{name}.{extension}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.show()
    plt.close(fig)

# %%
original = pd.read_csv(
    "outputs/binary_model_comparison.csv"
)

baseline_path = Path(
    "outputs/binary_extended_baseline_comparison.csv"
)

if baseline_path.exists():
    extended = pd.read_csv(baseline_path)
else:
    extended = pd.concat(
        [lr_results_df, dt_results_df, svm_results_df],
        ignore_index=True
    )

model_names = {
    "Tuned XGBoost + threshold": "XGBoost",
    "CatBoost + threshold": "CatBoost",
    "LightGBM + threshold": "LightGBM",
    "Balanced Random Forest": "Balanced Random Forest",
    "RUSBoost": "RUSBoost",
    "EasyEnsemble": "EasyEnsemble"
}

main_models = original[
    original["Model"].isin(model_names)
].copy()

main_models["Model"] = main_models["Model"].map(
    model_names
)

extended_models = extended[
    (extended["Decision"] == "OOF threshold") &
    (extended["Model"].isin([
        "Logistic Regression",
        "Decision Tree",
        "SVM (RBF)"
    ]))
].copy()

extended_models = extended_models.rename(columns={
    "F1": "F1_Severe",
    "PR-AUC": "PR_AUC",
    "ROC-AUC": "ROC_AUC",
    "Precision": "Precision_Severe",
    "Recall": "Recall_Severe",
    "Balanced Accuracy": "Balanced_Accuracy"
})

columns = [
    "Model",
    "Accuracy",
    "Balanced_Accuracy",
    "Precision_Severe",
    "Recall_Severe",
    "F1_Severe",
    "ROC_AUC",
    "PR_AUC"
]

comparison = pd.concat(
    [
        main_models[columns],
        extended_models[columns]
    ],
    ignore_index=True
)

assert len(comparison) == 9
assert comparison["Model"].is_unique

comparison = comparison.sort_values(
    "F1_Severe", ascending=False
).reset_index(drop=True)

comparison.to_csv(
    report_figures / "nine_classifier_comparison.csv",
    index=False
)

plot_df = comparison.sort_values("F1_Severe")

y = np.arange(len(plot_df))
height = 0.34

fig, ax = plt.subplots(figsize=(7.0, 4.4))

bars1 = ax.barh(
    y + height / 2,
    plot_df["F1_Severe"],
    height=height,
    color=BURGUNDY,
    label="Severe-class F1"
)

bars2 = ax.barh(
    y - height / 2,
    plot_df["PR_AUC"],
    height=height,
    color=BLUE,
    label="Average precision (AP)"
)

ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)

ax.set_yticks(y)
ax.set_yticklabels(plot_df["Model"])
ax.set_xlabel("Performance score")
ax.set_xlim(0, 0.29)
ax.xaxis.set_major_locator(MultipleLocator(0.05))
ax.grid(axis="x", linestyle="--", alpha=0.25)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.12),
    ncol=2,
    frameon=False
)

save_report_figure(fig, "fig01_classifier_comparison")

display(comparison.round(4))

# %%
imbalance = pd.read_csv(
    "outputs/binary_imbalance_treatment_comparison.csv"
)

methods = [
    "Baseline XGBoost",
    "Class weighting",
    "Random oversampling",
    "SMOTEN",
    "Threshold moving"
]

plot_df = (
    imbalance.set_index("Method")
    .loc[methods]
    .reset_index()
)

x = np.arange(len(plot_df))
width = 0.24

fig, ax = plt.subplots(figsize=(7.0, 3.5))

ax.bar(
    x - width,
    plot_df["Precision_Severe"],
    width,
    label="Precision",
    color=BLUE
)

ax.bar(
    x,
    plot_df["Recall_Severe"],
    width,
    label="Recall",
    color=GRAY
)

bars = ax.bar(
    x + width,
    plot_df["F1_Severe"],
    width,
    label="F1-score",
    color=BURGUNDY
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=3,
    fontsize=9
)

ax.set_xticks(x)
ax.set_xticklabels([
    "Baseline",
    "Class\nweighting",
    "Random\noversampling",
    "SMOTEN",
    "Threshold\nadjustment"
])

ax.set_ylabel("Severe-class performance")
ax.set_ylim(0, 0.22)

ax.grid(axis="y", linestyle="--", alpha=0.25)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=3,
    frameon=False
)

save_report_figure(fig, "fig02_imbalance_strategies")

# %%
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score
)

predictions = pd.read_csv(
    "outputs/binary_final_test_predictions.csv"
)

y_actual = predictions["actual"]
y_probability = predictions["prob_fatal_serious"]
y_predicted = predictions["predicted"]

assert len(predictions) == 21638
assert y_actual.sum() == 279

precision, recall, _ = precision_recall_curve(
    y_actual,
    y_probability
)

ap = average_precision_score(
    y_actual,
    y_probability
)

prevalence = y_actual.mean()

final_precision = precision_score(
    y_actual,
    y_predicted
)

final_recall = recall_score(
    y_actual,
    y_predicted
)

fig, ax = plt.subplots(figsize=(5.5, 4.0))

ax.step(
    recall,
    precision,
    where="post",
    color=BURGUNDY,
    linewidth=1.8,
    label=f"XGBoost (AP = {ap:.4f})"
)

ax.axhline(
    prevalence,
    color="gray",
    linestyle="--",
    linewidth=1.2,
    label=f"No-skill reference = {prevalence:.4f}"
)

ax.scatter(
    final_recall,
    final_precision,
    color=BLUE,
    s=55,
    zorder=5,
    label="Selected operating point"
)

ax.annotate(
    f"Precision = {final_precision:.3f}\n"
    f"Recall = {final_recall:.3f}",
    xy=(final_recall, final_precision),
    xytext=(0.43, 0.43),
    arrowprops={
        "arrowstyle": "->",
        "color": "black"
    },
    fontsize=9
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.2)
ax.legend(frameon=False, loc="upper right")

save_report_figure(fig, "fig03_precision_recall_curve")

# %%
shap_df = pd.read_csv(
    "outputs/shap_original_predictor_importance.csv"
)

name_map = {
    "REG_ADM": "Administrative region",
    "CD_ENVRN_ACCDN": "Road environment",
    "HR_ACCDN": "Time of day",
    "IND_MOTO_CYCLO": "Motorcycle involvement",
    "CD_GENRE_ACCDN": "Crash type",
    "NB_VEH_IMPLIQUES_ACCDN": "Number of vehicles",
    "CD_COND_METEO": "Weather conditions",
    "VITESSE_AUTOR": "Speed limit",
    "CD_ETAT_SURFC": "Road surface condition",
    "CD_ASPCT_ROUTE": "Road aspect",
    "JR_SEMN_ACCDN": "Day of week",
    "CD_ECLRM": "Lighting condition",
    "CD_CONFG_ROUTE": "Road configuration",
    "IND_VELO": "Bicycle involvement",
    "IND_AUTO_CAMION_LEGER": "Car/light truck",
    "CD_LOCLN_ACCDN": "Crash location",
    "MS_ACCDN": "Month",
    "CD_CATEG_ROUTE": "Road category",
    "IND_VEH_LOURD": "Heavy vehicle involvement"
}

shap_df["Predictor_label"] = (
    shap_df["Predictor"]
    .map(name_map)
    .fillna(shap_df["Predictor"])
)

plot_df = (
    shap_df.nlargest(10, "Mean_abs_SHAP")
    .sort_values("Mean_abs_SHAP")
)

fig, ax = plt.subplots(figsize=(6.5, 3.8))

bars = ax.barh(
    plot_df["Predictor_label"],
    plot_df["Mean_abs_SHAP"],
    color=BURGUNDY,
    height=0.65
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=4,
    fontsize=9
)

ax.set_xlabel("Grouped SHAP importance")

ax.set_xlim(
    0,
    plot_df["Mean_abs_SHAP"].max() * 1.18
)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.25
)

save_report_figure(fig, "fig04_shap_importance")
