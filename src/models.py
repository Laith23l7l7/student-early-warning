"""Preprocessing pipeline, the six classifiers and their hyperparameter grids."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CATEGORICAL, N_SPLITS, NUMERIC, SEED

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler}


def cv():
    return StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)


def make_preprocessor(scaler="standard", numeric=NUMERIC, categorical=CATEGORICAL):
    """Impute + scale numbers, impute + one-hot encode codes. scaler=None keeps raw values."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scaler:
        num_steps.append(("scale", SCALERS[scaler]()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # Rare codes (<20 students) share one column; unseen codes do not crash.
        ("onehot", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist", sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), list(numeric)), ("cat", cat, list(categorical))])


def classifiers():
    return {
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "SVM": SVC(random_state=SEED),
    }


# In scikit-learn 1.10 LogisticRegression uses alpha = 1/C (bigger alpha = simpler model).
GRIDS = {
    "KNN": {"clf__n_neighbors": [1, 5, 15, 31, 51, 101], "clf__weights": ["uniform", "distance"]},
    "Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 1.0]},
    "Decision Tree": {"clf__max_depth": [2, 4, 6, 8, None], "clf__min_samples_leaf": [1, 10, 30]},
    "Random Forest": {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [1, 5, 15]},
    "Logistic Regression": {"clf__alpha": [1000, 100, 10, 1, 0.1]},
    "SVM": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
}


def make_pipeline(name, params=None, **prep):
    """Because preprocessing is INSIDE the pipeline, CV refits it on each training fold."""
    pipe = Pipeline([("prep", make_preprocessor(**prep)), ("clf", classifiers()[name])])
    return pipe.set_params(**(params or {}))


def calibrated(pipe):
    """Turn model scores into calibrated probabilities (sigmoid, internal 5-fold CV)."""
    return CalibratedClassifierCV(pipe, method="sigmoid", cv=cv(), ensemble=False)
