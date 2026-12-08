import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline

from .data import make_preprocessor


def train_model(kind, X_train, y_train, X_val, y_val, seed=42):
    if kind == "logreg":
        clf = LogisticRegression(max_iter=2000)
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5,
                n_jobs=-1, random_state=seed)
    else:
        raise ValueError(f"unknown model: {kind}")

    # preprocessing is inside the pipeline so it is only fitted on train data
    model = Pipeline([("prep", make_preprocessor(X_train)), ("clf", clf)])
    model.fit(X_train, y_train)

    p_val = model.predict_proba(X_val)[:, 1]
    scores = {"val_accuracy": accuracy_score(y_val, p_val >= 0.5),
            "val_auc": roc_auc_score(y_val, p_val)}
    return model, scores


# threshold that shortlists the top `rate` of candidates
def rate_matched_threshold(scores, rate):
    return float(np.quantile(scores, 1 - rate))