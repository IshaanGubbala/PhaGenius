from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut


def leave_one_study_out_validation(X, y, study_labels, model_class):
    """Validate model by leaving out entire studies."""
    logo = LeaveOneGroupOut()
    results = []

    for train_idx, test_idx in logo.split(X, y, study_labels):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        study = study_labels.iloc[test_idx].iloc[0]

        model = model_class()
        model.fit(X_train, y_train)

        y_pred = model.predict_proba(X_test)[:, 1]

        if len(np.unique(y_test)) < 2:
            continue

        results.append(
            {
                "study": study,
                "n_samples": len(y_test),
                "auc_roc": roc_auc_score(y_test, y_pred),
                "n_positive": int(y_test.sum()),
                "n_negative": int(len(y_test) - y_test.sum()),
            }
        )

    return pd.DataFrame(results)


def leave_one_pathogen_out_validation(X, y, pathogen_labels, model_class):
    """Validate model by leaving out entire pathogen species."""
    logo = LeaveOneGroupOut()
    results = []

    for train_idx, test_idx in logo.split(X, y, pathogen_labels):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pathogen = pathogen_labels.iloc[test_idx].iloc[0]

        model = model_class()
        model.fit(X_train, y_train)

        y_pred = model.predict_proba(X_test)[:, 1]

        if len(np.unique(y_test)) < 2:
            continue

        results.append(
            {
                "pathogen": pathogen,
                "n_samples": len(y_test),
                "auc_roc": roc_auc_score(y_test, y_pred),
            }
        )

    return pd.DataFrame(results)
