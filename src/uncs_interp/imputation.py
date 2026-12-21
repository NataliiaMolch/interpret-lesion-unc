"""K-nearest-neighbour imputation, fitted separately on every set of lesions."""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.impute import KNNImputer


MIN_COMPLETE_LESIONS = 5  # number of neighbours used by KNNImputer


def fit_imputer(features: pd.DataFrame, name: str = "table") -> KNNImputer:
    """Fit a 5-neighbour, uniformly weighted imputer on the complete rows of ``features``."""

    complete = features.dropna(axis=0)
    if len(complete) < MIN_COMPLETE_LESIONS:
        incomplete = features.columns[features.isna().any()].tolist()
        raise ValueError(
            f"Only {len(complete)} of {len(features)} lesions in {name} have no missing feature; "
            f"at least {MIN_COMPLETE_LESIONS} are needed for imputation. Incomplete columns: {incomplete}."
        )
    return KNNImputer(n_neighbors=MIN_COMPLETE_LESIONS).fit(complete.astype(float))


def impute(features: pd.DataFrame, fallback: KNNImputer | None = None, name: str = "table") -> pd.DataFrame:
    """Impute ``features`` from its own complete rows.

    If the set has missing values but too few complete lesions, for example a
    single new scan, ``fallback`` (an imputer fitted on the training set, with
    the same columns) is used and a warning is shown.
    """

    if not features.isna().any(axis=None):
        return features.astype(float)
    if fallback is not None and len(features.dropna(axis=0)) < MIN_COMPLETE_LESIONS:
        warnings.warn(
            f"Fewer than {MIN_COMPLETE_LESIONS} complete lesions in {name}: missing features are imputed "
            "from the training set of the model instead.",
            stacklevel=2,
        )
        imputer = fallback
    else:
        imputer = fit_imputer(features, name)
    return pd.DataFrame(imputer.transform(features.astype(float)), columns=features.columns, index=features.index)
