"""Uncertainty interpretability models: ElasticNet, random forest and least squares.

The defaults reproduce the analysis settings of the paper.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .feature_selection import (
    DEFAULT_ATLASES,
    NOVELTY_FEATURES,
    includes_iou_adj,
    includes_novelty,
    novelty_input_features,
    select_features,
)
from .imputation import fit_imputer, impute
from .io import read_feature_table
from .metrics import METRICS, evaluate_predictions, scorers, uncertainty_weights
from .novelty import NoveltyModel


ELASTICNET_GRID = {
    "elasticnet__alpha": np.logspace(-4, 2, 9),
    "elasticnet__l1_ratio": np.linspace(0, 1, 9),
    "elasticnet__tol": [1e-3, 1e-4, 1e-5],
}
RANDOM_FOREST_GRID = {
    "rf__n_estimators": [20, 50, 100],
    "rf__max_depth": [None, 5, 10],
    "rf__min_samples_split": [2, 5],
    "rf__max_features": [None, "sqrt"],
}
_DEFAULT_GRIDS = {"elasticnet": ELASTICNET_GRID, "rf": RANDOM_FOREST_GRID, "ols": None}


@dataclass
class TrainConfig:
    """Training configuration shared by all explainers.

    ``novelty_reference_csv`` is the feature table of the segmentation model's
    training set. If it is omitted, novelty columns already present in the
    training table are used; without them the training table is the reference.
    """

    train_csv: Path
    model_out: Path
    target_column: str = "ddu"
    feature_set: str = "all"
    atlas_names: tuple[str, ...] = DEFAULT_ATLASES
    novelty_reference_csv: Path | None = None
    eval_csvs: dict[str, Path] = field(default_factory=dict)
    group_by_patient: bool = False
    weighted: bool = True
    n_repeats: int = 10
    n_jobs: int = 1
    cv_splits: int = 5
    param_grid: dict | None = None


def train_elasticnet(config: TrainConfig) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train and persist ElasticNet models. See :func:`train_model`."""

    return train_model(config, "elasticnet")


def train_random_forest(config: TrainConfig) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train and persist random forest models. See :func:`train_model`."""

    return train_model(config, "rf")


def train_ols_iou(config: TrainConfig) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train and persist least-squares models on ``IoUadj`` only. See :func:`train_model`."""

    return train_model(replace(config, feature_set="only-iou"), "ols")


def train_model(config: TrainConfig, model: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train one explainer per random seed, evaluate and persist them.

    Seeds ``0 .. n_repeats - 1`` control the cross-validation folds and the
    estimator. Returns the model artifact, the importances averaged over seeds,
    and the metrics of every seed.
    """

    if model not in _DEFAULT_GRIDS:
        raise ValueError(f"Unknown model '{model}'. Choose from {tuple(_DEFAULT_GRIDS)}.")
    if config.n_repeats < 1:
        raise ValueError("At least one repeat is required.")

    table = _labelled_rows(read_feature_table(config.train_csv), config.target_column, "the training table")
    feature_columns, novelty = _features_and_novelty(table, config)
    x, y, table = _training_matrix(table, feature_columns, novelty, config, "the training table")
    imputer = None
    if config.feature_set != "only-iou":
        # Used for new scans that have too few complete lesions of their own.
        imputer = fit_imputer(x, "the training table")
        x = impute(x, name="the training table")

    eval_sets = {}
    for name, path in config.eval_csvs.items():
        eval_table = _labelled_rows(read_feature_table(path), config.target_column, f"evaluation set '{name}'")
        eval_x, eval_y, _ = _training_matrix(eval_table, feature_columns, novelty, config, f"evaluation set '{name}'")
        eval_sets[name] = (impute(eval_x, fallback=imputer, name=f"evaluation set '{name}'"), eval_y)

    groups = patient_groups(table) if config.group_by_patient else None
    sample_weight = uncertainty_weights(y) if config.weighted else None

    pipelines, importances, metrics = [], [], []
    for seed in range(config.n_repeats):
        pipeline, row = _fit_one_seed(model, x, y, groups, sample_weight, seed, config)
        row.update(evaluate_predictions(y, pipeline.predict(x), "Train"))
        for name, (eval_x, eval_y) in eval_sets.items():
            row.update(evaluate_predictions(eval_y, pipeline.predict(eval_x), "Test", f" {name}"))
        pipelines.append(pipeline)
        metrics.append(row)
        importances.append(feature_importance_table(pipeline, feature_columns).assign(**{"Random seed": seed}))

    per_seed = pd.concat(importances, ignore_index=True)
    summary = summarize_importances(per_seed)
    metrics_table = pd.DataFrame(metrics)

    artifact = {
        "model": model,
        "pipelines": pipelines,
        "feature_columns": feature_columns,
        "feature_set": config.feature_set,
        "target_column": config.target_column,
        "novelty": novelty,
        "imputer": imputer,
    }
    config.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, config.model_out)
    summary.to_csv(config.model_out.with_suffix(".feature_importance.csv"), index=False)
    per_seed.to_csv(config.model_out.with_suffix(".feature_importance_per_seed.csv"), index=False)
    metrics_table.to_csv(config.model_out.with_suffix(".metrics.csv"), index=False)
    numeric = metrics_table.drop(columns=["Random seed", "best_params"], errors="ignore")
    numeric.agg(["mean", "std"]).to_csv(config.model_out.with_suffix(".metrics_summary.csv"))
    return artifact, summary, metrics_table


def build_pipeline(model: str, seed: int) -> Pipeline:
    """Return the unfitted pipeline of one explainer."""

    if model == "ols":
        return Pipeline([("scaler", StandardScaler()), ("ols", LinearRegression())])
    if model == "elasticnet":
        estimator = ElasticNet(random_state=seed, max_iter=100000)
    elif model == "rf":
        estimator = RandomForestRegressor(random_state=seed)
    else:
        raise ValueError(f"Unknown model '{model}'.")
    return Pipeline(
        [("variance", VarianceThreshold(threshold=1e-6)), ("scaler", StandardScaler()), (model, estimator)]
    )


def feature_importance_table(pipeline: Pipeline, feature_columns: Sequence[str]) -> pd.DataFrame:
    """Return the importances of one fitted pipeline with the original feature names.

    Linear models: coefficients of the standardized features. Random forest:
    impurity-based importances.
    """

    estimator = pipeline.steps[-1][1]
    values = estimator.coef_ if hasattr(estimator, "coef_") else estimator.feature_importances_
    return pd.DataFrame({"Feature": _used_features(pipeline, feature_columns), "Importance": values})


def original_space_coefficients(pipeline: Pipeline, feature_columns: Sequence[str]) -> pd.Series:
    """Return the coefficients of a linear pipeline per unit of the unscaled features.

    Features removed by the variance threshold have a coefficient of zero.
    """

    estimator = pipeline.steps[-1][1]
    if not hasattr(estimator, "coef_"):
        raise ValueError("Coefficients are only available for linear models (ElasticNet or least squares).")
    coefficients = pd.Series(0.0, index=list(feature_columns))
    coefficients[_used_features(pipeline, feature_columns)] = estimator.coef_ / pipeline.named_steps["scaler"].scale_
    return coefficients


def summarize_importances(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Average importances over seeds and sort by the absolute mean."""

    grouped = per_seed.groupby("Feature", sort=False)["Importance"]
    summary = pd.DataFrame({"Importance": grouped.mean(), "Importance std": grouped.std()}).reset_index()
    return summary.sort_values("Importance", key=lambda values: values.abs(), ascending=False, ignore_index=True)


def patient_groups(table: pd.DataFrame) -> np.ndarray:
    """Return the patient of every lesion, for grouped cross-validation.

    Patients come from a ``patient_id`` column if present, otherwise from the
    ``sub-XX`` part of ``case_id``, so that repeated scans stay together.
    """

    if "patient_id" in table.columns:
        patients = table["patient_id"]
        if patients.isna().any():
            raise ValueError("The 'patient_id' column has missing values.")
        patients = patients.astype(str)
    else:
        if "case_id" not in table.columns:
            raise ValueError("Grouping by patient needs a 'patient_id' or 'case_id' column.")
        patients = table["case_id"].astype(str).str.extract(r"(?:^|_)sub-([A-Za-z0-9]+)", expand=False)
        if patients.isna().any():
            raise ValueError(
                "Cannot read the patient from 'case_id': expected BIDS-like names with 'sub-XX'. "
                "Add a 'patient_id' column instead."
            )
    if patients.map(lambda value: bool(re.fullmatch(r"\d+", value))).all():
        return patients.astype(int).to_numpy()
    return patients.to_numpy(dtype=str)


def load_model(path: Path) -> dict:
    """Load a persisted model artifact."""

    artifact = joblib.load(path)
    if "pipelines" not in artifact:
        raise ValueError(f"{path} was written by an older version of this package. Train the model again.")
    return artifact


def prepare_features(artifact: dict, table: pd.DataFrame, name: str = "the feature table") -> pd.DataFrame:
    """Return the complete feature matrix a trained model needs for ``table``.

    Novelty is computed against the stored reference and missing values are
    imputed within ``table``, or from the training set if it is too small.
    For models on ``IoUadj`` only, missing values are left in place.
    """

    x = _feature_matrix(table, artifact["feature_columns"], artifact["novelty"], name)
    if artifact["imputer"] is None:
        return x
    return impute(x, fallback=artifact["imputer"], name=name)


def ensemble_predict(artifact: dict, x: pd.DataFrame) -> np.ndarray:
    """Average the predictions of the models of all seeds. Incomplete rows give NaN."""

    result = np.full(len(x), np.nan)
    complete = x.notna().all(axis=1).to_numpy()
    if complete.any():
        result[complete] = np.mean([pipeline.predict(x[complete]) for pipeline in artifact["pipelines"]], axis=0)
    return result


def predict_uncertainty(model_path: Path, features_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Predict uncertainty for a feature table with the average of all trained seeds."""

    artifact = load_model(model_path)
    table = read_feature_table(features_csv)
    result = table[[column for column in ("case_id", "filename", "lesion label") if column in table.columns]].copy()
    result["predicted_uncertainty"] = ensemble_predict(artifact, prepare_features(artifact, table))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def _fit_one_seed(
    model: str,
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    sample_weight: np.ndarray | None,
    seed: int,
    config: TrainConfig,
) -> tuple[Pipeline, dict]:
    """Select hyperparameters by cross-validation and fit on all lesions."""

    pipeline = build_pipeline(model, seed)
    fit_params = {f"{pipeline.steps[-1][0]}__sample_weight": sample_weight} if sample_weight is not None else {}
    cv = _cv(groups, len(y), config.cv_splits, seed)
    grid = config.param_grid if config.param_grid is not None else _DEFAULT_GRIDS[model]
    row: dict = {"Random seed": seed}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if grid is None:
            scores = cross_validate(
                pipeline,
                x,
                y,
                groups=groups,
                scoring=scorers(),
                cv=cv,
                n_jobs=config.n_jobs,
                params=fit_params,
                error_score="raise",
            )
            cv_scores = {name: (scores[f"test_{name}"].mean(), scores[f"test_{name}"].std()) for name in METRICS}
            pipeline.fit(x, y, **fit_params)
        else:
            search = GridSearchCV(
                pipeline,
                param_grid=grid,
                scoring=scorers(),
                refit="wR2" if config.weighted else "R2",
                cv=cv,
                n_jobs=config.n_jobs,
                error_score="raise",
            ).fit(x, y, groups=groups, **fit_params)
            best = search.best_index_
            cv_scores = {
                name: (search.cv_results_[f"mean_test_{name}"][best], search.cv_results_[f"std_test_{name}"][best])
                for name in METRICS
            }
            pipeline = search.best_estimator_
            row["best_params"] = search.best_params_

    for name, (mean, std) in cv_scores.items():
        # scikit-learn negates error metrics; report them as positive errors.
        row[f"CV {name} mean"] = mean if METRICS[name][1] else -mean
        row[f"CV {name} std"] = std
    return pipeline, row


def _cv(groups: np.ndarray | None, n_lesions: int, n_splits: int, seed: int):
    """Shuffled lesion-level folds, or shuffled patient-level folds if ``groups`` is given."""

    available = n_lesions if groups is None else len(np.unique(groups))
    unit = "lesions" if groups is None else "patients"
    if available < 2:
        raise ValueError(f"At least two {unit} are needed for cross-validation.")
    if available < n_splits:
        warnings.warn(f"Only {available} {unit}: using {available} folds instead of {n_splits}.", stacklevel=2)
        n_splits = available
    if groups is None:
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _features_and_novelty(table: pd.DataFrame, config: TrainConfig) -> tuple[list[str], NoveltyModel | None]:
    """Select the features of the training table and fit the novelty reference."""

    if not includes_novelty(config.feature_set):
        return select_features(table.columns, config.feature_set, config.atlas_names), None

    precomputed = all(column in table.columns for column in NOVELTY_FEATURES)
    if config.novelty_reference_csv is None and precomputed:
        print("Using the novelty columns of the training table.")
        return select_features(table.columns, config.feature_set, config.atlas_names), None

    if config.novelty_reference_csv is None:
        warnings.warn(
            "No novelty reference given: novelty is computed relative to the table the explainer is fitted on. "
            "This is only correct if that table is the training set of the segmentation model. "
            "Otherwise pass --novelty-reference-csv.",
            stacklevel=2,
        )
        reference = table
    else:
        reference = read_feature_table(config.novelty_reference_csv)
    inputs = novelty_input_features(table.columns, includes_iou_adj(config.feature_set), config.atlas_names)
    novelty = NoveltyModel.fit(reference, inputs)
    columns = [column for column in table.columns if column not in NOVELTY_FEATURES] + list(NOVELTY_FEATURES)
    return select_features(columns, config.feature_set, config.atlas_names), novelty


def _feature_matrix(
    table: pd.DataFrame, feature_columns: Sequence[str], novelty: NoveltyModel | None, name: str
) -> pd.DataFrame:
    """Select ``feature_columns`` by name, computing novelty if a reference is available."""

    if novelty is not None:
        table = table.drop(columns=[column for column in NOVELTY_FEATURES if column in table.columns])
        table = pd.concat([table, novelty.transform(table, name)], axis=1)
    missing = [column for column in feature_columns if column not in table.columns]
    if missing:
        raise ValueError(f"{len(missing)} model features are missing from {name}: {missing[:10]}")
    return table[list(feature_columns)].astype(float)


def _training_matrix(
    table: pd.DataFrame,
    feature_columns: Sequence[str],
    novelty: NoveltyModel | None,
    config: TrainConfig,
    name: str,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Return features (before imputation), target, and the matching rows of ``table``."""

    x = _feature_matrix(table, feature_columns, novelty, name)
    if config.feature_set == "only-iou":  # a single feature cannot be imputed from others
        keep = x.notna().all(axis=1)
        x, table = x[keep], table[keep]
    if x.empty:
        raise ValueError(f"No usable lesion in {name}.")
    return x, table[config.target_column].to_numpy(dtype=float), table


def _labelled_rows(table: pd.DataFrame, target_column: str, name: str) -> pd.DataFrame:
    if target_column not in table.columns:
        raise ValueError(f"Target column '{target_column}' is missing from {name}.")
    return table[table[target_column].notna()].reset_index(drop=True)


def _used_features(pipeline: Pipeline, feature_columns: Sequence[str]) -> list[str]:
    columns = np.asarray(feature_columns, dtype=object)
    if "variance" in pipeline.named_steps:
        columns = columns[pipeline.named_steps["variance"].get_support()]
    return columns.tolist()
