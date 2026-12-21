"""Counterfactual explanations for linear uncertainty models.

These explanations are an addition of this toolkit and are not part of the paper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .io import read_feature_table
from .modeling import ensemble_predict, load_model, original_space_coefficients, prepare_features


DEFAULT_IMMUTABLE_PATTERNS = (
    r"^case_id$",
    r"^filename$",
    r"^lesion label$",
    r"^lesion type$",
)


@dataclass
class CounterfactualConfig:
    """Counterfactual report configuration."""

    model_path: Path
    features_csv: Path
    output_csv: Path
    target_uncertainty: float = 0.0
    top_k: int = 10
    immutable_patterns: tuple[str, ...] = DEFAULT_IMMUTABLE_PATTERNS


def explain_counterfactuals(config: CounterfactualConfig) -> pd.DataFrame:
    """Explain how features would need to change to reach target uncertainty.

    Uses the average prediction and the average coefficients of all trained seeds.
    """

    artifact = load_model(config.model_path)
    table = read_feature_table(config.features_csv)
    x = prepare_features(artifact, table)
    predictions = ensemble_predict(artifact, x)
    coefficient_table = mean_original_space_coefficients(artifact)
    mutable = [
        row
        for row in coefficient_table.to_dict("records")
        if not _is_immutable(row["Feature"], config.immutable_patterns) and abs(row["coefficient"]) > 1e-12
    ]

    rows = []
    for index, prediction in enumerate(predictions):
        if pd.isna(prediction):
            continue
        desired_delta = config.target_uncertainty - prediction
        identifiers = {
            column: table.iloc[index][column]
            for column in ("case_id", "filename", "lesion label")
            if column in table.columns
        }
        for item in mutable:
            feature = item["Feature"]
            coefficient = item["coefficient"]
            current_value = float(x.iloc[index][feature])
            required_change = desired_delta / coefficient
            rows.append(
                {
                    **identifiers,
                    "predicted_uncertainty": float(prediction),
                    "target_uncertainty": config.target_uncertainty,
                    "feature": feature,
                    "current_value": current_value,
                    "current_value_imputed": feature in table.columns and bool(pd.isna(table.iloc[index][feature])),
                    "required_value": current_value + required_change,
                    "required_change": required_change,
                    "direction": "increase" if required_change > 0 else "decrease",
                    "absolute_change": abs(required_change),
                    "model_coefficient": coefficient,
                    "note": "One-feature counterfactual; changes are descriptive, not clinically actionable.",
                }
            )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = (
            result.sort_values(["case_id", "lesion label", "absolute_change"])
            .groupby([column for column in ("case_id", "lesion label") if column in result.columns], dropna=False)
            .head(config.top_k)
            .reset_index(drop=True)
        )
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(config.output_csv, index=False)
    return result


def mean_original_space_coefficients(artifact: dict) -> pd.DataFrame:
    """Average the unscaled-feature coefficients over the models of all seeds."""

    columns = artifact["feature_columns"]
    per_seed = [original_space_coefficients(pipeline, columns) for pipeline in artifact["pipelines"]]
    mean = pd.concat(per_seed, axis=1).mean(axis=1)
    return pd.DataFrame({"Feature": columns, "coefficient": mean.to_numpy()})


def _is_immutable(feature: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, feature) for pattern in patterns)
