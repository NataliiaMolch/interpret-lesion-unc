"""Optional patient demographics and clinical information."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


_NUMERIC_COLUMNS = ("Age", "EDSS_score", "Disease_duration")
METADATA_FEATURES = tuple(f"metadata {name}" for name in (*_NUMERIC_COLUMNS, "Sex_f", "Sex_m"))


def load_metadata(path: Path | None) -> dict[str, dict[str, float]]:
    """Load demographics keyed by case id.

    The CSV needs the columns ``case_id``, ``Age``, ``EDSS_score``,
    ``Disease_duration`` and ``Sex`` (``f``/``m``, case-insensitive). Both sex
    indicator columns are always created. Missing values stay missing and are
    imputed when a model is trained; a missing sex sets both indicators to 0.
    """

    if path is None:
        return {}
    table = pd.read_csv(path, dtype={"case_id": str})
    missing = [column for column in ("case_id", *_NUMERIC_COLUMNS, "Sex") if column not in table.columns]
    if missing:
        raise ValueError(f"Metadata CSV {path} is missing the columns {missing}.")
    if table["case_id"].duplicated().any():
        raise ValueError(f"Metadata CSV {path} contains duplicated case_id values.")
    sex = table["Sex"].astype("string").str.strip().str.lower()
    if not sex.dropna().isin(["f", "m"]).all():
        raise ValueError(f"Metadata CSV {path}: 'Sex' must be 'f' or 'm'.")

    result = pd.DataFrame({f"metadata {name}": pd.to_numeric(table[name]) for name in _NUMERIC_COLUMNS})
    for value in ("f", "m"):
        result[f"metadata Sex_{value}"] = (sex == value).fillna(False).astype(float)
    result.index = table["case_id"]
    return result.to_dict("index")
