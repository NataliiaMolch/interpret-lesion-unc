"""Explicit selection of explanatory features by group.

Features are chosen from an allow-list. Uncertainty measures, identifiers, voxel
counts and segmentation-quality measures other than ``IoUadj`` are never
selected, whatever else a feature table contains.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Sequence

from .metadata import METADATA_FEATURES
from .mriqc import SELECTED_MRIQC_FEATURES


FEATURE_SETS = ("all", "lesion-scale", "no-iou", "only-iou")
DEFAULT_ATLASES = ("MNI",)
IOU_FEATURE = "IoUadj"
GM_FEATURE = "GM overlap"
NOVELTY_FEATURES = ("Mahalanobis distance", "Smallest distance")

# Region prefix -> PyRadiomics classes kept for that region. The empty prefix is
# the lesion itself; "patient" is the full predicted lesion mask. Regions that
# are absent here (patient surrounding, patient brain) are dropped entirely.
_RADIOMICS_KEPT = {
    "": ("firstorder", "glcm", "shape"),
    "surrounding": ("firstorder", "glcm"),
    "patient": ("firstorder",),
}
_RADIOMICS_PATTERN = re.compile(
    r"^(?:(?P<region>patient brain|patient surrounding|patient|surrounding) )?"
    r"(?P<channel>.+) original_(?P<feature_class>[^_]+)_(?P<feature>.+)$"
)

LESION_SCALE_GROUPS = (
    "location",
    "lesion intensity",
    "perilesional intensity",
    "lesion texture",
    "perilesional texture",
    "lesion shape",
)
PATIENT_SCALE_GROUPS = ("predicted mask intensity", "mriqc", "demographics")
_RADIOMICS_GROUPS = {
    ("", "firstorder"): "lesion intensity",
    ("surrounding", "firstorder"): "perilesional intensity",
    ("patient", "firstorder"): "predicted mask intensity",
    ("", "glcm"): "lesion texture",
    ("surrounding", "glcm"): "perilesional texture",
    ("", "shape"): "lesion shape",
}


def feature_group(column: str, atlas_names: Sequence[str] = DEFAULT_ATLASES) -> str | None:
    """Return the feature group of ``column``, or ``None`` if it is not an explanatory feature."""

    if column == IOU_FEATURE:
        return "segmentation quality"
    if column in NOVELTY_FEATURES:
        return "novelty"
    if column == GM_FEATURE:
        return "location"
    if column in METADATA_FEATURES:
        return "demographics"
    if column.startswith("mriqc "):
        return "mriqc" if column[len("mriqc ") :] in SELECTED_MRIQC_FEATURES else None
    match = _RADIOMICS_PATTERN.match(column)
    if match:
        region = match["region"] or ""
        if match["feature_class"] in _RADIOMICS_KEPT.get(region, ()):
            return _RADIOMICS_GROUPS[(region, match["feature_class"])]
        return None
    if any(column.startswith(f"{atlas} ") for atlas in atlas_names):
        return "location"
    return None


def _groups_of(feature_set: str) -> tuple[str, ...]:
    if feature_set == "all":
        return ("segmentation quality", *LESION_SCALE_GROUPS, "novelty", *PATIENT_SCALE_GROUPS)
    if feature_set == "lesion-scale":
        return ("segmentation quality", *LESION_SCALE_GROUPS, "novelty")
    if feature_set == "no-iou":
        return (*LESION_SCALE_GROUPS, "novelty", *PATIENT_SCALE_GROUPS)
    if feature_set == "only-iou":
        return ("segmentation quality",)
    raise ValueError(f"Unknown feature set '{feature_set}'. Choose from {FEATURE_SETS}.")


def includes_iou_adj(feature_set: str) -> bool:
    """Whether ``IoUadj`` is one of the explanatory features of ``feature_set``."""

    return "segmentation quality" in _groups_of(feature_set)


def includes_novelty(feature_set: str) -> bool:
    """Whether the novelty features belong to ``feature_set``."""

    return "novelty" in _groups_of(feature_set)


def select_features(
    columns: Iterable[str],
    feature_set: str = "all",
    atlas_names: Sequence[str] = DEFAULT_ATLASES,
) -> list[str]:
    """Return the features of ``feature_set`` present in ``columns``, in their original order."""

    columns = list(columns)
    wanted = _groups_of(feature_set)
    if includes_iou_adj(feature_set) and IOU_FEATURE not in columns:
        raise ValueError(
            f"Feature set '{feature_set}' needs the '{IOU_FEATURE}' column, which requires ground truth. "
            "Use the 'no-iou' feature set for data without ground truth."
        )
    groups = {column: feature_group(column, atlas_names) for column in columns}
    selected = [column for column in columns if groups[column] in wanted]
    if not selected:
        raise ValueError(f"No feature of the '{feature_set}' set is present in the table.")
    missing = [group for group in wanted if group not in groups.values()]
    if missing:
        warnings.warn(
            f"Feature set '{feature_set}' is incomplete: no column found for {', '.join(missing)}.",
            stacklevel=2,
        )
    return selected


def novelty_input_features(
    columns: Iterable[str],
    include_iou_adj: bool = True,
    atlas_names: Sequence[str] = DEFAULT_ATLASES,
) -> list[str]:
    """Return the lesion-scale features from which novelty is computed, in their original order."""

    columns = list(columns)
    if include_iou_adj and IOU_FEATURE not in columns:
        raise ValueError(f"Novelty with '{IOU_FEATURE}' was requested, but the column is missing.")
    wanted = set(LESION_SCALE_GROUPS) | ({"segmentation quality"} if include_iou_adj else set())
    selected = [column for column in columns if feature_group(column, atlas_names) in wanted]
    if not selected:
        raise ValueError("No lesion-scale feature is available for the novelty computation.")
    return selected
