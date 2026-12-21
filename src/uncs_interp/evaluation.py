"""Voxel- and lesion-scale segmentation quality of the ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .io import discover_images, discover_labels, load_member_probabilities, load_nifti
from .segmentation import label_components, labels_without_background, threshold_probability


@dataclass
class EvaluationConfig:
    """Configuration for segmentation evaluation. Defaults are the settings of the paper."""

    dataset_dir: Path
    predictions: list[Path]
    output_csv: Path
    images_subdir: str = "imagesTs"
    labels_subdir: str = "labelsTs"
    class_index: int = 1
    ensemble_threshold: float = 0.5
    min_lesion_size: int = 2
    npz_axis_order: str = "zyx"
    ndsc_r: float = 2e-5
    brain_mask_dir: Path | None = None
    brain_mask_pattern: str = "{case_id}.nii.gz"


def dice(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Dice similarity coefficient (DSC); 1 if both masks are empty."""

    return normalized_dice(y_pred, y_true, r=None)


def normalized_dice(y_pred: np.ndarray, y_true: np.ndarray, r: float | None = 2e-5) -> float:
    """Normalized DSC (nDSC) at the reference lesion load ``r``; 1 if both masks are empty.

    False positives are scaled according to the lesion load of the scan, so the
    result depends on the number of voxels: pass the voxels of the brain only.
    ``r=None`` disables the scaling and gives the DSC.
    """

    y_pred, y_true = np.asarray(y_pred, dtype=bool), np.asarray(y_true, dtype=bool)
    n_true = int(y_true.sum())
    if n_true + int(y_pred.sum()) == 0:
        return 1.0
    scale = 1.0
    if r is not None and 0 < n_true < y_true.size:
        scale = (1 - r) * n_true / (r * (y_true.size - n_true))
    tp = np.logical_and(y_pred, y_true).sum()
    fp = np.logical_and(y_pred, ~y_true).sum()
    fn = np.logical_and(~y_pred, y_true).sum()
    return float(2 * tp / (scale * fp + 2 * tp + fn))


def lesion_detection(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Lesion-scale F1 (LF1), precision (LPPV) and recall (LTPR).

    Any non-zero overlap counts as a detection. True positives are counted over
    predicted lesions, false negatives over ground-truth lesions. Scans without
    lesions: all metrics are 1 if nothing is predicted either; without predicted
    lesions LPPV is 0 if a lesion was missed; without ground-truth lesions LTPR is 1.
    """

    y_pred, y_true = np.asarray(y_pred, dtype=bool), np.asarray(y_true, dtype=bool)
    pred_labels, n_pred = label_components(y_pred)
    true_labels, n_true = label_components(y_true)
    tp = len(labels_without_background(pred_labels[y_true]))
    fp = n_pred - tp
    fn = n_true - len(labels_without_background(true_labels[y_pred]))
    return {
        "LF1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 1.0,
        "LPPV": tp / (tp + fp) if tp + fp > 0 else (1.0 if fn == 0 else 0.0),
        "LTPR": tp / (tp + fn) if tp + fn > 0 else 1.0,
        "TP lesions": tp,
        "FP lesions": fp,
        "FN lesions": fn,
        "# gt lesions": n_true,
        "# pred lesions": n_pred,
    }


def brain_mask_from_image(image: np.ndarray) -> np.ndarray:
    """Return the brain mask of a skull-stripped image.

    The background is the 26-connected zero region that contains the corner
    voxel; zero voxels enclosed by the brain stay in the mask. An image without
    zero background (not skull-stripped) gives a mask of the full volume.
    """

    if image[0, 0, 0] != 0:
        return np.ones(image.shape, dtype=bool)
    background, _ = label_components(image == 0)
    return background != background[0, 0, 0]


def evaluate_segmentation(config: EvaluationConfig) -> pd.DataFrame:
    """Evaluate the ensemble segmentation of every case and save per-case metrics.

    All metrics are computed inside the brain mask. The mean and standard
    deviation over cases are saved next to ``output_csv``.
    """

    cases = discover_images(config.dataset_dir / config.images_subdir)
    labels = discover_labels(config.dataset_dir / config.labels_subdir)
    if not cases:
        raise ValueError(f"No nnU-Net images found in {config.dataset_dir / config.images_subdir}.")
    missing = [case_id for case_id in cases if case_id not in labels]
    if missing:
        raise ValueError(f"No ground truth for {len(missing)} cases: {missing[:10]}")

    rows = []
    for case_id, channels in cases.items():
        image, _ = load_nifti(next(iter(channels.values())))
        y_true = load_nifti(labels[case_id])[0] > 0
        probabilities = load_member_probabilities(
            config.predictions,
            case_id,
            config.class_index,
            npz_axis_order=config.npz_axis_order,
            reference_shape=image.shape,
        )
        if config.brain_mask_dir is not None:
            path = config.brain_mask_dir / config.brain_mask_pattern.format(case_id=case_id)
            brain = load_nifti(path)[0] > 0
        else:
            brain = brain_mask_from_image(image)
        for name, mask in (("Ground truth", y_true), ("Brain mask", brain)):
            if mask.shape != image.shape:
                raise ValueError(f"{name} of {case_id} has shape {mask.shape}, but the image has {image.shape}.")

        y_pred = threshold_probability(
            np.where(brain, probabilities.mean(axis=0), 0.0),
            threshold=config.ensemble_threshold,
            min_size=config.min_lesion_size,
        ).astype(bool)
        y_true = y_true & brain
        rows.append(
            {
                "case_id": case_id,
                "DSC": dice(y_pred[brain], y_true[brain]),
                "nDSC": normalized_dice(y_pred[brain], y_true[brain], r=config.ndsc_r),
                **lesion_detection(y_pred, y_true),
            }
        )

    result = pd.DataFrame(rows)
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(config.output_csv, index=False)
    summary = result[["DSC", "nDSC", "LF1", "LPPV", "LTPR"]].agg(["mean", "std"])
    summary.to_csv(config.output_csv.with_suffix(".summary.csv"))
    print(summary.to_string())
    return result
