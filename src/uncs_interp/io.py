"""I/O helpers for nnU-Net-style datasets and predictions."""

from __future__ import annotations

import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


NIFTI_SUFFIXES = (".nii.gz", ".nii")
NPZ_AXIS_ORDERS = ("zyx", "xyz")


def read_feature_table(path: Path) -> pd.DataFrame:
    """Read a feature CSV, keeping identifiers such as ``001`` as text."""

    return pd.read_csv(path, dtype={"case_id": str, "filename": str, "patient_id": str})


def strip_nii_suffix(path: Path) -> str:
    """Return a NIfTI stem without ``.nii`` or ``.nii.gz``."""

    name = path.name
    for suffix in NIFTI_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def case_id_from_image(path: Path) -> str:
    """Return nnU-Net case id by removing the channel suffix ``_0000``."""

    stem = strip_nii_suffix(path)
    return re.sub(r"_\d{4}$", "", stem)


def discover_images(images_dir: Path) -> dict[str, dict[str, Path]]:
    """Discover nnU-Net images grouped by case id and channel id."""

    cases: dict[str, dict[str, Path]] = {}
    for path in sorted(images_dir.glob("*.nii*")):
        stem = strip_nii_suffix(path)
        match = re.match(r"(.+)_(\d{4})$", stem)
        if not match:
            continue
        case_id, channel = match.groups()
        cases.setdefault(case_id, {})[channel] = path
    return cases


def load_dataset_json(dataset_dir: Path) -> dict:
    """Load nnU-Net ``dataset.json`` when present."""

    path = dataset_dir / "dataset.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def channel_names(dataset_dir: Path, channels: list[str]) -> dict[str, str]:
    """Resolve human-readable channel names from ``dataset.json`` when available."""

    dataset_json = load_dataset_json(dataset_dir)
    raw = dataset_json.get("channel_names") or dataset_json.get("modality") or {}
    resolved: dict[str, str] = {}
    for channel in channels:
        index = int(channel)
        resolved[channel] = str(raw.get(str(index), raw.get(index, f"modality_{channel}")))
    return resolved


def discover_labels(labels_dir: Path | None) -> dict[str, Path]:
    """Discover label files keyed by case id."""

    if labels_dir is None:
        return {}
    return {strip_nii_suffix(path): path for path in sorted(labels_dir.glob("*.nii*"))}


def load_nifti(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    """Load a NIfTI image as float data plus the image object."""

    image = nib.load(str(path))
    return image.get_fdata(), image


def load_probability(
    path: Path,
    class_index: int = 1,
    npz_axis_order: str = "zyx",
) -> tuple[np.ndarray, nib.Nifti1Image | None]:
    """Load a lesion-class probability map in x, y, z order.

    nnU-Net v2 stores ``.npz`` probabilities as ``(class, z, y, x)``, while images
    are loaded as x, y, z. ``.npz`` arrays are therefore transposed unless
    ``npz_axis_order`` is ``"xyz"``. NIfTI maps are never transposed.
    """

    if npz_axis_order not in NPZ_AXIS_ORDERS:
        raise ValueError(f"Unknown axis order '{npz_axis_order}'. Choose from {NPZ_AXIS_ORDERS}.")

    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        for key in ("probabilities", "softmax", "pred_probs", "arr_0"):
            if key in data.files:
                values = data[key]
                break
        else:
            raise ValueError(f"No known probability key found in {path}. Keys: {data.files}")
        if values.ndim == 4:
            if values.shape[0] <= class_index:
                raise ValueError(f"Class index {class_index} not available in {path} with shape {values.shape}.")
            values = values[class_index]
        if values.ndim != 3:
            raise ValueError(f"Expected a 3D probability map in {path}, got shape {values.shape}.")
        if npz_axis_order == "zyx":
            values = values.transpose(2, 1, 0)
        return np.asarray(values, dtype=np.float32), None

    values, image = load_nifti(path)
    return np.asarray(values, dtype=np.float32), image


def prediction_path(member_dir: Path, case_id: str) -> Path:
    """Find a member prediction for ``case_id``."""

    candidates = [
        member_dir / f"{case_id}.npz",
        member_dir / f"{case_id}.nii.gz",
        member_dir / f"{case_id}.nii",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No prediction found for case {case_id} in {member_dir}. Expected .npz, .nii.gz, or .nii."
    )


def load_member_probabilities(
    member_dirs: list[Path],
    case_id: str,
    class_index: int = 1,
    npz_axis_order: str = "zyx",
    reference_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Load all member probability maps for one case in x, y, z order.

    Maps are checked against ``reference_shape``, the shape of the image. If
    nnU-Net's exported segmentation is stored next to an ``.npz`` file, it is
    also used to detect a wrong axis order, which a shape check cannot reveal
    when dimensions are equal.
    """

    probabilities = []
    for member_dir in member_dirs:
        path = prediction_path(member_dir, case_id)
        probability, _ = load_probability(path, class_index=class_index, npz_axis_order=npz_axis_order)
        if reference_shape is not None and probability.shape != tuple(reference_shape):
            hint = " Check --npz-axis-order." if probability.shape[::-1] == tuple(reference_shape) else ""
            raise ValueError(
                f"Prediction {path} has shape {probability.shape} but the image has shape "
                f"{tuple(reference_shape)}.{hint}"
            )
        if path.suffix == ".npz":
            _check_exported_segmentation(probability, path, class_index)
        probabilities.append(probability)
    shapes = {probability.shape for probability in probabilities}
    if len(shapes) != 1:
        raise ValueError(f"Prediction shapes differ for {case_id}: {sorted(shapes)}")
    return np.stack(probabilities, axis=0)


def _check_exported_segmentation(probability: np.ndarray, npz_path: Path, class_index: int) -> None:
    """Raise if the exported segmentation matches the probability map better after swapping x and z."""

    candidates = [npz_path.with_suffix(suffix) for suffix in NIFTI_SUFFIXES]
    exported_path = next((path for path in candidates if path.exists()), None)
    if exported_path is None:
        return
    exported = np.asarray(nib.load(str(exported_path)).dataobj)
    if exported.shape != probability.shape or not np.all(exported == np.round(exported)):
        return
    exported = exported == class_index
    predicted = probability >= 0.5
    swapped = predicted.transpose(2, 1, 0)
    if swapped.shape != exported.shape:
        return
    if np.logical_and(swapped, exported).sum() > np.logical_and(predicted, exported).sum():
        raise ValueError(
            f"{npz_path} matches the segmentation {exported_path} better with its x and z axes swapped. "
            "Check --npz-axis-order."
        )


def save_like(reference: nib.Nifti1Image, values: np.ndarray, output_path: Path) -> None:
    """Save ``values`` with affine/header copied from ``reference``."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(values, reference.affine, reference.header), str(output_path))
