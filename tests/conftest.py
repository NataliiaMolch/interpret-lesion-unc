"""Synthetic data only: no test uses clinical data."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from uncs_interp.features import FeatureExtractionConfig, extract_features
from uncs_interp.mriqc import SELECTED_MRIQC_FEATURES

SHAPE = (30, 26, 22)  # different sizes, so that a wrong axis order changes the shape


def _write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(values, np.eye(4)), str(path))


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """One small nnU-Net-like dataset with all optional inputs."""

    root = tmp_path_factory.mktemp("dataset")
    rng = np.random.default_rng(0)
    case = "sub-01_ses-01"
    image = np.zeros(SHAPE, dtype=np.float32)
    image[2:-2, 2:-2, 2:-2] = rng.normal(100, 15, tuple(size - 4 for size in SHAPE))
    truth = np.zeros(SHAPE, dtype=np.uint8)
    truth[6:11, 6:10, 6:9] = 1
    truth[20:24, 14:19, 12:16] = 1
    _write(root / f"imagesTs/{case}_0000.nii.gz", image)
    _write(root / f"labelsTs/{case}.nii.gz", truth)
    members = []
    for member in range(3):
        probability = np.where(truth, 0.9, 0.05).astype(np.float32)
        probability[6 + member, 6:10, 6:9] = 0.4
        folder = root / f"fold_{member}"
        folder.mkdir()
        # nnU-Net v2 layout: class, z, y, x
        zyx = probability.transpose(2, 1, 0)
        np.savez(folder / f"{case}.npz", probabilities=np.stack([1 - zyx, zyx]))
        _write(folder / f"{case}.nii.gz", (probability >= 0.5).astype(np.uint8))
        members.append(folder)

    synthseg = np.zeros(SHAPE, dtype=np.int16)
    synthseg[:8] = 3
    _write(root / f"synthseg/{case}_synthseg.nii.gz", synthseg)

    labels = "".join(f'<label index="{index}">Structure {index}</label>' for index in range(9))
    (root / "MNI.xml").write_text(f"<atlas><data>{labels}</data></atlas>")
    _write(root / "left.nii.gz", rng.integers(0, 10, SHAPE).astype(np.int16))
    _write(root / "right.nii.gz", rng.integers(0, 10, SHAPE).astype(np.int16))
    (root / "atlas.json").write_text(
        '{"atlases": [{"name": "MNI", "root": "%s", "left": "left.nii.gz", "right": "right.nii.gz", '
        '"labels_xml": "MNI.xml"}]}' % root
    )
    mriqc = {name: [1.0] for name in SELECTED_MRIQC_FEATURES}
    pd.DataFrame({"case_id": [case], "unused_iqm": [1.0], **mriqc}).to_csv(root / "mriqc.csv", index=False)
    pd.DataFrame(
        {"case_id": [case], "Age": [40], "EDSS_score": [2.5], "Disease_duration": [8], "Sex": ["F"]}
    ).to_csv(root / "metadata.csv", index=False)
    return {"root": root, "case": case, "members": members, "image": image, "truth": truth}


@pytest.fixture(scope="session")
def extracted(dataset):
    """Features extracted with every optional input, including real PyRadiomics output."""

    root = dataset["root"]
    return extract_features(
        FeatureExtractionConfig(
            dataset_dir=root,
            predictions=dataset["members"],
            output_csv=root / "features.csv",
            labels_subdir="labelsTs",
            atlas_config=root / "atlas.json",
            synthseg_dir=root / "synthseg",
            mriqc_csv=root / "mriqc.csv",
            metadata_csv=root / "metadata.csv",
        )
    )


@pytest.fixture(scope="session")
def make_table():
    """Return a function that creates random feature tables with a handful of real feature names."""

    lesion = [f"MNI Structure {i} {side}" for i in range(2) for side in "LR"] + [
        "GM overlap",
        "T1 original_firstorder_Mean",
        "T1 original_glcm_Contrast",
        "T1 original_shape_VoxelVolume",
        "surrounding T1 original_firstorder_Mean",
    ]
    patient = ["patient T1 original_firstorder_Mean", "mriqc cjv", "metadata Age"]

    def make(n, seed=0, missing=0.0):
        rng = np.random.default_rng(seed)
        table = pd.DataFrame(rng.normal(size=(n, len(lesion))) * np.arange(1, len(lesion) + 1), columns=lesion)
        table[lesion] = table[lesion].mask(rng.random((n, len(lesion))) < missing)
        for column in patient:
            table[column] = rng.normal(size=n)
        table["IoUadj"] = rng.random(n)
        table["ddu"] = np.clip(0.8 - 0.6 * table["IoUadj"] + 0.05 * rng.normal(size=n), 0, 1)
        table["ddu_adj"] = table["ddu"] + 1e-3 * rng.normal(size=n)
        table["Average entropy_of_expected"] = table["ddu"]
        table["# pred voxels"] = 5
        table.insert(0, "lesion label", np.arange(1, n + 1))
        table.insert(0, "case_id", [f"sub-{i % 12 + 1:02d}_ses-{i % 2 + 1:02d}" for i in range(n)])
        return table

    return make
