import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from uncs_interp.feature_selection import feature_group, novelty_input_features, select_features
from uncs_interp.features import _load_mriqc
from uncs_interp.io import load_member_probabilities
from uncs_interp.location import gm_overlap_table
from uncs_interp.metadata import load_metadata
from uncs_interp.mriqc import SELECTED_MRIQC_FEATURES, select_mriqc_features
from uncs_interp.radiomics import normalized_sitk_image


def test_paper_feature_counts(extracted):
    columns = [*extracted.columns, "Mahalanobis distance", "Smallest distance"]
    selected = select_features(columns, "all")
    assert len(selected) == 156
    groups = [feature_group(column) for column in selected]
    expected = {
        "segmentation quality": 1,
        "location": 19,
        "lesion intensity": 18,
        "perilesional intensity": 18,
        "predicted mask intensity": 18,
        "lesion texture": 24,
        "perilesional texture": 24,
        "lesion shape": 14,
        "novelty": 2,
        "mriqc": 13,
        "demographics": 5,
    }
    assert {group: groups.count(group) for group in groups} == expected
    assert selected == [column for column in columns if column in selected]
    assert len(select_features(columns, "no-iou")) == 155
    assert len(select_features(columns, "lesion-scale")) == 120
    assert select_features(columns, "only-iou") == ["IoUadj"]
    assert len(novelty_input_features(columns, include_iou_adj=True)) == 118
    assert len(novelty_input_features(columns, include_iou_adj=False)) == 117


def test_no_leakage(extracted):
    leaky = {"ddu", "ddu_adj", "ddu_fast", "avg_pwdice", "vvc", "global_iou", "srmi", "smi", "seoe"}
    leaky |= {"IoU", "maxIoU", "IoUadj_from_uncertainty", "# pred voxels", "patient # pred voxels"}
    leaky |= {column for column in extracted if column.startswith("Average ")}
    assert leaky <= set(extracted.columns)
    assert not leaky & set(select_features([*extracted.columns, "Mahalanobis distance"], "all"))


def test_channel_names_do_not_confuse_the_filters():
    for channel in ("mp2rage", "T1 brain", "patient_T1", "FLAIR glcm"):
        assert feature_group(f"{channel} original_shape_Sphericity") == "lesion shape"
        assert feature_group(f"surrounding {channel} original_shape_Sphericity") is None
        assert feature_group(f"patient {channel} original_firstorder_Mean") == "predicted mask intensity"
        assert feature_group(f"patient brain {channel} original_firstorder_Mean") is None


def test_missing_iou_is_explained():
    with pytest.raises(ValueError, match="no-iou"):
        select_features(["T1 original_firstorder_Mean"], "all")


def test_npz_is_transposed_to_image_space(dataset):
    probabilities = load_member_probabilities(
        dataset["members"], dataset["case"], reference_shape=dataset["image"].shape
    )
    exported = nib.load(str(dataset["members"][0] / f"{dataset['case']}.nii.gz")).get_fdata()
    assert np.array_equal(probabilities[0] >= 0.5, exported == 1)
    with pytest.raises(ValueError, match="npz-axis-order"):
        load_member_probabilities(
            dataset["members"], dataset["case"], npz_axis_order="xyz", reference_shape=dataset["image"].shape
        )


def test_wrong_axis_order_is_detected_in_cubic_volumes(tmp_path):
    probability = np.zeros((12, 12, 12), dtype=np.float32)
    probability[1:3, 4:8, 7:11] = 1
    np.savez(tmp_path / "a.npz", probabilities=np.stack([1 - probability, probability]).transpose(0, 3, 2, 1))
    nib.save(nib.Nifti1Image(probability.astype(np.uint8), np.eye(4)), str(tmp_path / "a.nii.gz"))
    assert np.array_equal(load_member_probabilities([tmp_path], "a")[0], probability)
    with pytest.raises(ValueError, match="swapped"):
        load_member_probabilities([tmp_path], "a", npz_axis_order="xyz")


def test_gm_overlap(dataset, extracted):
    # The first lesion spans x = 6..10; x < 8 is cortex. Its x = 6, 7, 8 slices have one low member each,
    # which does not change the ensemble mask: 2 of 5 slices are cortex.
    assert extracted["GM overlap"].tolist() == pytest.approx([0.4, 0.0])
    with pytest.raises(ValueError, match="shape"):
        gm_overlap_table(np.ones((3, 3, 3)), dataset["root"] / f"synthseg/{dataset['case']}_synthseg.nii.gz")


def test_intensities_are_divided_by_the_mean(dataset):
    import SimpleITK as sitk

    path = dataset["root"] / f"imagesTs/{dataset['case']}_0000.nii.gz"
    values = sitk.GetArrayFromImage(normalized_sitk_image(path)).transpose(2, 1, 0)
    mean = dataset["image"][dataset["image"] != 0].mean()
    assert np.allclose(values, (dataset["image"] - mean) / mean, atol=1e-5)


def test_metadata_always_has_both_sex_columns(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text("case_id,Age,EDSS_score,Disease_duration,Sex\n001,30,1.5,,M\n002,31,2,3,m\n")
    rows = load_metadata(path)
    assert rows["001"]["metadata Sex_f"] == 0 and rows["001"]["metadata Sex_m"] == 1
    assert np.isnan(rows["001"]["metadata Disease_duration"])


@pytest.mark.parametrize("column", ["bids_name", "case_id"])
def test_mriqc_selection(tmp_path, column):
    table = pd.DataFrame({column: ["001", "002"], **{name: [0.1, 0.2] for name in SELECTED_MRIQC_FEATURES}})
    table.assign(other=1).to_csv(tmp_path / "group.tsv", sep="\t", index=False)
    select_mriqc_features(tmp_path / "group.tsv", tmp_path / "selected.csv")
    rows = _load_mriqc(tmp_path / "selected.csv")
    assert set(rows) == {"001", "002"} and rows["002"]["cjv"] == 0.2
