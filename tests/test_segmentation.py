import numpy as np
import pytest

from uncs_interp.evaluation import (
    EvaluationConfig,
    brain_mask_from_image,
    dice,
    evaluate_segmentation,
    lesion_detection,
    normalized_dice,
)
from uncs_interp.uncertainty import single_lesion_uncertainty, voxel_uncertainties


def test_evaluate(dataset, tmp_path):
    config = EvaluationConfig(dataset["root"], dataset["members"], tmp_path / "metrics.csv")
    row = evaluate_segmentation(config).iloc[0]
    assert row["DSC"] == row["LF1"] == row["LPPV"] == row["LTPR"] == 1


def test_conventions_without_lesions():
    empty, lesion = np.zeros((6, 6, 6), bool), np.zeros((6, 6, 6), bool)
    lesion[1:3, 1:3, 1:3] = True
    assert dice(empty, empty) == normalized_dice(empty, empty) == 1
    assert dice(lesion, empty) == normalized_dice(lesion, empty) == dice(empty, lesion) == 0
    scores = {
        name: tuple(lesion_detection(*masks)[key] for key in ("LF1", "LPPV", "LTPR"))
        for name, masks in {"none": (empty, empty), "fp": (lesion, empty), "fn": (empty, lesion)}.items()
    }
    assert scores == {"none": (1, 1, 1), "fp": (0, 0, 1), "fn": (0, 0, 0)}


def test_normalized_dice_scales_false_positives():
    truth, prediction = np.zeros(1000, bool), np.zeros(1000, bool)
    truth[:10] = True
    prediction[5:20] = True
    r = 2e-5
    scale = (1 - r) * 10 / (r * 990)
    assert normalized_dice(prediction, truth) == pytest.approx(10 / (scale * 10 + 10 + 5))
    assert dice(prediction, truth) == pytest.approx(10 / 25)


def test_brain_mask_keeps_enclosed_zeros():
    image = np.zeros((9, 9, 9))
    image[2:7, 2:7, 2:7] = 1
    image[4, 4, 4] = 0
    assert brain_mask_from_image(image).sum() == 125
    assert brain_mask_from_image(image + 1).all()


def test_dilation_is_26_connected():
    labels = np.zeros((7, 7, 7), int)
    labels[3, 3, 3] = 1
    probabilities = np.zeros((2, 7, 7, 7))
    probabilities[:, 2, 2, 2] = 0.5  # a diagonal neighbour, reached only with the full 3x3x3 element
    result = single_lesion_uncertainty(
        labels, 1, np.zeros((2, 7, 7, 7), int), probabilities, voxel_uncertainties(probabilities), None, n_dilation=1
    )
    assert result["Average entropy_of_expected__1"] == pytest.approx(np.log(2) / 27, rel=1e-4)
