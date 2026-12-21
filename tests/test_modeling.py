import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, KFold

from uncs_interp.counterfactual import CounterfactualConfig, explain_counterfactuals, mean_original_space_coefficients
from uncs_interp.imputation import impute
from uncs_interp.metrics import weighted_mean_absolute_error, weighted_r2_score
from uncs_interp.modeling import (
    ELASTICNET_GRID,
    RANDOM_FOREST_GRID,
    TrainConfig,
    _cv,
    ensemble_predict,
    load_model,
    patient_groups,
    predict_uncertainty,
    prepare_features,
    train_elasticnet,
    train_ols_iou,
    train_random_forest,
)
from uncs_interp.novelty import NoveltyModel, add_novelty_features

SMALL_GRID = {"elasticnet__alpha": [1e-3, 1e-1], "elasticnet__l1_ratio": [0.5]}
pytestmark = [
    pytest.mark.filterwarnings("ignore:Feature set"),
    pytest.mark.filterwarnings("ignore:No novelty reference"),
]


@pytest.fixture(scope="module")
def trained(tmp_path_factory, make_table):
    root = tmp_path_factory.mktemp("model")
    make_table(120, seed=1, missing=0.03).to_csv(root / "train.csv", index=False)
    make_table(60, seed=2, missing=0.03).to_csv(root / "test.csv", index=False)
    config = TrainConfig(
        train_csv=root / "train.csv",
        model_out=root / "model.joblib",
        eval_csvs={"test_in": root / "test.csv"},
        n_repeats=3,
        param_grid=SMALL_GRID,
    )
    artifact, importances, metrics = train_elasticnet(config)
    return root, artifact, importances, metrics


def test_defaults_are_the_paper_settings(tmp_path):
    config = TrainConfig(train_csv=tmp_path, model_out=tmp_path)
    assert (config.feature_set, config.n_repeats, config.cv_splits) == ("all", 10, 5)
    assert config.weighted and not config.group_by_patient and config.param_grid is None
    assert np.allclose(ELASTICNET_GRID["elasticnet__alpha"], np.logspace(-4, 2, 9))
    assert np.allclose(ELASTICNET_GRID["elasticnet__l1_ratio"], np.linspace(0, 1, 9))
    assert ELASTICNET_GRID["elasticnet__tol"] == [1e-3, 1e-4, 1e-5]
    assert RANDOM_FOREST_GRID == {
        "rf__n_estimators": [20, 50, 100],
        "rf__max_depth": [None, 5, 10],
        "rf__min_samples_split": [2, 5],
        "rf__max_features": [None, "sqrt"],
    }


def test_weighted_metrics():
    y, prediction = np.array([0.1, 0.5, 0.9]), np.array([0.2, 0.4, 0.7])
    weights = y / np.linalg.norm(y)
    mean = np.average(y, weights=weights)
    expected = 1 - np.sum(weights * (y - prediction) ** 2) / np.sum(weights * (y - mean) ** 2)
    assert weighted_r2_score(y, prediction) == pytest.approx(expected)
    assert weighted_mean_absolute_error(np.zeros(3), prediction) == pytest.approx(prediction.mean())
    with pytest.raises(ValueError, match="non-negative"):
        weighted_r2_score(-y, prediction)


def test_training_outputs(trained):
    root, artifact, importances, metrics = trained
    assert len(artifact["pipelines"]) == len(metrics) == 3
    assert not {"ddu_adj", "Average entropy_of_expected", "# pred voxels"} & set(artifact["feature_columns"])
    for column in ("CV wR2 mean", "CV MSE std", "Train R2", "Train wR2", "Test wMAE test_in"):
        assert column in metrics
    assert (metrics["CV wMSE mean"] > 0).all()
    assert importances["Feature"].iloc[0] == "IoUadj"
    per_seed = pd.read_csv(root / "model.feature_importance_per_seed.csv")
    assert per_seed["Random seed"].nunique() == 3
    assert list(pd.read_csv(root / "model.metrics_summary.csv", index_col=0).index) == ["mean", "std"]


def test_mean_coefficients_reproduce_the_mean_prediction(trained):
    root, artifact, _, _ = trained
    x = prepare_features(artifact, pd.read_csv(root / "test.csv"))
    prediction = ensemble_predict(artifact, x)
    slope = mean_original_space_coefficients(artifact)["coefficient"].to_numpy()
    residual = prediction - x.to_numpy() @ slope
    assert np.allclose(residual, residual[0])


def test_counterfactual_reaches_the_target(trained):
    root, artifact, _, _ = trained
    result = explain_counterfactuals(
        CounterfactualConfig(root / "model.joblib", root / "test.csv", root / "counterfactual.csv", 0.1)
    )
    row = result.iloc[0]
    table = pd.read_csv(root / "test.csv")
    index = table.index[(table["case_id"] == row["case_id"]) & (table["lesion label"] == row["lesion label"])][0]
    x = prepare_features(artifact, table)
    x.loc[index, row["feature"]] = row["required_value"]
    assert ensemble_predict(artifact, x.loc[[index]])[0] == pytest.approx(0.1)


def test_predicting_a_scan_with_few_lesions_uses_the_training_imputer(trained, make_table):
    root, _, _, _ = trained
    scan = make_table(3, seed=5)
    scan.loc[0, "GM overlap"] = np.nan
    scan.to_csv(root / "scan.csv", index=False)
    with pytest.warns(UserWarning, match="from the training set"):
        result = predict_uncertainty(root / "model.joblib", root / "scan.csv", root / "prediction.csv")
    assert result["predicted_uncertainty"].notna().all()


def test_novelty_reference(trained, make_table):
    root, _, _, _ = trained
    config = TrainConfig(root / "test.csv", root / "n.joblib", n_repeats=1, param_grid=SMALL_GRID)
    with pytest.warns(UserWarning, match="No novelty reference"):
        train_elasticnet(config)
    config.novelty_reference_csv = root / "train.csv"
    _, expected, _ = train_elasticnet(config)

    # Novelty added beforehand gives the same model, and is then required for prediction.
    reference, table = pd.read_csv(root / "train.csv"), pd.read_csv(root / "test.csv")
    add_novelty_features(reference, table).to_csv(root / "with_novelty.csv", index=False)
    config = TrainConfig(root / "with_novelty.csv", root / "p.joblib", n_repeats=1, param_grid=SMALL_GRID)
    artifact, importances, _ = train_elasticnet(config)
    assert artifact["novelty"] is None
    merged = importances.merge(expected, on="Feature")
    assert len(merged) == len(expected) and np.allclose(merged["Importance_x"], merged["Importance_y"], atol=1e-6)
    result = predict_uncertainty(root / "p.joblib", root / "with_novelty.csv", root / "prediction.csv")
    assert result["predicted_uncertainty"].notna().all()
    with pytest.raises(ValueError, match="Mahalanobis"):
        predict_uncertainty(root / "p.joblib", root / "test.csv", root / "prediction.csv")


def test_random_forest_and_ols(trained):
    root, _, _, _ = trained
    config = TrainConfig(root / "train.csv", root / "rf.joblib", n_repeats=2, group_by_patient=True)
    config.param_grid = {"rf__n_estimators": [10], "rf__max_depth": [3]}
    _, importances, _ = train_random_forest(config)
    assert importances["Importance"].sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="linear models"):
        explain_counterfactuals(CounterfactualConfig(root / "rf.joblib", root / "test.csv", root / "x.csv"))

    artifact, importances, _ = train_ols_iou(TrainConfig(root / "train.csv", root / "ols.joblib", n_repeats=2))
    assert artifact["feature_columns"] == ["IoUadj"] and artifact["novelty"] is None
    assert importances["Importance"].iloc[0] < 0
    assert load_model(root / "ols.joblib")["model"] == "ols"


def test_folds(make_table):
    table = make_table(48)
    assert isinstance(_cv(None, 48, 5, 0), KFold)
    groups = patient_groups(table)
    assert groups[0] == 1 and len(np.unique(groups)) == 12  # two sessions per patient ID are one group
    cv = _cv(groups, 48, 5, 0)
    assert isinstance(cv, GroupKFold) and cv.shuffle
    for train, test in cv.split(table, groups=groups):
        assert not set(groups[train]) & set(groups[test])
    assert patient_groups(table.assign(patient_id="x")).tolist() == ["x"] * 48
    with pytest.raises(ValueError, match="patient_id"):
        patient_groups(table.assign(case_id="case_1"))


def test_novelty(make_table):
    reference, target = make_table(100, seed=3), make_table(20, seed=4)
    result = add_novelty_features(reference, target)
    shuffled = add_novelty_features(reference, target[target.columns[::-1]])
    for column in ("Mahalanobis distance", "Smallest distance"):
        assert np.allclose(result[column], shuffled[column])  # columns are matched by name
        assert np.allclose(result[column], add_novelty_features(reference, target.assign(ddu=9, IoU=3))[column])
    far = target.copy()
    far["GM overlap"] += 1000
    assert (add_novelty_features(reference, far)["Smallest distance"] > result["Smallest distance"]).all()
    with pytest.raises(ValueError, match="at least as many"):
        NoveltyModel.fit(reference.head(5), ["GM overlap", *[c for c in reference if "original_" in c], "IoUadj"])


def test_imputation_uses_own_complete_rows():
    table = pd.DataFrame({"a": [0.0, 1, 2, 3, 4, 100], "b": [0.0, 1, 2, 3, 4, np.nan]})
    assert impute(table)["b"].iloc[-1] == 2
    with pytest.raises(ValueError, match="at least 5"):
        impute(table.iloc[2:])
