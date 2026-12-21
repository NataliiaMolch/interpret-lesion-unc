# uncs-interp

Public toolkit for lesion-wise uncertainty interpretability from member-wise nnU-Net probability maps.

This repository is a complement to the paper *Explaining Uncertainty in Multiple Sclerosis Cortical Lesion Segmentation Beyond Prediction Errors*.

The package computes lesion-level uncertainty, segmentation-quality features when ground truth is available, multi-modal radiomics, MNI atlas and gray matter overlap, optional MRIQC IQMs and demographics, and novelty features. It then explains uncertainty from these features with ElasticNet, random forest, or least-squares models, and evaluates the segmentation itself.

The default settings are those of the paper. The clinical data of the paper are not public, and full numerical equivalence with the published results has not been tested.

As an addition that is **not part of the paper**, the package also writes counterfactual reports asking:

> What would need to be different about this lesion for the model to be certain about it?

Code for the preliminary MICCAI iMIMIC research is available in the `miccai-imimic-2024` branch.

The nnU-Net v2 model weights used for the associated work are available on Zenodo: `10.5281/zenodo.19485057`.

## Install

```bash
cd interpret-lesion-unc
python -m pip install -e .
```

For MNI registration/location features, install the optional ANTs dependency:

```bash
python -m pip install -e ".[mni]"
```

## Expected Inputs

The dataset should follow the nnU-Net v2 layout:

```text
DatasetXXX_Name/
  dataset.json
  imagesTs/
    case_001_0000.nii.gz
    case_001_0001.nii.gz
  labelsTs/                 # optional
    case_001.nii.gz
```

Predictions should be one directory per ensemble member. Each directory must contain `case_id.npz`, `case_id.nii.gz`, or `case_id.nii`. For `.npz`, keys named `probabilities`, `softmax`, `pred_probs`, or `arr_0` are supported. If the array is 4D, `--class-index` selects the lesion class.

The members are independent training runs on the same data that differ only by random seed; no bagging was used. The example paths keep nnU-Net's folder names `fold_0` ... `fold_4`, but these "folds" contained identical subjects.

nnU-Net v2 stores `.npz` probabilities as `(class, z, y, x)`, so they are transposed to image space by default. Use `--npz-axis-order xyz` for arrays that are already in image space. See [docs/INPUTS.md](docs/INPUTS.md) for all input formats.

## Workflow of the Paper

The explainers were fitted separately on each set of lesions (Train, Test-in, Test-out). Novelty is always measured relative to Train, the training set of the segmentation model.

```bash
# 1. Segmentation quality: DSC, nDSC, LF1, LPPV, LTPR
uncs-interp evaluate \
  --dataset-dir /path/to/DatasetXXX_Name \
  --predictions /path/to/fold_{0,1,2,3,4} \
  --output-csv outputs/test_in_segmentation.csv

# 2. Features, once per set (train, test_in, test_out)
uncs-interp extract-features \
  --dataset-dir /path/to/DatasetXXX_Name \
  --predictions /path/to/fold_{0,1,2,3,4} \
  --labels-subdir labelsTs \
  --atlas-config configs/example_atlas_config.json \
  --fixed-mni /path/to/MNI152lin_T1_1mm_brain.nii.gz \
  --transforms-dir /path/to/transforms \
  --synthseg-dir /path/to/synthseg \
  --mriqc-csv outputs/mriqc_selected.csv \
  --metadata-csv /path/to/metadata.csv \
  --output-csv outputs/test_in.csv

# 3. Explainers: all 156 features, ten seeds, uncertainty-weighted
uncs-interp train-elasticnet \
  --train-csv outputs/test_in.csv \
  --novelty-reference-csv outputs/train.csv \
  --eval-csv train=outputs/train.csv \
  --eval-csv test_out=outputs/test_out.csv \
  --model-out outputs/elasticnet_test_in.joblib \
  --n-jobs 8

# 4. Comparison models take the same options
uncs-interp train-random-forest --train-csv outputs/test_in.csv \
  --novelty-reference-csv outputs/train.csv --model-out outputs/rf_test_in.joblib --n-jobs 8
uncs-interp train-ols-iou --train-csv outputs/test_in.csv --model-out outputs/ols_test_in.joblib
```

Add `--group-by-patient` for a set with repeated scans of the same patients, as was done for Test-out.

## Feature Extraction

```bash
uncs-interp extract-features \
  --dataset-dir /path/to/DatasetXXX_Name \
  --predictions /path/to/fold_0 /path/to/fold_1 /path/to/fold_2 /path/to/fold_3 /path/to/fold_4 \
  --labels-subdir labelsTs \
  --output-csv outputs/features.csv \
  --ensemble-threshold 0.5
```

Ground truth is optional. Without `--labels-subdir`, IoU/IoUadj and lesion type are skipped, but uncertainty, radiomics, location, MRIQC, and novelty-compatible features can still be computed.

To include MNI-derived location features:

```bash
uncs-interp extract-features \
  --dataset-dir /path/to/DatasetXXX_Name \
  --predictions /path/to/fold_0 /path/to/fold_1 \
  --output-csv outputs/features_mni.csv \
  --atlas-config configs/example_atlas_config.json \
  --fixed-mni /path/to/MNI152lin_T1_1mm_brain.nii.gz \
  --transforms-dir /path/to/transforms \
  --transform-pattern "{case_id}_to_mni.mat"
```

Lesion overlap with cortical and deep gray matter (`GM overlap`) is computed in native space from a SynthSeg segmentation:

```bash
uncs-interp extract-features ... --synthseg-dir /path/to/synthseg --synthseg-pattern "{case_id}_synthseg.nii.gz"
```

If transforms are missing and ANTs is installed, add `--register-missing-transforms` to compute affine transforms from the first nnU-Net channel to MNI.

## MRIQC

MRIQC is intentionally run outside this package. Generate a command:

```bash
uncs-interp mriqc-command --bids-dir /path/to/bids --output-dir outputs/mriqc
```

Then select the IQMs used in the analysis:

```bash
uncs-interp select-mriqc \
  --input-csv outputs/mriqc/group_T1w.tsv \
  --output-csv outputs/mriqc_selected.csv
```

Pass the selected CSV to feature extraction with `--mriqc-csv`.

## Novelty Features

Novelty describes how far a lesion is from the training set of the segmentation model. It is computed from the lesion-scale features only, after a PCA whose number of components is chosen by maximum likelihood:

- `Mahalanobis distance`: Mahalanobis distance to the training distribution
- `Smallest distance`: Euclidean distance to the **mean** of the training set (the column name is historical)

The training commands compute novelty when `--novelty-reference-csv` is given. Without it, they use the novelty columns of the training table, or the training table itself as the reference if there are none. The reference needs at least as many lesions as lesion-scale features (up to 118 with one channel).

Novelty can also be added to a table beforehand. Its inputs include IoUadj only if the explainer does, so use the same `--feature-set` as for training:

```bash
uncs-interp add-novelty \
  --reference-csv outputs/train.csv \
  --target-csv outputs/test_in.csv \
  --output-csv outputs/test_in_with_novelty.csv
```

## Interpretability Models

| Command | Model |
|---|---|
| `train-elasticnet` | ElasticNet, tuned by grid search |
| `train-random-forest` | Random forest, tuned by grid search |
| `train-ols-iou` | Ordinary least squares on IoUadj only |

`--feature-set` selects the explanatory features:

| Feature set | Content |
|---|---|
| `all` (default) | IoUadj, location, intensity, texture, shape, novelty, MRIQC, demographics |
| `lesion-scale` | As `all`, without predicted-mask intensity, MRIQC, and demographics |
| `no-iou` | As `all`, without IoUadj; for data without ground truth |
| `only-iou` | IoUadj only |

Uncertainty measures, voxel counts, and other quality measures are never used as predictors.

Defaults, as in the paper:

- Lesions are weighted by their uncertainty, and hyperparameters are selected by the weighted R2 (`wR2`). Use `--unweighted` to disable both.
- Five shuffled lesion-level folds, or patient-level folds with `--group-by-patient`.
- Ten random seeds (`--n-repeats`), which control the folds and the model.
- Missing features are imputed with 5-nearest-neighbor imputation, fitted separately on the complete lesions of each table. A table with missing values but fewer than five complete lesions uses the imputer of the training table, with a warning.

For `--model-out outputs/elasticnet.joblib`, the command writes:

- `elasticnet.joblib`: the models of all seeds, the novelty reference, and the imputer. It contains individual values of the training lesions, so do not share it if the data are confidential.
- `elasticnet.feature_importance.csv`: mean and standard deviation of the importances over seeds, sorted by absolute mean
- `elasticnet.feature_importance_per_seed.csv`
- `elasticnet.metrics.csv`: cross-validation, training, and evaluation metrics per seed, weighted (`wR2`, `wMSE`, `wMAE`) and unweighted (`R2`, `MSE`, `MAE`)
- `elasticnet.metrics_summary.csv`: mean and standard deviation over seeds

`predict` returns the average prediction of the models of all seeds:

```bash
uncs-interp predict \
  --model outputs/elasticnet.joblib \
  --features-csv outputs/new_scan_features.csv \
  --output-csv outputs/new_scan_predictions.csv
```

## Counterfactual Explanations

This is an addition to the toolkit and is not part of the paper. Given a trained ElasticNet or least-squares model and features for a new scan:

```bash
uncs-interp counterfactual \
  --model outputs/elasticnet.joblib \
  --features-csv outputs/new_scan_features.csv \
  --output-csv outputs/new_scan_counterfactuals.csv \
  --target-uncertainty 0
```

The output ranks one-feature counterfactuals by the smallest required change, using the average prediction and the average coefficients of all seeds. These are descriptive explanations of model behavior, not clinically actionable instructions.

## Important Notes

- Probability thresholds default to `0.5`; pass `--member-thresholds thresholds.json` for member-specific thresholds.
- Multiple MRI modalities are supported through nnU-Net channel files and `dataset.json` channel names.
- Intensities are scaled as `(image - mean) / mean` over non-zero voxels before feature extraction. This is not a z-score.
- PyRadiomics features are computed for each predicted lesion, its surrounding region, and patient-level predicted lesion/brain regions.
- MNI atlas features require either existing transforms or optional ANTs-based affine registration.
- `evaluate` counts any non-zero overlap as a lesion detection and computes all metrics inside the brain mask. By default the mask is derived from the zero background of the first (skull-stripped) channel; use `--brain-mask-dir` otherwise.
- IoUadj follows the adjusted IoU definition from the research code and is only available when ground truth labels are provided.

## Citation

If you use this repository, please cite:

```bibtex
@misc{molchanova2026explaininguncertaintymultiplesclerosis,
      title={Explaining Uncertainty in Multiple Sclerosis Cortical Lesion Segmentation Beyond Prediction Errors}, 
      author={Nataliia Molchanova and Pedro M. Gordaliza and Alessandro Cagol and Mario Ocampo--Pineda and Po--Jui Lu and Matthias Weigel and Xinjie Chen and Erin S. Beck and Haris Tsagkas and Daniel Reich and Anna Stölting and Pietro Maggi and Delphine Ribes and Adrien Depeursinge and Cristina Granziera and Henning Müller and Meritxell Bach Cuadra},
      year={2026},
      eprint={2504.04814},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2504.04814}, 
}
```

Related work:

```bibtex
@inproceedings{molchanovaiee2023,
   title={Novel Structural-Scale Uncertainty Measures and Error Retention Curves: Application to Multiple Sclerosis},
   url={http://dx.doi.org/10.1109/ISBI53787.2023.10230563},
   DOI={10.1109/isbi53787.2023.10230563},
   booktitle={2023 IEEE 20th International Symposium on Biomedical Imaging (ISBI)},
   publisher={IEEE},
   author={Molchanova, Nataliia and Raina, Vatsal and Malinin, Andrey and La Rosa, Francesco and Muller, Henning and Gales, Mark and Granziera, Cristina and Graziani, Mara and Cuadra, Meritxell Bach},
   year={2023},
   month=apr 
}

@misc{molchanova2024preprint,
      title={Structural-Based Uncertainty in Deep Learning Across Anatomical Scales: Analysis in White Matter Lesion Segmentation}, 
      author={Nataliia Molchanova and Vatsal Raina and Andrey Malinin and Francesco La Rosa and Adrien Depeursinge and Mark Gales and Cristina Granziera and Henning Muller and Mara Graziani and Meritxell Bach Cuadra},
      year={2024},
      eprint={2311.08931},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2311.08931}, 
}
```
