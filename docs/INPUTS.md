# Input Contract

## Images

Use an nnU-Net v2 dataset folder with `imagesTs` or `imagesTr` channel files:

```text
case_001_0000.nii.gz
case_001_0001.nii.gz
```

Channel names are read from `dataset.json` when available. Otherwise channels are named `modality_0000`, `modality_0001`, etc.

## Predictions

Provide one folder per ensemble member:

```text
predictions/
  fold_0/case_001.npz
  fold_1/case_001.npz
```

Supported probability formats:

- nnU-Net `.npz` with key `probabilities`
- `.npz` with key `softmax`, `pred_probs`, or `arr_0`
- NIfTI lesion-class probability maps

The folder names `fold_0`, `fold_1`, ... are only nnU-Net's naming: the ensemble members of the paper were trained on the same subjects and differ only by random seed.

nnU-Net v2 writes `.npz` arrays as `(class, z, y, x)`. They are transposed to `x, y, z` to match the images. For arrays that are already in image space, use `--npz-axis-order xyz`. NIfTI maps are never transposed. The shape of every map must match the image. If nnU-Net's exported segmentation (`case_001.nii.gz`) is next to the `.npz` file, it is also used to detect swapped axes.

## Ground Truth

Ground-truth masks are optional. If provided through `--labels-subdir`, the package computes lesion type, IoU, maxIoU, and IoUadj. If omitted, use `--feature-set no-iou` for the regression. `evaluate` always needs ground truth.

## Thresholds

The ensemble threshold and all member thresholds default to `0.5`. Member thresholds can be supplied as:

```json
[0.55, 0.55, 0.5, 0.45, 0.55]
```

or as a CSV with a `threshold` column.

## SynthSeg Segmentations

`--synthseg-dir` adds `GM overlap`, the fraction of each lesion inside cortical or deep gray matter. Provide one SynthSeg segmentation per case, named by `--synthseg-pattern` (default `{case_id}_synthseg.nii.gz`), on the **native voxel grid of the images**. SynthSeg writes 1 mm isotropic output by default, so resample it with nearest-neighbor interpolation if needed. If the file of a case is missing, the feature is left empty and imputed later.

## Demographics

`--metadata-csv` takes one row per case:

```text
case_id,Age,EDSS_score,Disease_duration,Sex
case_001,42,2.5,8,f
case_002,35,1.0,3,m
```

All columns are required. `Sex` is `f` or `m`. Empty values are allowed: missing numbers are imputed later, and a missing sex sets both indicators to 0. The features are named `metadata Age`, `metadata EDSS_score`, `metadata Disease_duration`, `metadata Sex_f`, and `metadata Sex_m`.

## Patients With Repeated Scans

`--group-by-patient` keeps all scans of a patient in the same cross-validation fold. The patient is read from a `patient_id` column of the feature table if present, otherwise from the `sub-XX` part of a BIDS-like `case_id` such as `sub-01_ses-02`.

## Brain Masks

`evaluate` computes all metrics inside a brain mask. By default the mask is everything except the zero-valued background connected to the corner voxel of the first image channel, which assumes skull-stripped images. Provide masks with `--brain-mask-dir` and `--brain-mask-pattern` (default `{case_id}.nii.gz`) otherwise.
