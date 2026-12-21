"""Command line interface for uncs-interp."""

from __future__ import annotations

import argparse
from pathlib import Path

from .feature_selection import DEFAULT_ATLASES, FEATURE_SETS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="uncs-interp")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract-features", help="Compute lesion uncertainty and interpretability features.")
    extract.add_argument("--dataset-dir", type=Path, required=True)
    extract.add_argument("--predictions", type=Path, nargs="+", required=True, help="One prediction folder per ensemble member.")
    extract.add_argument("--output-csv", type=Path, required=True)
    extract.add_argument("--images-subdir", default="imagesTs")
    extract.add_argument("--labels-subdir", default=None)
    extract.add_argument("--class-index", type=int, default=1)
    extract.add_argument("--ensemble-threshold", type=float, default=0.5)
    extract.add_argument("--member-thresholds", type=Path, default=None)
    extract.add_argument("--min-lesion-size", type=int, default=2)
    extract.add_argument("--detection-threshold", type=float, default=0.1)
    extract.add_argument("--detection-method", choices=["iou_adj", "iou", "non_zero"], default="iou_adj")
    extract.add_argument("--atlas-config", type=Path, default=None)
    extract.add_argument("--transforms-dir", type=Path, default=None)
    extract.add_argument("--transform-pattern", default="{case_id}_to_mni.mat")
    extract.add_argument("--fixed-mni", type=Path, default=None)
    extract.add_argument("--register-missing-transforms", action="store_true")
    extract.add_argument("--mriqc-csv", type=Path, default=None)
    extract.add_argument("--skip-radiomics", action="store_true")
    extract.add_argument("--n-dilation", type=int, default=0)
    _add_npz_axis_order(extract)
    extract.add_argument("--synthseg-dir", type=Path, default=None, help="SynthSeg segmentations in native space.")
    extract.add_argument("--synthseg-pattern", default="{case_id}_synthseg.nii.gz")
    extract.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="Demographics with columns case_id, Age, EDSS_score, Disease_duration, Sex (f/m).",
    )

    evaluate = subparsers.add_parser("evaluate", help="Compute DSC, nDSC, LF1, LPPV and LTPR of the ensemble.")
    evaluate.add_argument("--dataset-dir", type=Path, required=True)
    evaluate.add_argument(
        "--predictions", type=Path, nargs="+", required=True, help="One prediction folder per ensemble member."
    )
    evaluate.add_argument("--output-csv", type=Path, required=True)
    evaluate.add_argument("--images-subdir", default="imagesTs")
    evaluate.add_argument("--labels-subdir", default="labelsTs")
    evaluate.add_argument("--class-index", type=int, default=1)
    evaluate.add_argument("--ensemble-threshold", type=float, default=0.5)
    evaluate.add_argument("--min-lesion-size", type=int, default=2)
    _add_npz_axis_order(evaluate)
    evaluate.add_argument("--ndsc-r", type=float, default=2e-5, help="Reference lesion load of the nDSC.")
    evaluate.add_argument(
        "--brain-mask-dir",
        type=Path,
        default=None,
        help="Brain masks. By default they are derived from the zero background of the first image channel.",
    )
    evaluate.add_argument("--brain-mask-pattern", default="{case_id}.nii.gz")

    novelty = subparsers.add_parser("add-novelty", help="Add distances to the training set in PCA space.")
    novelty.add_argument("--reference-csv", type=Path, required=True, help="Features of the training set (Train).")
    novelty.add_argument("--target-csv", type=Path, required=True)
    novelty.add_argument("--output-csv", type=Path, required=True)
    _add_feature_set(novelty, ["all", "lesion-scale", "no-iou"])
    novelty.add_argument("--target-column", default=None, help=argparse.SUPPRESS)  # no longer needed

    elasticnet = subparsers.add_parser("train-elasticnet", help="Train the ElasticNet interpretability model.")
    _add_training_arguments(elasticnet, feature_sets=True)
    forest = subparsers.add_parser("train-random-forest", help="Train the random forest interpretability model.")
    _add_training_arguments(forest, feature_sets=True)
    ols = subparsers.add_parser("train-ols-iou", help="Train ordinary least squares on IoUadj only.")
    _add_training_arguments(ols, feature_sets=False)

    predict = subparsers.add_parser("predict", help="Predict uncertainty with the average of the trained models.")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--features-csv", type=Path, required=True)
    predict.add_argument("--output-csv", type=Path, required=True)

    counterfactual = subparsers.add_parser(
        "counterfactual", help="Explain feature changes needed to reduce uncertainty (not part of the paper)."
    )
    counterfactual.add_argument("--model", type=Path, required=True)
    counterfactual.add_argument("--features-csv", type=Path, required=True)
    counterfactual.add_argument("--output-csv", type=Path, required=True)
    counterfactual.add_argument("--target-uncertainty", type=float, default=0.0)
    counterfactual.add_argument("--top-k", type=int, default=10)
    counterfactual.add_argument(
        "--immutable-pattern",
        action="append",
        default=[],
        help="Regex for features to exclude from counterfactual suggestions. Can be repeated.",
    )

    mriqc_cmd = subparsers.add_parser("mriqc-command", help="Print a Docker command for MRIQC.")
    mriqc_cmd.add_argument("--bids-dir", type=Path, required=True)
    mriqc_cmd.add_argument("--output-dir", type=Path, required=True)
    mriqc_cmd.add_argument("--participant-label", default=None)

    mriqc_select = subparsers.add_parser("select-mriqc", help="Select MRIQC IQMs used by this analysis.")
    mriqc_select.add_argument("--input-csv", type=Path, required=True)
    mriqc_select.add_argument("--output-csv", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "extract-features":
        from .features import FeatureExtractionConfig, extract_features, parse_thresholds

        thresholds = parse_thresholds(args.member_thresholds, len(args.predictions), default=0.5)
        extract_features(
            FeatureExtractionConfig(
                dataset_dir=args.dataset_dir,
                predictions=args.predictions,
                output_csv=args.output_csv,
                images_subdir=args.images_subdir,
                labels_subdir=args.labels_subdir,
                class_index=args.class_index,
                ensemble_threshold=args.ensemble_threshold,
                member_thresholds=thresholds,
                min_lesion_size=args.min_lesion_size,
                detection_threshold=args.detection_threshold,
                detection_method=args.detection_method,
                atlas_config=args.atlas_config,
                transforms_dir=args.transforms_dir,
                transform_pattern=args.transform_pattern,
                fixed_mni=args.fixed_mni,
                register_missing_transforms=args.register_missing_transforms,
                mriqc_csv=args.mriqc_csv,
                skip_radiomics=args.skip_radiomics,
                n_dilation=args.n_dilation,
                npz_axis_order=args.npz_axis_order,
                synthseg_dir=args.synthseg_dir,
                synthseg_pattern=args.synthseg_pattern,
                metadata_csv=args.metadata_csv,
            )
        )
    elif args.command == "evaluate":
        from .evaluation import EvaluationConfig, evaluate_segmentation

        evaluate_segmentation(
            EvaluationConfig(
                dataset_dir=args.dataset_dir,
                predictions=args.predictions,
                output_csv=args.output_csv,
                images_subdir=args.images_subdir,
                labels_subdir=args.labels_subdir,
                class_index=args.class_index,
                ensemble_threshold=args.ensemble_threshold,
                min_lesion_size=args.min_lesion_size,
                npz_axis_order=args.npz_axis_order,
                ndsc_r=args.ndsc_r,
                brain_mask_dir=args.brain_mask_dir,
                brain_mask_pattern=args.brain_mask_pattern,
            )
        )
    elif args.command == "add-novelty":
        from .feature_selection import includes_iou_adj
        from .io import read_feature_table
        from .novelty import add_novelty_features

        result = add_novelty_features(
            reference=read_feature_table(args.reference_csv),
            target=read_feature_table(args.target_csv),
            include_iou_adj=includes_iou_adj(args.feature_set),
            atlas_names=tuple(args.atlas_name or DEFAULT_ATLASES),
        )
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output_csv, index=False)
    elif args.command in ("train-elasticnet", "train-random-forest", "train-ols-iou"):
        from .modeling import TrainConfig, train_elasticnet, train_ols_iou, train_random_forest

        if args.include_iou_adj and getattr(args, "feature_set", None) == "no-iou":
            parser.error("--include-iou-adj contradicts --feature-set no-iou.")
        config = TrainConfig(
            train_csv=args.train_csv,
            model_out=args.model_out,
            target_column=args.target_column,
            eval_csvs=_parse_eval_csvs(parser, args.eval_csv),
            group_by_patient=args.group_by_patient,
            weighted=not args.unweighted,
            n_repeats=args.n_repeats,
            n_jobs=args.n_jobs,
            cv_splits=args.cv_splits,
        )
        if args.command == "train-ols-iou":
            train_ols_iou(config)
        else:
            config.feature_set = args.feature_set
            config.atlas_names = tuple(args.atlas_name or DEFAULT_ATLASES)
            config.novelty_reference_csv = args.novelty_reference_csv
            (train_elasticnet if args.command == "train-elasticnet" else train_random_forest)(config)
    elif args.command == "predict":
        from .modeling import predict_uncertainty

        predict_uncertainty(args.model, args.features_csv, args.output_csv)
    elif args.command == "counterfactual":
        from .counterfactual import (
            DEFAULT_IMMUTABLE_PATTERNS,
            CounterfactualConfig,
            explain_counterfactuals,
        )

        immutable_patterns = tuple(args.immutable_pattern) if args.immutable_pattern else DEFAULT_IMMUTABLE_PATTERNS
        explain_counterfactuals(
            CounterfactualConfig(
                model_path=args.model,
                features_csv=args.features_csv,
                output_csv=args.output_csv,
                target_uncertainty=args.target_uncertainty,
                top_k=args.top_k,
                immutable_patterns=immutable_patterns,
            )
        )
    elif args.command == "mriqc-command":
        from .mriqc import mriqc_docker_command

        print(mriqc_docker_command(args.bids_dir, args.output_dir, args.participant_label))
    elif args.command == "select-mriqc":
        from .mriqc import select_mriqc_features

        select_mriqc_features(args.input_csv, args.output_csv)


def _add_npz_axis_order(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--npz-axis-order",
        choices=["zyx", "xyz"],
        default="zyx",
        help="Axis order of .npz probabilities. nnU-Net v2 writes zyx. NIfTI maps are not affected.",
    )


def _add_feature_set(parser: argparse.ArgumentParser, choices: list[str]) -> None:
    parser.add_argument(
        "--feature-set",
        choices=choices,
        default="all",
        help="Explanatory features. 'all' and 'lesion-scale' include IoUadj, which requires ground truth.",
    )
    parser.add_argument(
        "--atlas-name",
        action="append",
        default=None,
        help="Atlas whose location features are used (default: MNI). Can be repeated.",
    )


def _add_training_arguments(parser: argparse.ArgumentParser, feature_sets: bool) -> None:
    parser.add_argument("--train-csv", type=Path, required=True, help="Feature table the explainer is fitted on.")
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--target-column", default="ddu")
    if feature_sets:
        _add_feature_set(parser, list(FEATURE_SETS))
        parser.add_argument(
            "--novelty-reference-csv",
            type=Path,
            default=None,
            help=(
                "Features of the segmentation model's training set (Train), the reference for novelty. "
                "Default: novelty columns of --train-csv if present, otherwise --train-csv is the reference."
            ),
        )
    # Flags of earlier versions. Both are now the default behavior.
    parser.add_argument("--include-iou-adj", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-group-by-case", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--eval-csv",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional feature table to evaluate on. Can be repeated.",
    )
    parser.add_argument(
        "--group-by-patient",
        action="store_true",
        help="Keep the scans of a patient in one fold (patient_id column, or sub-XX in case_id).",
    )
    parser.add_argument("--unweighted", action="store_true", help="Do not weight lesions by their uncertainty.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Number of random seeds.")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--cv-splits", type=int, default=5)


def _parse_eval_csvs(parser: argparse.ArgumentParser, values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not (name and separator and path):
            parser.error(f"--eval-csv expects NAME=PATH, got '{value}'.")
        if name in result:
            parser.error(f"--eval-csv name '{name}' is used twice.")
        result[name] = Path(path)
    return result


if __name__ == "__main__":
    main()
