"""Lesion novelty features based on PCA and distances to a reference set."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer

from .feature_selection import DEFAULT_ATLASES, NOVELTY_FEATURES, novelty_input_features
from .imputation import fit_imputer, impute


@dataclass
class NoveltyModel:
    """Distribution of the reference lesions in PCA space.

    The reference is always the segmentation model's training set (Train), also
    when Train itself is scored.
    """

    input_columns: list[str]
    varying_columns: list[str]
    imputer: KNNImputer
    feature_mean: np.ndarray
    feature_std: np.ndarray
    pca: PCA
    center: np.ndarray
    covariance_inv: np.ndarray

    @classmethod
    def fit(cls, reference: pd.DataFrame, input_columns: Sequence[str]) -> NoveltyModel:
        """Fit the reference distribution on the lesion-scale features ``input_columns``."""

        input_columns = list(input_columns)
        _require_columns(reference, input_columns, "novelty reference table")
        imputer = fit_imputer(reference[input_columns], "the novelty reference table")
        x = impute(reference[input_columns], name="the novelty reference table")
        varying = [column for column in input_columns if x[column].std() != 0]
        if len(x) < len(varying) or len(varying) < 1:
            raise ValueError(
                f"Novelty needs at least as many reference lesions as features, got {len(x)} lesions and "
                f"{len(varying)} non-constant features. Use a larger reference set."
            )
        values = x[varying].to_numpy(dtype=float)
        mean, std = values.mean(axis=0), values.std(axis=0)
        normalized = (values - mean) / std
        pca = PCA(n_components="mle", svd_solver="full").fit(normalized)
        projected = pca.transform(normalized)
        covariance = np.atleast_2d(np.cov(projected, rowvar=False))
        return cls(
            input_columns=input_columns,
            varying_columns=varying,
            imputer=imputer,
            feature_mean=mean,
            feature_std=std,
            pca=pca,
            center=projected.mean(axis=0),
            covariance_inv=np.linalg.inv(covariance),
        )

    def transform(self, target: pd.DataFrame, name: str = "the target table") -> pd.DataFrame:
        """Return the two novelty features for every row of ``target``.

        ``target`` is imputed on its own complete lesions and its columns are
        matched to the reference by name.
        """

        _require_columns(target, self.input_columns, name)
        x = impute(target[self.input_columns], fallback=self.imputer, name=name)
        values = x[self.varying_columns].to_numpy(dtype=float)
        difference = self.pca.transform((values - self.feature_mean) / self.feature_std) - self.center
        mahalanobis = np.sqrt(np.einsum("ij,jk,ik->i", difference, self.covariance_inv, difference))
        euclidean = np.linalg.norm(difference, axis=1)
        return pd.DataFrame(dict(zip(NOVELTY_FEATURES, (mahalanobis, euclidean))), index=target.index)


def add_novelty_features(
    reference: pd.DataFrame,
    target: pd.DataFrame,
    include_iou_adj: bool = True,
    atlas_names: Sequence[str] = DEFAULT_ATLASES,
) -> pd.DataFrame:
    """Add the distances of each ``target`` lesion to the ``reference`` distribution.

    ``reference`` is the training set of the segmentation model. Only
    lesion-scale features are used (location, GM overlap, lesion and perilesional
    intensity and texture, lesion shape), plus ``IoUadj`` if ``include_iou_adj``,
    which must match the feature set of the explainer. Distances are computed
    after a PCA whose number of components is chosen by maximum likelihood.

    - ``Mahalanobis distance``: Mahalanobis distance to the reference distribution.
    - ``Smallest distance``: Euclidean distance to the *mean* of the reference
      set. The column name is historical: this is not the distance to the closest
      reference lesion.
    """

    columns = novelty_input_features(reference.columns, include_iou_adj, atlas_names)
    novelty = NoveltyModel.fit(reference, columns).transform(target)
    result = target.drop(columns=[column for column in NOVELTY_FEATURES if column in target.columns])
    return pd.concat([result, novelty], axis=1)


def _require_columns(table: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{len(missing)} features are missing from {name}: {missing[:10]}")
