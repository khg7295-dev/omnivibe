"""26D Physics-Informed AI Anomaly Detection & Explainability (XAI) Engine.

Combines:
1. StandardScaler normalization over 26 physics-informed vibration features.
2. Ensemble scoring: Isolation Forest + regularized Mahalanobis distance.
3. Split Conformal Prediction (``alpha=0.05``) for distribution-free false-alarm control.
4. Deterministic Top-K physical feature attribution (XAI) for operator transparency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from omnivibe.dsp import FEATURE_NAMES_26D


@dataclass(frozen=True)
class FeatureContribution:
    """Single feature attribution entry for Top-K XAI explanation."""

    name: str
    value: float
    baseline_mean: float
    z_score: float
    share_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": round(self.value, 5),
            "baseline_mean": round(self.baseline_mean, 5),
            "z_score": round(self.z_score, 3),
            "share_pct": round(self.share_pct, 2),
        }


@dataclass(frozen=True)
class AnomalyResult:
    """Immutable anomaly detection and XAI result for a single observation."""

    is_anomaly: bool
    anomaly_score: float
    conformal_threshold: float
    conformal_alpha: float
    conformal_p_value: float
    mahalanobis_distance: float
    isolation_score: float
    top_contributors: tuple[FeatureContribution, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_anomaly": self.is_anomaly,
            "anomaly_score": round(self.anomaly_score, 4),
            "conformal_threshold": round(self.conformal_threshold, 4),
            "conformal_alpha": self.conformal_alpha,
            "conformal_p_value": round(self.conformal_p_value, 4),
            "mahalanobis_distance": round(self.mahalanobis_distance, 4),
            "isolation_score": round(self.isolation_score, 4),
            "top_contributors": [c.to_dict() for c in self.top_contributors],
        }


class AnomalyDetector:
    """Unsupervised vibration anomaly detector with Conformal false-alarm guarantee.

    Trained exclusively on healthy (normal-operation) 26D feature vectors.
    Uses a 50/50 z-normalized ensemble of Mahalanobis distance and Isolation Forest
    anomaly score, calibrated via Split Conformal Prediction so that under
    exchangeability:

    .. math::
        \\mathbb{P}(\\text{false alarm} \\mid H_0) \\le \\alpha

    Args:
        alpha: Target conformal false-alarm upper bound in ``(0, 1)`` (default ``0.05``).
        n_estimators: Number of trees in IsolationForest (default ``200``).
        contamination: IsolationForest contamination parameter (default ``0.05``).
        random_state: Deterministic random seed (default ``42``).
        feature_names: Optional sequence of feature names (defaults to 26D physics names).
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_estimators: int = 200,
        contamination: float = 0.05,
        random_state: int = 42,
        feature_names: Sequence[str] = FEATURE_NAMES_26D,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"Conformal alpha must be in (0, 1), got {alpha!r}.")
        self.alpha = float(alpha)
        self.n_estimators = int(n_estimators)
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self.feature_names = tuple(feature_names)

        self._scaler = StandardScaler()
        self._iso = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        self._mu: NDArray[np.float64] | None = None
        self._sigma_inv: NDArray[np.float64] | None = None
        self._raw_mean: NDArray[np.float64] | None = None
        self._raw_std: NDArray[np.float64] | None = None
        self._maha_mean: float = 0.0
        self._maha_std: float = 1.0
        self._iso_mean: float = 0.0
        self._iso_std: float = 1.0
        self._calib_scores: NDArray[np.float64] | None = None
        self._conformal_threshold: float | None = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def conformal_threshold(self) -> float:
        if self._conformal_threshold is None:
            raise RuntimeError("AnomalyDetector must be fitted before accessing conformal_threshold.")
        return self._conformal_threshold

    def _validate_matrix(self, X: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D feature matrix, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature matrix contains NaN or Inf values.")
        return arr

    def _mahalanobis(self, X_scaled: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._mu is not None and self._sigma_inv is not None
        diff = X_scaled - self._mu
        quad = np.einsum("ij,jk,ik->i", diff, self._sigma_inv, diff)
        return np.sqrt(np.maximum(quad, 0.0))

    def _iso_raw(self, X_scaled: NDArray[np.float64]) -> NDArray[np.float64]:
        return -self._iso.score_samples(X_scaled)

    def _ensemble_raw(self, X_scaled: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        maha = self._mahalanobis(X_scaled)
        iso = self._iso_raw(X_scaled)
        maha_z = (maha - self._maha_mean) / self._maha_std
        iso_z = (iso - self._iso_mean) / self._iso_std
        combined = 0.5 * maha_z + 0.5 * iso_z
        return combined, maha, iso

    def fit(
        self,
        X_normal: ArrayLike,
        X_calib: ArrayLike | None = None,
    ) -> AnomalyDetector:
        """Fit baseline distribution and calibrate Split Conformal threshold.

        If ``X_calib`` is omitted, ``X_normal`` is deterministically split 75%/25%
        into proper training and calibration folds (when ``n >= 12``).

        Args:
            X_normal: Normal-operation feature matrix of shape ``(n_samples, n_features)``.
            X_calib: Optional held-out normal calibration matrix.

        Returns:
            Fitted ``self``.
        """
        X_all = self._validate_matrix(X_normal)
        if X_all.shape[0] < 4:
            raise ValueError("At least 4 normal samples are required to fit AnomalyDetector.")

        if X_calib is not None:
            X_train = X_all
            X_cal = self._validate_matrix(X_calib)
            if X_cal.shape[1] != X_train.shape[1]:
                raise ValueError("X_calib and X_normal must have the same number of features.")
        elif X_all.shape[0] >= 12:
            rng = np.random.default_rng(self.random_state)
            idx = rng.permutation(X_all.shape[0])
            split = max(int(0.75 * X_all.shape[0]), 4)
            X_train = X_all[idx[:split]]
            X_cal = X_all[idx[split:]]
        else:
            X_train = X_all
            X_cal = X_all

        X_train_scaled = self._scaler.fit_transform(X_train)
        self._raw_mean = self._scaler.mean_.copy()
        self._raw_std = np.where(self._scaler.scale_ > 1e-12, self._scaler.scale_, 1.0)

        self._mu = X_train_scaled.mean(axis=0)
        cov = np.cov(X_train_scaled, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        # Regularize covariance for numerical stability when features are near-constant
        cov_reg = cov + np.eye(X_train_scaled.shape[1], dtype=np.float64) * 1e-3
        self._sigma_inv = np.linalg.pinv(cov_reg)

        self._iso.fit(X_train_scaled)

        maha_tr = self._mahalanobis(X_train_scaled)
        iso_tr = self._iso_raw(X_train_scaled)
        self._maha_mean = float(np.mean(maha_tr))
        self._maha_std = float(np.std(maha_tr) + 1e-9)
        self._iso_mean = float(np.mean(iso_tr))
        self._iso_std = float(np.std(iso_tr) + 1e-9)

        # Split Conformal finite-sample quantile on held-out calibration scores
        X_cal_scaled = self._scaler.transform(X_cal)
        cal_scores, _, _ = self._ensemble_raw(X_cal_scaled)
        self._calib_scores = np.sort(cal_scores)
        n_cal = self._calib_scores.size
        q_level = min(math.ceil((n_cal + 1) * (1.0 - self.alpha)) / n_cal, 1.0)
        self._conformal_threshold = float(np.quantile(self._calib_scores, q_level, method="higher"))
        self._is_fitted = True
        return self

    def score_samples(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return continuous ensemble anomaly scores (higher means more anomalous)."""
        if not self._is_fitted:
            raise RuntimeError("AnomalyDetector must be fitted before calling score_samples().")
        X_arr = self._validate_matrix(X)
        X_scaled = self._scaler.transform(X_arr)
        scores, _, _ = self._ensemble_raw(X_scaled)
        return scores

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Predict binary anomaly labels (``1`` = anomaly, ``0`` = normal)."""
        scores = self.score_samples(X)
        assert self._conformal_threshold is not None
        return (scores > self._conformal_threshold).astype(np.int64)

    def explain(self, features: ArrayLike, top_k: int = 3) -> AnomalyResult:
        """Score a single 26D feature vector and extract Top-K physical XAI contributors.

        Args:
            features: 1D feature vector of shape ``(n_features,)``.
            top_k: Number of top contributing physical features to return (default ``3``).

        Returns:
            :class:`AnomalyResult` with conformal decision, p-value, and Top-K contributors.
        """
        if not self._is_fitted:
            raise RuntimeError("AnomalyDetector must be fitted before calling explain().")
        assert self._calib_scores is not None
        assert self._conformal_threshold is not None
        assert self._raw_mean is not None and self._raw_std is not None

        X_arr = self._validate_matrix(features)
        if X_arr.shape[0] != 1:
            raise ValueError("explain() expects a single observation (1D or shape (1, n_features)).")

        X_scaled = self._scaler.transform(X_arr)
        scores, maha, iso = self._ensemble_raw(X_scaled)
        score = float(scores[0])
        maha_val = float(maha[0])
        iso_val = float(iso[0])

        # Exact conformal p-value: (1 + #{cal_score >= score}) / (n_cal + 1)
        n_ge = int(np.sum(self._calib_scores >= score))
        p_value = (1.0 + n_ge) / (self._calib_scores.size + 1.0)
        is_anomaly = score > self._conformal_threshold

        # Deterministic per-feature attribution via standardized deviation |z_i|
        z_vec = X_scaled[0]
        abs_z = np.abs(z_vec)
        total_z = float(np.sum(abs_z)) + 1e-12
        k = max(1, min(int(top_k), abs_z.size))
        top_idx = np.argsort(abs_z)[::-1][:k]

        contributors: list[FeatureContribution] = []
        for idx in top_idx:
            fname = (
                self.feature_names[idx]
                if idx < len(self.feature_names)
                else f"feature_{idx}"
            )
            contributors.append(
                FeatureContribution(
                    name=fname,
                    value=float(X_arr[0, idx]),
                    baseline_mean=float(self._raw_mean[idx]),
                    z_score=float(z_vec[idx]),
                    share_pct=float(abs_z[idx] / total_z * 100.0),
                )
            )

        return AnomalyResult(
            is_anomaly=is_anomaly,
            anomaly_score=score,
            conformal_threshold=self._conformal_threshold,
            conformal_alpha=self.alpha,
            conformal_p_value=p_value,
            mahalanobis_distance=maha_val,
            isolation_score=iso_val,
            top_contributors=tuple(contributors),
        )
