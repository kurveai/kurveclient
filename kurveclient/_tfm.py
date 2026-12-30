"""Opt-in in-context inference through the authenticated Kurve server."""

import json
import time

import numpy as np
from sklearn.base import BaseEstimator

from . import auth


def _request(path, payload=None):
    response = auth._signed_request(
        f"{auth.API_BASE}/v1/client/tfm{path}", "get" if payload is None else "post", payload
    )
    if response.status_code == 413:
        raise ValueError("Hosted TFM request too large. Reduce sample_size or the feature set.")
    if response.status_code not in (200, 202):
        raise RuntimeError(
            f"Hosted TFM request failed (HTTP {response.status_code}). "
            "Check model availability and your Kurve server configuration."
        )
    try:
        data = response.json()["data"]
        if isinstance(data, dict):
            return response.status_code, data
    except (KeyError, TypeError, ValueError):
        pass
    raise RuntimeError("Invalid hosted TFM response.")


def hosted_estimator(name, binary):
    """Check availability before sending any feature values."""
    if name not in ("tabicl", "kumo"):
        raise ValueError("hosted_tfm must be 'tabicl' or 'kumo'.")
    _, info = _request("")
    if not isinstance(info.get("models"), list) or name not in info["models"]:
        raise RuntimeError(f"Hosted TFM {name} is unavailable on this Kurve server.")
    limits = info.get("limits")
    if not isinstance(limits, dict) or not all(
        type(limits.get(k)) is int and limits[k] > 0
        for k in ("features", "context_rows", "query_rows", "cells", "bytes")
    ):
        raise RuntimeError("Invalid hosted TFM limits.")
    return HostedTFM(name, binary, auth.API_BASE, limits)


class HostedTFM(BaseEstimator):
    """Send labeled context and numeric query rows to Modal via Kurve when predicting."""

    def __init__(self, name, binary, endpoint, limits):
        self.name = name
        self.binary = binary
        self.endpoint = endpoint
        self.limits = limits

    def check_size(self, rows, width, queries=0):
        if (
            rows > self.limits["context_rows"]
            or width > self.limits["features"]
            or queries > self.limits["query_rows"]
            or (rows + queries) * width > self.limits["cells"]
        ):
            raise ValueError(
                f"Hosted TFM limits exceeded for {rows} context rows, {queries} query rows "
                f"and {width} features. Reduce sample_size or the feature set."
            )

    def fit(self, X, y):
        self.check_size(len(X), X.shape[1])
        self.feature_names_in_ = X.columns.to_numpy(copy=True)
        self._context = X.to_numpy(dtype=float, copy=True)
        self._labels = y.to_numpy(dtype=int if self.binary else float, copy=True)
        if self.binary:
            self.classes_ = np.array([0, 1])
        return self

    def _infer(self, X):
        if self.endpoint != auth.API_BASE:
            raise ValueError("The Kurve server changed. Refit before sending hosted TFM inputs.")
        if not np.array_equal(getattr(X, "columns", None), self.feature_names_in_):
            raise ValueError("Expected the same encoded feature columns in training order.")
        self.check_size(len(self._labels), X.shape[1], len(X))
        payload = {
            "model": self.name,
            "task": "classification" if self.binary else "regression",
            "context": self._context.tolist(),
            "labels": self._labels.tolist(),
            "query": X.to_numpy(dtype=float).tolist(),
        }
        if len(json.dumps(payload, allow_nan=False)) > self.limits["bytes"]:
            raise ValueError(
                "Hosted TFM request too large. Reduce sample_size or the feature set."
            )
        status, job = _request("/predict", payload)
        if status != 202 or not isinstance(job.get("ticket"), str) or not job["ticket"]:
            raise RuntimeError("Missing hosted TFM ticket.")
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            status, data = _request("/result", {"ticket": job["ticket"]})
            if status == 200:
                return self._scores(data, len(X))
            time.sleep(1)
        raise TimeoutError(
            "Timed out waiting for hosted TFM inference. The job may still be running."
        )

    def _scores(self, data, count):
        def vector(key):
            a = np.asarray(data.get(key))
            if a.shape != (count,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise RuntimeError("Invalid hosted TFM scores.")
            return a

        predictions = vector("predictions")
        if not self.binary:
            return predictions, None
        prob = vector("positive_probabilities")
        if not np.isin(predictions, [0, 1]).all() or not ((0 <= prob) & (prob <= 1)).all():
            raise RuntimeError("Invalid hosted TFM classification result.")
        return predictions, prob

    def predict(self, X):
        return self._infer(X)[0]

    def predict_proba(self, X):
        if not self.binary:
            raise ValueError("Probabilities are only available for classification.")
        prob = self._infer(X)[1]
        return np.column_stack((1 - prob, prob))
