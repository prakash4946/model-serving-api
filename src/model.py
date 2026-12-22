"""Synthetic churn model: named features, validation schema, NumPy logistic.

Trained deterministically at startup on seeded synthetic data (labelled as
such); in production the weights would be loaded from a model registry
artifact instead -- see the mlops-pipeline project for that side.
"""
from __future__ import annotations

import math

import numpy as np

# name -> (min, max) accepted range; also the request-validation schema.
FEATURE_SCHEMA: dict[str, tuple[float, float]] = {
    "age": (18, 100),
    "income_k": (0, 500),
    "tenure_months": (0, 240),
    "monthly_spend": (0, 2000),
    "support_tickets": (0, 50),
}
FEATURE_NAMES = list(FEATURE_SCHEMA)


def _synthetic_training_data(n: int = 3000, seed: int = 11):
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 80, n)
    income = rng.lognormal(4.0, 0.6, n)
    tenure = rng.uniform(0, 120, n)
    spend = np.clip(0.6 * income + rng.normal(0, 25, n), 0, None)
    tickets = rng.poisson(1.2, n).astype(float)
    X = np.column_stack([age, income, tenure, spend, tickets])
    # Ground truth: churn rises with tickets/spend, falls with tenure/income.
    logits = (-0.02 * (age - 45) - 0.015 * (income - 55) - 0.03 * tenure
              + 0.004 * spend + 0.55 * tickets - 0.4)
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    return X, y


class ChurnModel:
    version = "churn-logistic-v1 (synthetic training data)"

    def __init__(self):
        X, y = _synthetic_training_data()
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-9
        Z = (X - self.mean) / self.std
        w, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(400):
            p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
            w -= 0.2 * (Z.T @ (p - y) / len(y) + 0.001 * w)
            b -= 0.2 * float((p - y).mean())
        self.weights, self.bias = w, b
        train_p = self._proba_matrix(X)
        self.train_accuracy = round(float(((train_p >= 0.5).astype(int) == y).mean()), 4)

    def _proba_matrix(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ self.weights + self.bias, -30, 30)))

    def validate(self, features) -> list[str]:
        """Return a list of validation errors (empty = valid)."""
        if not isinstance(features, dict):
            return ["features must be a JSON object"]
        errors = []
        for name in FEATURE_NAMES:
            if name not in features:
                errors.append(f"missing feature: {name}")
                continue
            value = features[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"{name} must be a number, got {type(value).__name__}")
                continue
            lo, hi = FEATURE_SCHEMA[name]
            # Compare without float(value): a huge JSON int would raise
            # OverflowError there, and NaN/inf must not slip through.
            # The offending value is not echoed (it can be enormous).
            if isinstance(value, float) and not math.isfinite(value):
                errors.append(f"{name} must be a finite number")
            elif not lo <= value <= hi:
                errors.append(f"{name} outside accepted range [{lo}, {hi}]")
        unknown = [name for name in features if name not in FEATURE_SCHEMA]
        for name in unknown[:5]:
            errors.append(f"unknown feature: {str(name)[:64]}")
        if len(unknown) > 5:
            errors.append(f"and {len(unknown) - 5} more unknown features")
        return errors

    def predict_one(self, features: dict) -> dict:
        errors = self.validate(features)
        if errors:
            raise ValueError("; ".join(errors))
        X = np.array([[float(features[name]) for name in FEATURE_NAMES]])
        proba = float(self._proba_matrix(X)[0])
        return {"churn_probability": round(proba, 4),
                "prediction": int(proba >= 0.5),
                "model_version": self.version}
