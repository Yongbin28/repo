"""Explain fitted pipelines without relying on version-specific SHAP pickles."""

import joblib
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def _steps(transformer):
    if isinstance(transformer, Pipeline):
        for _, step in transformer.steps:
            yield from _steps(step)
    elif transformer is not None and transformer != "passthrough":
        yield transformer


def _original_linear_inputs(pipe, row, background, coefficients):
    """Fold affine preprocessing into coefficients, keeping imputed probe inputs."""
    steps = list(_steps(pipe[:-1]))
    weights = np.asarray(coefficients, dtype=float).copy()
    for step in reversed(steps):
        if isinstance(step, PCA):
            if step.whiten:
                weights = weights / np.sqrt(step.explained_variance_)
            weights = weights @ step.components_
        elif isinstance(step, StandardScaler):
            if step.with_std:
                weights = weights / step.scale_
        elif isinstance(step, SimpleImputer):
            break
        else:
            raise ValueError("Original-feature explanations require supported affine preprocessing")

    data, reference = row, background
    names = list(row.columns)
    for step in steps:
        if isinstance(step, SimpleImputer):
            names = list(step.get_feature_names_out(names))
            data, reference = step.transform(data), step.transform(reference)
        else:
            # Scaling and PCA have already been folded into the coefficients.
            break
    data = np.asarray(data, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if len(names) != len(weights):
        raise ValueError("Original feature names do not match effective linear coefficients")
    return names, data, reference.mean(axis=0), weights


def explain_predictions(pipe, rows, background, explainer_path, target_index=0):
    """Return SHAP contributions and feature values for each row of one output."""
    estimator = pipe[-1]
    if isinstance(estimator, MultiOutputRegressor):
        estimator = estimator.estimators_[target_index]

    if isinstance(estimator, (Lasso, Ridge, ElasticNet)):
        if background is None or background.empty:
            raise ValueError("Training reference data is required for linear SHAP explanations")
        coefficients = np.asarray(estimator.coef_)
        if coefficients.ndim > 1:
            coefficients = coefficients[target_index]
        # Exact interventional SHAP for a linear model: beta * (x - E[X]).
        # Compute directly from the fitted model, avoiding SHAP/Numba imports
        # and serialized explainer compatibility across deployment versions.
        names, data, mean, coefficients = _original_linear_inputs(
            pipe, rows, background, coefficients
        )
        values = coefficients * (data - mean)
        predictions = np.asarray(pipe.predict(background))
        target_predictions = predictions[:, target_index] if predictions.ndim > 1 else predictions
        base_values = np.full(len(rows), target_predictions.mean())
    else:
        import shap
        from shap.utils._exceptions import InvalidModelError

        # Use the fitted estimator for the requested target. A saved tree explainer
        # may have been serialized for a different target or with another SHAP version.
        try:
            explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
        except InvalidModelError:
            if not explainer_path.is_file():
                raise FileNotFoundError(f"No SHAP explainer for {explainer_path.name}") from None
            explainer = joblib.load(explainer_path)
        transformed = pipe[:-1].transform(rows)
        data = np.asarray(transformed)
        names = list(pipe[:-1].get_feature_names_out())
        explanation = explainer(transformed)
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            values = values[:, :, target_index]
        base_values = np.asarray(explanation.base_values)
        if base_values.ndim > 1:
            base_values = base_values[:, target_index]
        base_values = np.broadcast_to(base_values, (len(rows),))

    if values.shape != data.shape or values.shape != (len(rows), len(names)):
        raise ValueError("SHAP feature names do not match transformed model features")
    return {"values": values, "base_values": base_values, "data": data, "feature_names": names}


def explain_prediction(pipe, row, background, explainer_path, target_index=0):
    explanation = explain_predictions(pipe, row[:1], background, explainer_path, target_index)
    return {
        "values": explanation["values"][0].tolist(),
        "base_values": float(explanation["base_values"][0]),
        "data": explanation["data"][0].tolist(),
        "feature_names": explanation["feature_names"],
    }
