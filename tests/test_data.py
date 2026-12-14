"""Tests for data loading, cleaning, features, splitting and baselines.

Owner: Shahmeer Abdullah
"""

import inspect


def test_agreed_interface_exists():
    """The functions teammates depend on exist with the agreed parameter names."""
    from noshow import baselines, data, evaluate, explain, features, models

    assert list(inspect.signature(data.load_raw).parameters) == ["path"]
    assert list(inspect.signature(data.clean).parameters) == ["df"]
    assert list(inspect.signature(features.build_features).parameters) == ["df"]
    assert list(inspect.signature(data.time_split).parameters) == ["df", "test_frac"]
    assert features.time_split is data.time_split
    assert list(inspect.signature(models.train).parameters) == ["name", "X", "y"]
    assert callable(models.save) and callable(models.load)
    assert list(inspect.signature(evaluate.evaluate).parameters) == [
        "model", "X_test", "y_test", "threshold",
    ]
    assert list(inspect.signature(explain.explain).parameters) == ["model", "X_row"]
    for cls in (baselines.MajorityBaseline, baselines.RuleBaseline):
        for method in ("fit", "predict", "predict_proba"):
            assert hasattr(cls, method)
