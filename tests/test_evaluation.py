from archiguard.hgt.training_core import (
    predict_labels_from_probs,
    selection_score,
    threshold_candidates,
)


def test_threshold_candidates():
    values = threshold_candidates()
    assert len(values) == 91
    assert values[0] == 0.05
    assert values[-1] == 0.95
    assert values[52] == 0.57


def test_prediction_threshold_semantics():
    probs = [0.0, 0.569999, 0.57, 0.9]
    assert predict_labels_from_probs(probs, 0.57) == [0, 0, 2, 2]


def test_performance_selection_score():
    metrics = {
        "macro_f1": 0.8,
        "balanced_acc": 0.6,
        "recall_low": 0.7,
        "recall_high": 0.9,
    }
    expected = 0.70 * 0.8 + 0.30 * 0.6
    assert abs(selection_score(metrics, "performance") - expected) < 1e-15
