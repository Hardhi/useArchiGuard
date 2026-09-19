from archiguard.hgt.training_core import (
    predict_labels_from_probs,
    selection_score,
    threshold_candidates,
)


def test_threshold_candidates():
    xs = threshold_candidates()
    assert len(xs) == 91
    assert xs[0] == 0.05
    assert xs[-1] == 0.95
    assert xs[1] == 0.06


def test_prediction_threshold_semantics():
    assert predict_labels_from_probs([0.56, 0.57, 0.58], 0.57) == [0, 2, 2]


def test_performance_selection_score():
    m = {
        "macro_f1": 0.853724915230332,
        "balanced_acc": 0.8537527593818984,
    }
    score = selection_score(m, "performance")
    assert abs(score - 0.8537332684758019) < 1e-15
