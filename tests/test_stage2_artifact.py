from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY = REPO_ROOT / "artifacts" / "v76" / "stage2" / "audit" / "stage2_summary.json"


def test_certified_stage2_summary():
    assert SUMMARY.exists()
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert data["frozen_checkpoint_validation_replay"]["certified"] is True
    assert data["historical_training_replay"]["certified"] is False
    assert data["validation"]["count"] == 1812
    assert data["forward_equivalence"]["preprocessing_mismatch_n"] == 0
    assert data["forward_equivalence"]["full_correctness_decision_mismatch_n"] == 0
    assert data["forward_equivalence"]["full_robustness_decision_mismatch_n"] == 0
    assert data["cuda_equivalence"]["numerical_out_of_tolerance_n"] == 0
    assert data["checkpoint"]["threshold"] == 0.57
    assert data["checkpoint"]["val_score"] == 0.8537332684758019
