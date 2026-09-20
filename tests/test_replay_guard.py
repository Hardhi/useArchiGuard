import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY = (
    REPO_ROOT
    / "artifacts"
    / "v76"
    / "stage1"
    / "audit"
    / "historical_replay_policy.json"
)


def test_exact_historical_replay_is_guarded_without_v50():
    assert POLICY.exists()
    policy = json.loads(POLICY.read_text(encoding="utf-8"))

    assert policy.get("available") is False
    assert policy.get("full_exact_historical_replay_allowed") is False
    assert policy.get("random_initialization_may_be_called_exact_replay") is False
