from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "train_v76.py"


def test_historical_replay_is_guarded_without_v50():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--mode", "historical-replay"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    text = (result.stdout + "\n" + result.stderr).lower()
    assert "v50" in text
    assert "random initialization" in text
