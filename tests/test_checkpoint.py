from pathlib import Path

from archiguard.hgt.inference import (
    EXPECTED_V76_CHECKPOINT_SHA256,
    load_v76_checkpoint,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"


def test_checkpoint_identity_and_load():
    assert CHECKPOINT.exists()
    assert sha256_file(CHECKPOINT) == EXPECTED_V76_CHECKPOINT_SHA256

    loaded = load_v76_checkpoint(CHECKPOINT, device="cpu", strict=True)
    model = loaded["model"]
    ckpt = loaded["checkpoint"]

    assert loaded["missing_keys"] == []
    assert loaded["unexpected_keys"] == []
    assert sum(p.numel() for p in model.parameters()) == 5_074_323
    assert int(ckpt["seed"]) == 42
    assert int(ckpt["epoch"]) == 18
    assert float(ckpt["threshold"]) == 0.57
    assert float(ckpt["val_score"]) == 0.8537332684758019
