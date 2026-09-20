# V76 Public Validation Replay

This directory records a full validation replay using the public ArchiGuard V76 implementation.

## Files

- `v76_public_validation.json`: final server-side replay produced by the public `scripts/validate_v76.py` entry point.
- `environment.json`: Python, PyTorch, CUDA, GPU, and driver information for the successful replay environment.

## Dataset

- Training graphs: 15,688
- Validation graphs: 1,812
- Test split accessed: no

The training split is read only to recover the class weights used by the historical evaluator. No training, backward pass, or optimizer step is performed.

## Result

- Preprocessing mismatches: 0
- Correctness decision mismatches: 0
- Robustness decision mismatches: 0
- Historical threshold: 0.57
- Public threshold: 0.57
- Historical validation score: 0.8537332684758019
- Public validation score: 0.8537332684758019
- CodeContests F1: 0.7521322253675462

Status: PASS