# ArchiGuard: V76 HGT Release

This repository currently contains the certified frozen WRSG-aware HGT component used by ArchiGuard. The remaining ArchiGuard components (WRSG construction, routing, PCR construction, constrained agents, deterministic evidence controller, and final scorer) will be added in later stages.

## Current release scope

The current repository certifies the V76 HGT checkpoint and its frozen validation behavior. The HGT module is used for structured graph encoding and inspection routing. It does not directly determine the final ArchiGuard score.

## Repository layout

```text
checkpoints/
  wrsg_hgt_v76_seed42.pt

configs/
  hgt_v76.yaml

src/archiguard/hgt/
  dataset.py
  evaluate.py
  exact_core.py
  features.py
  inference.py
  losses.py
  model.py
  schema.py
  train.py
  training_core.py

scripts/
  verify_v76_checkpoint.py
  inspect_v76_model.py
  validate_v76.py
  train_v76.py
  build_release_manifest.py

tests/
  test_checkpoint.py
  test_graph_spec.py
  test_evaluation.py
  test_replay_guard.py
  test_stage2_artifact.py

artifacts/v76/stage1/
  historical source and Stage-1 equivalence audits

artifacts/v76/stage2/
  full 1,812-item frozen validation replay and audit artifacts

data/
  manifests and documentation for the large external WRSG split files
```

## Installation on the local computer

From the repository root:

```bash
python -m pip install -e .
```

For development/tests:

```bash
python -m pip install -e ".[dev]"
```

## Verify the frozen checkpoint locally

The checkpoint is kept in Git and can be verified without the large server datasets:

```bash
python scripts/verify_v76_checkpoint.py
python scripts/inspect_v76_model.py
pytest -q
```

Expected core identity:

- seed: 42
- hidden dimension: 128
- HGT layers: 2
- parameters: 5,074,323
- node types: 18
- edge types: 114
- selected epoch: 18
- threshold: 0.57
- validation score: 0.8537332684758019
- checkpoint SHA256: `15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459`

## Local repository vs experiment server

Do not put server-specific absolute paths in the Git configuration.

The local/Git repository contains:

- source code
- frozen V76 checkpoint
- Stage-1 and Stage-2 audit artifacts
- tests and scripts
- configuration and manifests

The experiment server contains the large WRSG graph splits. After pulling/copying this repository to the server, pass those paths at runtime:

```bash
python scripts/validate_v76.py \
  --train-graphs /SERVER/PATH/step5d_patch_merged_graphs_train.pt \
  --val-graphs /SERVER/PATH/step5d_patch_merged_graphs_val.pt \
  --device cuda:0 \
  --output results/v76_validation_replay.json
```

The certified validation script never opens the test split.

## Stage 1

`artifacts/v76/stage1/` preserves the historical V76 trainer, recovered configuration, preprocessing equivalence, and one-step training equivalence evidence.

## Stage 2

`artifacts/v76/stage2/` preserves the complete 1,812-item frozen validation replay. The certified result includes:

- preprocessing mismatches: 0
- CUDA numerical out-of-tolerance: 0
- correctness decision mismatches: 0
- robustness decision mismatches: 0
- threshold: 0.57
- macro-F1: 0.853724915230332
- validation score: 0.8537332684758019
- CodeContests macro-F1: 0.7521322253675462

The Stage-2 audit also retains the strict CUDA numerical mismatch count for transparency. It is not treated as a semantic failure because repeated-forward attribution showed decision-preserving CUDA numerical variation.

## Historical training replay

Exact historical optimization replay is currently disabled because the original V50 warm-start checkpoint has not been recovered. Random initialization is not accepted as an exact historical replay substitute.

The frozen V76 checkpoint and full validation behavior are certified independently of that missing historical predecessor.

## Data

See `data/README.md` and `data/manifests/v76_data_inventory.json`.

## Next ArchiGuard implementation stage

After this HGT release is finalized, development should proceed to the next method component in this order:

```text
source program/repository
  -> WRSG construction
  -> frozen HGT routing
  -> PCR construction
  -> Lead / Observer observations
  -> deterministic evidence admission controller
  -> admitted evidence
  -> final scorer
```
