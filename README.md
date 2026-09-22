# ArchiGuard

This repository contains the public implementation and certified artifact for the
WRSG-aware HGT component used by ArchiGuard.

The current release scope is the frozen V76 HGT encoder and its reproducibility
artifacts. The remaining ArchiGuard components, including WRSG construction,
inspection routing, PCR construction, constrained agents, deterministic evidence
admission, and final scoring, will be added in later stages.

## Current certified component

The frozen checkpoint is:

`checkpoints/wrsg_hgt_v76_seed42.pt`

Certified properties:

- seed: `42`
- hidden dimension: `128`
- HGT layers: `2`
- MLP layers: `2`
- parameters: `5,074,323`
- node types: `18`
- edge types: `114`
- selected epoch: `18`
- threshold: `0.57`
- validation score: `0.8537332684758019`
- checkpoint SHA256: `15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459`

The HGT is used for structured graph encoding and inspection routing. It does not
directly determine the final ArchiGuard code-evaluation score.

## Complete WRSG builder

The public construction API composes the certified stages in their historical
order: base graph, runtime patch, fine-grained augmentation, runtime profile,
and frozen V76 preprocessing.

```python
from archiguard.wrsg import prepare_complete_wrsg

model_input = prepare_complete_wrsg(
    pair,
    runtime_mode="full",
    profile_mode="profile",
)
```

`pair` contains `candidate_row`, `reference_row`, and `pair_source`, matching
the public base-builder contract. A trusted precomputed `runtime_patch` may be
supplied to avoid executing candidate code again. The builder uses the frozen
18-node, 114-relation V76 schema and performs the historical 20-to-25 dimension
runtime alignment during preprocessing.

Run the complete integration certification with:

```bash
PYTHONPATH=src python scripts/certify_complete_wrsg.py
```

This performs six strict frozen-checkpoint forward passes, writes the complete
audit records, and creates `ArchiGuard_WRSG_complete_builder_certified.zip` in
the parent directory. It does not train or modify the model.

## Repository and server are separate

The Git repository can be maintained on a local computer while the large WRSG
train/validation files remain on an experiment server.

The public repository does not hard-code server paths such as
`/home/user50101/...`.

Historical server locations are retained only inside provenance artifacts, such
as:

- `data/manifests/v76_data_inventory.json`
- `artifacts/v76/stage1/config/hgt_v76_resolved.yaml`

These historical paths are records, not runtime requirements.

## Installation

On a normal machine with package access:

```bash
python -m pip install -e ".[dev]"
```

On an offline experiment server where PyTorch and pytest are already installed,
you can either run the repository scripts directly or use:

```bash
python -m pip install -e . --no-build-isolation --no-deps
```

The scripts also add `src/` to `sys.path`, so checkpoint verification does not
require installation.

## Verify the frozen checkpoint

```bash
python scripts/verify_v76_checkpoint.py
```

Expected final line:

```text
V76 CHECKPOINT VERIFICATION: PASS
```

## Inspect the model

```bash
python scripts/inspect_v76_model.py
```

## Run unit tests

```bash
pytest -q
```

These tests do not require the large WRSG train/validation files.

## Run the full frozen validation replay on the server

The public validation command requires the frozen V76 train split only to
recover the historical class weights. It does not train the model and it does
not access the test split.

Example:

```bash
python scripts/validate_v76.py \
  --train-graphs /path/on/server/to/step5d_patch_merged_graphs_train.pt \
  --val-graphs /path/on/server/to/step5d_patch_merged_graphs_val.pt \
  --device cuda:0
```

The certified split identities are documented in `data/README.md`.

Expected values include:

- validation items: `1812`
- threshold: `0.57`
- validation score: `0.8537332684758019`
- macro-F1: `0.853724915230332`
- accuracy: `0.8537527593818984`
- false-high: `120`
- false-low: `145`
- recall-low: `0.8675496688741722`
- recall-high: `0.8399558498896247`
- CodeContests macro-F1: `0.7521322253675462`

The test split is not read by this command.

## Public V76 entry point

Frozen validation can also be invoked through:

```bash
python scripts/train_v76.py \
  --mode validate-frozen \
  --train-graphs /path/on/server/to/train.pt \
  --val-graphs /path/on/server/to/val.pt \
  --device cuda:0
```

Exact historical training replay is deliberately guarded:

```bash
python scripts/train_v76.py --mode historical-replay
```

The original V50 warm-start checkpoint has not been recovered. Random
initialization is therefore not permitted to be described as exact historical
V76 replay.

## Reproducibility artifacts

Stage 1 is stored under:

`artifacts/v76/stage1/`

It contains the original V76 trainer, recovered configuration, preprocessing
equivalence audit, one-step training equivalence audit, and original release
provenance.

Stage 2 is stored under:

`artifacts/v76/stage2/`

It contains the complete 1,812-item frozen validation replay, CUDA numerical
repeatability audit, threshold and metric reproduction, and per-item prediction
equivalence records.

Stage 2 reports:

- preprocessing mismatches: `0`
- legacy strict CUDA numerical mismatches: `569`
- CUDA numerical out-of-tolerance cases: `0`
- full correctness-decision mismatches: `0`
- full robustness-decision mismatches: `0`

The strict CUDA mismatch count is retained for audit transparency. The certified
criterion is numerical equivalence within the independently measured CUDA
repeatability envelope together with exact decision and metric equivalence.

## Data

Large graph splits are not committed to this repository. See:

- `data/README.md`
- `data/manifests/v76_data_inventory.json`

## Historical replay limitation

Frozen-checkpoint loading and full validation behavior are certified.

Exact historical optimization replay additionally requires the original V50
warm-start checkpoint. Until that artifact is recovered and verified, the
public historical-replay mode remains disabled.

## Next development stage

After the V76 HGT release is finalized, the repository will be extended in this
order:

1. WRSG construction from source/repository inputs.
2. HGT-based inspection routing.
3. PCR construction and freezing.
4. Lead and Observer Agent observation generation.
5. Deterministic evidence admission and selective interaction.
6. Evidence-grounded final scoring.
7. End-to-end CodeCriticBench reproduction.
