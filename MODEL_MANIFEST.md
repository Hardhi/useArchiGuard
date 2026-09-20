# ArchiGuard WRSG-HGT V76 Model Manifest

This repository contains the frozen WRSG HGT checkpoint used by the ArchiGuard
experiments.

## Formal model

- Variant: `hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2`
- Seed: `42`
- Hidden dimension: `128`
- HGT layers: `2`
- MLP layers: `2`
- Parameter count: `5,074,323`
- Node types: `18`
- Edge types: `114`
- Selected checkpoint epoch: `18`
- Decision threshold: `0.57`
- Historical validation score: `0.8537332684758019`

## Exact artifact identities

Historical trainer SHA256:

`d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8`

Frozen checkpoint SHA256:

`15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459`

Checkpoint size:

`20586307` bytes

## Provenance

The byte-exact historical V76 trainer is preserved at:

`artifacts/v76/stage1/original/step5s_c_clean_masked_runtime_hgt_trainer.py`

The original release provenance is preserved at:

`artifacts/v76/stage1/release/INITIAL_RELEASE_MANIFEST.json`

The complete public frozen-validation certification is preserved at:

`artifacts/v76/stage2/audit/stage2_summary.json`

## Role in ArchiGuard

The V76 HGT checkpoint is a frozen structural program encoder used for WRSG
representation and inspection routing. It is not a source-level fault-location
oracle and does not directly determine the final ArchiGuard evaluation score.

## Historical training replay limitation

Frozen-checkpoint loading and validation behavior are certified. Exact
historical optimization replay is not currently certified because the original
V50 warm-start checkpoint is unavailable. Random initialization must not be
reported as exact historical V76 replay.
