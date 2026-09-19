# ArchiGuard WRSG-HGT V76 Model Manifest

This directory contains the frozen WRSG HGT checkpoint used by the ArchiGuard experiments.

## Formal model

- Variant: `hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2`
- Seed: `42`
- Hidden dimension: `128`
- HGT layers: `2`
- Selected checkpoint epoch: `18`
- Decision threshold: `0.57`
- Historical validation score: `0.8537332684758019`

## Exact artifact identities

Trainer SHA256:

`d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8`

Frozen checkpoint SHA256:

`15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459`

Checkpoint size:

`20586307` bytes

## Important

The checkpoint in `checkpoints/wrsg_hgt_v76_seed42.pt` is copied byte-for-byte
from the formal V76 experiment. It is not recreated with `torch.save()`.

The model is used as a frozen structural program encoder. It is not a source-level
fault-location oracle and does not directly determine the final ArchiGuard score.

The full original trainer is preserved under:

`artifacts/v76/stage1/original/step5s_c_clean_masked_runtime_hgt_trainer.py`

See artifacts/v76/stage1/release/INITIAL_RELEASE_MANIFEST.json for the original V76 release provenance.
