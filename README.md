# ArchiGuard HGT V76 Artifact

This package contains the frozen WRSG-aware HGT encoder used in the ArchiGuard experiments.

## Contents

- `checkpoints/wrsg_hgt_v76_seed42.pt`
  - byte-exact frozen V76 checkpoint
- `configs/hgt_v76.yaml`
  - documented formal V76 settings
- `artifacts/v76/original/`
  - exact original V76 trainer
- `artifacts/v76/config/`
  - graph schema and formal variant definition
- `artifacts/v76/results/`
  - formal training metrics and log
- `artifacts/v76/audit/`
  - sanity, patch, lineage, and trainer-configuration audits
- `data/manifests/`
  - V76 training-data inventory when available

## Integrity

Expected trainer SHA256:

`d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8`

Expected checkpoint SHA256:

`15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459`

To verify after downloading:

```bash
sha256sum checkpoints/wrsg_hgt_v76_seed42.pt
sha256sum artifacts/v76/original/step5s_c_clean_masked_runtime_hgt_trainer.py
```

## Reproduction scope

This package is sufficient to restore the frozen V76 encoder used by ArchiGuard.

Full training-from-scratch reproduction additionally requires reconstruction of the
APPS, CodeContests, and FixEval WRSG training corpus and the historical warm-start
lineage. Those components should be released separately rather than silently
reconstructed from the final checkpoint.
