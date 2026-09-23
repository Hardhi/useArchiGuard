# CodeCriticBench synthetic reproduction example

This directory exercises the complete public reproduction workflow without
model weights or benchmark data. Its adapters are deterministic test doubles
and are rejected by formal mode. The resulting numbers are not paper results.

Run from the repository root:

```bash
python examples/codecriticbench_demo/run_demo.py --workspace /tmp/archiguard-demo
```

The example deliberately keeps target values in a separate ground-truth file.
The dataset also contains decoy target fields to demonstrate that preparation
lexically skips those values. Ground truth is opened only after all three-arm
predictions are frozen and an authorization record is written.
