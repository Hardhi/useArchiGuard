# V76 WRSG data

The large V76 WRSG graph splits are intentionally not stored in this Git repository.

Canonical frozen split sizes:

- train: 15,688 graphs
- validation: 1,812 graphs
- test: 1,790 graphs

Canonical SHA256 values:

- train: `4d47415a3636ec483db28b51040cd1d03bc642da0f1fb40cb38b5c88b0c5be5f`
- validation: `7b782547684f2c4d1556a89e07c564fba32a467ddba4d6e15557728ee24ac2cd`
- test: `e0a9b69ce94691dc56b9c7ab2d68b6981ca9eeae9d4125fc0eda2053d850cc51`

The local/Git repository stores code, the frozen checkpoint, configuration, and audit artifacts.
The experiment server stores the large `.pt` graph files.

For the certified frozen validation replay, copy/pull the repository to the server and run:

```bash
python scripts/validate_v76.py \
  --train-graphs /SERVER/PATH/step5d_patch_merged_graphs_train.pt \
  --val-graphs /SERVER/PATH/step5d_patch_merged_graphs_val.pt \
  --device cuda:0 \
  --output results/v76_validation_replay.json
```

The train split is read only to reconstruct the historical class weights used in validation loss.
No training, backward pass, or optimizer step is performed. The test split is not accessed by the validation script.
