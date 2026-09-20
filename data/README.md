# V76 WRSG graph data

The large V76 WRSG split files are not stored directly in this Git repository.

## Frozen split identities

| Split | Graphs | SHA256 |
| --- | ---: | --- |
| Train | 15,688 | `4d47415a3636ec483db28b51040cd1d03bc642da0f1fb40cb38b5c88b0c5be5f` |
| Validation | 1,812 | `7b782547684f2c4d1556a89e07c564fba32a467ddba4d6e15557728ee24ac2cd` |
| Test | 1,790 | `e0a9b69ce94691dc56b9c7ab2d68b6981ca9eeae9d4125fc0eda2053d850cc51` |

The historical server locations are retained only in
`data/manifests/v76_data_inventory.json` and the Stage-1 provenance artifacts.
They are not runtime requirements of the public package.

## Local computer vs server

The Git repository may live on a local workstation while the large graph files
remain on a separate experiment server. Do not copy server-only absolute paths
into the public configuration.

On the server, pass the graph locations explicitly:

```bash
python scripts/validate_v76.py \
  --train-graphs /path/on/server/to/step5d_patch_merged_graphs_train.pt \
  --val-graphs /path/on/server/to/step5d_patch_merged_graphs_val.pt
```

The frozen test split is not read by the V76 public validation command.
