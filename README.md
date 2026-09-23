# ArchiGuard

This repository contains the public ArchiGuard implementation: the certified
V76 WRSG-aware HGT component, complete WRSG construction, selective Lead/Review
agents, deterministic evidence admission, and constrained four-dimension
scoring.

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

## Lead/Review, Controller, and Scorer

The public pipeline preserves the frozen V148W role boundary:

```text
Lead -> Agent A -> gate -> conditional B -> C -> D -> E
```

All agents are residual challengers. Agent C is not a verifier, agent output is
not evidence, and router/HGT output is candidate discovery only. The
deterministic Controller is the sole evidence-admission authority. A candidate
refutation is admitted only when artifact, route, path, and provenance bindings
match exactly; both executions cover the cited path; the two execution
signatures agree; and the observed failure agrees with the predicted failure.
The only public global claim states are `REFUTED` and `UNRESOLVED`.

The scorer uses constrained A-J next-token decisions (A=1 through J=10), with
`do_sample=false`, a 6,500-token input limit, and item batches of two. For the
evidence arm, an admitted `REFUTED` result caps correctness-related dimensions
at 3. Maintainability is independent and is never capped by that rule.

The Python APIs are:

```python
from archiguard.agents import ArtifactFacts, RouteCandidate
from archiguard.controller import DeterministicController
from archiguard.pipeline import ArchiGuardPipeline
from archiguard.scoring import DeterministicScorer, ScoringArm
```

Execution is adapter-based. Unit tests use deterministic fake agent, execution,
and scoring adapters, so they require neither Llama weights nor benchmark data.
The frozen public protocol is under `configs/protocols/`.

### Use the local Meta-Llama-3-8B-Instruct model

Model weights are deliberately excluded from Git. On the experiment server,
point the runtime at the existing local model directory:

```bash
export ARCHIGUARD_LLAMA_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct
python -m pip install -e ".[llama]" --no-build-isolation
python scripts/verify_local_llama.py
```

Then construct the shared local-only runtime and adapters:

```python
from archiguard.agents import LocalLlamaAgentBackend
from archiguard.llama import LocalLlamaRuntime
from archiguard.scoring import LocalLlamaScoringBackend

runtime = LocalLlamaRuntime()  # reads ARCHIGUARD_LLAMA_MODEL_PATH
agent_backend = LocalLlamaAgentBackend(runtime)
scoring_backend = LocalLlamaScoringBackend(runtime)
```

Loading uses `local_files_only=True`; the public code never downloads weights
and contains no absolute server path. The verification command checks all nine
frozen configuration, tokenizer, and weight-shard hashes without loading the
model. Ground truth, private tests, labels, and scores remain outside the
pre-freeze input contract.

The complete offline contract certification is:

```bash
python scripts/certify_agent_controller_scorer.py
```

## CodeCriticBench reproduction

The public V148W-R2 workflow is implemented as a sequence of independently
audited stages. It creates VR/VB pairs, runs the ArchiGuard system, produces the
three benchmark-aligned scoring arms, freezes every prediction, and only then
permits ground truth to be opened. The formal model is
`Meta-Llama-3-8B-Instruct`, loaded locally through
`ARCHIGUARD_LLAMA_MODEL_PATH`.

The frozen formal counts are:

- 4,299 base rows and 8,598 VR/VB artifacts
- 2,756 full-agent and 5,842 deterministic system records
- 8,316 scoring rows and 16,838 variant checklist items
- 24,948 three-arm records and 50,514 item predictions
- 40,298 new model item calls and 8,419 ground-truth items

The three arms are `DIRECT_LLAMA`, `FULL_ARCHIGUARD_STANDARD`, and
`FULL_ARCHIGUARD_DIMENSION_AWARE`. The dimension-aware arm rescores only
Correctness Verification. It reuses the Standard scores item-for-item for
Maintainability, Correctness, and Reliability, and applies the frozen 3/7/8
caps only under their specified conditions.

Install the formal extras and verify the local model before starting:

```bash
python -m pip install -e ".[benchmark,llama]" --no-build-isolation
export ARCHIGUARD_LLAMA_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct
python scripts/verify_local_llama.py
```

Use a new workspace for each run. A workspace becomes permanently analysis-only
after ground truth is opened. The dataset, route/contract records, checklist
coverage, ground truth, model weights, shard outputs, and generated reports stay
outside Git.

```bash
WORKSPACE=/path/to/fresh/codecriticbench-run
DATASET=/path/to/codecriticbench.jsonl
ROUTES=/path/to/paired_routes_no_target.jsonl
COVERAGE=/path/to/cv_coverage_no_target.jsonl
GROUND_TRUTH=/path/to/ground_truth.jsonl

python scripts/reproduce_codecriticbench.py prepare \
  --dataset "$DATASET" --workspace "$WORKSPACE" --formal

for i in $(seq 0 15); do
  python scripts/reproduce_codecriticbench.py system-shard \
    --workspace "$WORKSPACE" --routes "$ROUTES" \
    --executor-factory project.executor:create_executor \
    --shard-index "$i" --shard-count 16 --formal
done

python scripts/reproduce_codecriticbench.py merge-system \
  --workspace "$WORKSPACE" --shard-count 16 --formal

for i in $(seq 0 15); do
  python scripts/reproduce_codecriticbench.py score-shard \
    --workspace "$WORKSPACE" --coverage "$COVERAGE" \
    --shard-index "$i" --shard-count 16 --formal
done

python scripts/reproduce_codecriticbench.py merge-scores \
  --workspace "$WORKSPACE" --shard-count 16 --formal
python scripts/reproduce_codecriticbench.py authorize-ground-truth \
  --workspace "$WORKSPACE" --formal
python scripts/reproduce_codecriticbench.py analyze \
  --workspace "$WORKSPACE" --ground-truth "$GROUND_TRUTH" --formal
```

`ROUTES` is a target-blind JSONL file keyed by prepared `sample_id`. Each
record binds `artifact_sha256`, selects `FULL_AGENT` or
`DETERMINISTIC_CONTRACT`, and carries the frozen `routes` field used for
candidate discovery. The full-agent executor factory returns the public
`EvidenceExecutor` adapter for the reviewer's sandbox. Formal mode rejects
mock Agent, executor, route, and scoring components, requires all 6,622
Correctness Verification coverage records, and validates every frozen count.

For an offline smoke reproduction that needs neither model weights nor
benchmark data:

```bash
python examples/codecriticbench_demo/run_demo.py --workspace /tmp/archiguard-demo
python scripts/certify_codecriticbench_reproduction.py
```

The exact contract is frozen in
`configs/protocols/codecriticbench_reproduction.json`. The certification writes
`audit/codecriticbench_reproduction_report.json` and
`audit/codecriticbench_reproduction_provenance.json`.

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

## Development roadmap

Completed public stages are the frozen V76 HGT release, WRSG preprocessing and
schema, complete WRSG construction, Lead/Review + Controller + Scorer, and the
end-to-end CodeCriticBench reproduction scripts and examples.
