# ArchiGuard V76 Frozen-Checkpoint Validation Replay

Status: PASS

Validation examples: 1812

## Frozen checkpoint

Best epoch: 18

Threshold: 0.57

Validation score: 0.8537332684758019

## Preprocessing

Mismatches: 0

## CUDA numerical equivalence

Legacy strict numerical mismatch count:
569

Numerical out-of-tolerance count:
0

Maximum binary-logit difference:
7.62939453125e-06

Maximum robustness-logit difference:
6.103515625e-05

Maximum embedding difference:
1.52587890625e-05

Maximum probability difference:
8.344650268554688e-07

The strict mismatch count is retained for audit transparency.
The repeated-forward probe showed that these differences remain inside
the independently measured CUDA repeatability envelope and preserve
all correctness and robustness decisions.

## Decision equivalence

Correctness mismatches:
0

Robustness mismatches:
0

## Threshold replay

Historical:
0.57

Public:
0.57

Checkpoint:
0.57

## Validation score replay

Historical:
0.8537332684758019

Public:
0.8537332684758019

Checkpoint:
0.8537332684758019

## CodeContests slice

Metric path:
subset_code_contests.macro_f1

Historical:
0.7521322253675462

Public:
0.7521322253675462

Epoch-18 log:
0.7521322253675462

## Validation loss

Historical predict_rows:
1.5623769989537355

Epoch-18 log:
1.5623770160116437

## Safety

Training performed: False

Backward performed: False

Optimizer step performed: False

Test split accessed: False

Checkpoint modified: False

## Historical training replay limitation

Frozen-checkpoint inference and validation replay are certified.

Exact historical training replay remains guarded because the original
V50 warm-start checkpoint has not been recovered.
