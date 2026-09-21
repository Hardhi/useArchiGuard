# ArchiGuard WRSG V76 Compatibility Artifacts

This directory records the recovered and certified WRSG preprocessing
contract used by the frozen ArchiGuard V76 HGT encoder.

## Certified public components

The reusable implementation is located in:

- `src/archiguard/wrsg/preprocessing.py`
- `src/archiguard/wrsg/schema.py`

The public preprocessing implementation was compared against the
historical V76 trainer over all 15,688 V75 training graph occurrences.

The certification covers four modes:

- `full + profile`
- `strong_only + profile`
- `none + profile`
- `full + no_profile`

For every mode:

- node tensor mismatches: 0
- edge tensor mismatches: 0
- numeric feature mismatches: 0

The recovered model-input contract contains:

- 18 node types
- 57 forward relation types
- 57 deterministic reverse relation types
- 114 HGT relation types
- 7 graph-level numeric features

## Historical reconstruction scope

Historical WRSG construction source code was recovered and hash-certified.

The original FixEval direct Step-2 input snapshot and historical V2/V3
manifest files are no longer retained. Therefore, byte-for-byte raw-data
to V7 historical replay is not claimed.

The released implementation should be interpreted as a historically
grounded deterministic reconstruction with exact V76 preprocessing
compatibility.

## Current release boundary

This release freezes:

1. historical WRSG provenance;
2. V75 raw graph corpus contract;
3. historical V76 GraphSpec;
4. public V76-compatible preprocessing;
5. public frozen WRSG schema.

The public base WRSG builder and subsequent runtime/fine-grained/profile
construction modules are released separately after their own
compatibility certification.
