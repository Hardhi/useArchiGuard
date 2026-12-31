"""Use the frozen route implementation with only output-directory rebinding."""

import hashlib
from pathlib import Path


_template = Path('/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/strict_binding_src_01/strict_routes.py')
_raw = _template.read_bytes()
if _template.resolve() != _template or hashlib.sha256(_raw).hexdigest() != '5edeaa928ed9f22fcf369941054c2c5af95f0a8682db1c5dae149a1069879250':
    raise ValueError('frozen route implementation changed')
for _view in (b'full', b'matched', b'cf'):
    _old = b"'strict_routes_" + _view + b"_01'"
    if _raw.count(_old) != 1:
        raise ValueError('ambiguous route output path')
    _raw = _raw.replace(_old, b"'quarantine_routes_" + _view + b"_01'")
exec(compile(_raw, str(_template), 'exec', dont_inherit=True), globals())
