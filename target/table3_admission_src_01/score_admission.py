"""A–J tokenizer admission and the existing CPU route audit, without the JSON pilot."""
import argparse
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys


BASE = Path('/home/jh/p1_recovery_20261019')
ROOT = BASE / 'faircode_v13_iterative_20261219'
ENTRY = ROOT / 'table3_admission_src_01'
SCORER = ROOT / 'table3_scorer_src_01'
ROUTE_IMPL = ROOT / 'quarantine_binding_src_02'
RECEIPT_PATH = ROOT / 'table3_scorer_admission_01/tokenizer.json'
BOUND_ROUTES = ROOT / 'quarantine_table3_route_binding_01/binding.json'
MODEL = BASE / 'model/Meta-Llama-3-8B-Instruct'
DELIVERY = '2287e9d4863525947e5859ff05f1a2fed18ba08ada793a295befb5d627906866'
STREAM = '39842ba8f4809ee05a49626f361550b2b8c2772c4f5ca9ab81412736c670c8ee'
V4 = 'dec8ebeb4da70aee752fb95514b740500869039082f49fe5a568c9c866f334b0'
MODEL_PROTOCOL = 'faircode-table3-v149a-ab-logit-v1'
FILES = {
    'table3_scorer.py': 'ef8ba4bcf085cec39b5a40b66ce61bbe3352e803e0db5dd005187cfeb71d1096',
    'project_metadata.py': '4bf18a1c70b92a9ba3dc7d56ba7cb48563213a9d2d8ee3190a86cd570a153df4',
    'source_metadata.json': '8994e5e27b374cd1d7aa5384f21b34cce0fc2f5c4c2dd3134564e2ba49b26463',
    'v149_shared.py': 'a08c324c721acdcc16d6c57b664a4387df8cd001988d605a2bc68929c128d398',
    'verify_development_inputs.py': 'e55cae38b02c9f73c5a2100291efc5f97d20465b25fd577a67a87456808c0ba9',
    'target_tokenizer_preflight.py': '430e31f4b0a977b36c4928accb360f1b1ebc10a1e9bf11e38bfc0bf18f231445',
    'reference/baseline_protocol_freeze.json': '1a8fdcad40e397a5fdc0f63dff32e1aa39839d5fae65bac90ce6f75c1e167776',
    'reference/codecriticbench_selected_dimension_contract.json': '9469064e266b56cab0ec33708cf1465501d68d1e2ac65d7eaf70e8ac12c6228e',
}
ROUTE_FILES = {
    'strict_routes.py': '58ad747ebc9158d0cd427055663df2a612071698ceeab27f6fe774630a4314d3',
    'strict_chain.py': '7389e430ed559530e068cf07959d9ae7e96289a5d1f5b82761d58665528167b2',
}
ROUTE_ORIGIN = '969fad633bbb8fbb3c362f2ca92b81cbf953aa1d453c85a2bbc5c92b15d814b4'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def read(path, pin=None):
    need(path.resolve() == path and path.is_file(), 'unbound file: '+path.name)
    raw = path.read_bytes()
    need(pin is None or sha(raw) == pin, 'source changed: '+path.name)
    return raw


def sources():
    for path, pin in FILES.items():
        read(SCORER / path, pin)
    return dict(FILES)


def protect(event, args):
    if event in {'subprocess.Popen', 'socket.connect', 'os.system'}:
        raise ValueError('CPU verification cannot launch jobs or connect')
    if event == 'open' and isinstance(args[0], (str, bytes)):
        f = Path(os.fsdecode(args[0]))
        need(f.name not in {'CodeCriticBench.jsonl', 'targets_private.jsonl',
                            'construction_key_private.json', 'predictions_no_target.jsonl'}
             and f.suffix not in {'.safetensors', '.pt', '.pth', '.ckpt', '.bin'},
             'weights, historical predictions and labels are outside scorer admission')


def validate_tokenizer(obj):
    need(obj['status'] == 'TABLE3_TOKENIZER_DEVELOPMENT_VERIFIED'
         and (obj['programs'], obj['items']) == (547, 1063)
         and obj['prompt_token_stream_sha256'] == STREAM
         and type(obj['input_tokens']) is int and 0 < obj['input_tokens'] <= 6500 * 1063
         and type(obj['head_tail_truncated']) is int and 0 <= obj['head_tail_truncated'] <= 1063
         and type(obj['model_calls']) is int and obj['model_calls'] == 0
         and all(obj[k] is False for k in
                 ('human_labels_read', 'weights_loaded', 'historical_weight_bytes_verified')),
         'A–J development tokenizer receipt mismatch')


def proof():
    sys.addaudithook(protect)
    pins = sources()
    sys.path.insert(0, str(SCORER))
    from target_tokenizer_preflight import main
    old = sys.argv
    out = StringIO()
    try:
        sys.argv = ['target_tokenizer_preflight.py', '--reference', str(SCORER),
                    '--v4-inputs', str(BASE / 'data/v4/inputs.jsonl'),
                    '--model', str(MODEL), '--projection', str(SCORER / 'source_metadata.json')]
        with redirect_stdout(out):
            main()
    finally:
        sys.argv = old
    result = json.loads(out.getvalue())
    validate_tokenizer(result)
    return dict(status='TABLE3_SCORER_PRELABEL_ADMITTED', tokenizer=result, sources=pins,
                entry_sha256=sha(read(ENTRY / 'score_admission.py')),
                protocol=MODEL_PROTOCOL, delivery=DELIVERY, v4_sha256=V4)


def checked_receipt(pin):
    receipt = json.loads(read(RECEIPT_PATH, pin))
    need(receipt == dict(status='TABLE3_SCORER_PRELABEL_ADMITTED', tokenizer=receipt['tokenizer'],
                         sources=sources(), entry_sha256=sha(read(ENTRY / 'score_admission.py')),
                         protocol=MODEL_PROTOCOL, delivery=DELIVERY, v4_sha256=V4),
         'unbound A–J prelabel receipt')
    validate_tokenizer(receipt['tokenizer'])
    return receipt


def substitute(blob, old, new):
    need(blob.count(old) == 1, 'ambiguous route verifier adaptation')
    return blob.replace(old, new)


def adapt_routes(raw):
    need(sha(raw) == ROUTE_ORIGIN, 'route auditor source changed')
    for old, new in (
        (b'sys.path.insert(0,str(Path(__file__).resolve().parent))',
         b'sys.path.insert(0,str(ROUTE_IMPL))'),
        (b"        screen=read(ROOT/'scorer_dev_01/results/development_summary.json',a.screen)\n"
         b"        require(screen['status']=='DEVELOPMENT_SCREENING_ONLY' and screen['scope']=='development', 'dev screening')",
         b'        require(a.receipt==DELIVERY, \'wrong delivery\')\n        checked_receipt(a.screen)'),
        (b"out=ROOT/'strict_route_binding_01'", b'out=BOUND_ROUTES.parent'),
    ):
        raw = substitute(raw, old, new)
    compile(raw, 'route_validator_aj', 'exec', dont_inherit=True)
    return raw


def route_command():
    for name, pin in ROUTE_FILES.items():
        read(ROUTE_IMPL / name, pin)
    origin = ROOT / 'strict_binding_src_01/seal_admission_routes.py'
    ns = dict(globals(), __name__='route_validator_aj', __file__=str(ENTRY / 'score_admission.py'))
    exec(compile(adapt_routes(read(origin, ROUTE_ORIGIN)), str(origin), 'exec', dont_inherit=True), ns)
    ns['main']()


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and
         Path(__file__).resolve() == ENTRY / 'score_admission.py' and
         Path(sys.executable) == BASE / 'environment/runtime/bin/python', 'bound target runtime only')
    os.umask(0o077)
    if len(sys.argv) > 1 and sys.argv[1] in ('inventory', 'check', 'seal'):
        return route_command()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=('check-scorer', 'seal-scorer'))
    ap.add_argument('--checked')
    arg = ap.parse_args()
    need(not os.path.lexists(RECEIPT_PATH.parent), 'scorer admission already attempted')
    payload = encode(proof())
    pin = sha(payload)
    if arg.mode == 'seal-scorer':
        need(arg.checked == pin, 'run and verify check-scorer first')
        RECEIPT_PATH.parent.mkdir(mode=0o700)
        with RECEIPT_PATH.open('xb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    else:
        need(arg.checked is None, 'check is read-only')
    print(json.dumps(dict(mode=arg.mode, sha256=pin, proof=json.loads(payload)), sort_keys=True))


if __name__ == '__main__':
    main()
