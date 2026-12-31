"""Runtime bindings and metadata for the released A–J scorer."""
from functools import lru_cache
from importlib import metadata
from pathlib import Path
import sys
from types import ModuleType

from bound import BASE, ROOT, binding, read, require, strict


ENTRY = ROOT/'table3_admission_src_01'
REF = ROOT/'table3_scorer_src_01'
MODEL = BASE/'model/Meta-Llama-3-8B-Instruct'
ADMISSION_SHA = '7a770931b1129591db27d1cb199d1b6113a4f57d07bd224a6f620e35e50e04f3'
RECEIPT = '46d01aec40254b437df50463737488ea2d201c87f996315b5a6a8e740dc692ba'
CF_METADATA = dict(source='NOT_AVAILABLE', subset='NOT_AVAILABLE', difficulty='NOT_AVAILABLE')
PROJECTION_SHA = '8994e5e27b374cd1d7aa5384f21b34cce0fc2f5c4c2dd3134564e2ba49b26463'


@lru_cache(maxsize=1)
def admission():
    path = ENTRY/'score_admission.py'
    require(path.resolve() == path, 'admission path alias')
    ns = {'__name__': '_table3_admission', '__file__': str(path)}
    exec(compile(read(path, ADMISSION_SHA), str(path), 'exec', dont_inherit=True), ns)
    return ns['checked_receipt'](RECEIPT)


def selection(receipt):
    require(sys.flags.isolated and sys.dont_write_bytecode and
            Path(sys.executable) == BASE/'environment/runtime/bin/python', 'bound runtime required')
    a = admission()
    pins = binding()
    require(pins['validator'] == ADMISSION_SHA and pins['screen'] == RECEIPT and
            pins['receipt'] == receipt == a['delivery'], 'wrong A–J admission')
    # 'upgrade' refers to the retired JSON candidate; always false in this generation.
    return False, RECEIPT


@lru_cache(maxsize=2)
def scorer_module(name):
    require(name in ('table3_scorer','project_metadata'), 'wrong scorer module')
    pins = admission()['sources']
    path = REF/(name+'.py')
    if name == 'project_metadata':
        scorer_module('table3_scorer')
    require(path.resolve() == path and name not in sys.modules, 'ambiguous scorer import')
    mod = ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    try:
        exec(compile(read(path,pins[path.name]),str(path),'exec',dont_inherit=True),mod.__dict__)
    except Exception:
        del sys.modules[name]
        raise
    return mod


@lru_cache(maxsize=1)
def projection():
    return scorer_module('project_metadata').load_projection(
        read(REF/'source_metadata.json',PROJECTION_SHA), PROJECTION_SHA)


def main_row(row):
    return scorer_module('project_metadata').bind_row(row, projection())


def counterfactual_row(row):
    require(not set(row)&set(CF_METADATA), 'counterfactual metadata unexpectedly populated')
    return {**row, **CF_METADATA}


def scorer_protocol():
    return scorer_module('table3_scorer').Protocol(REF)


def tokenizer(protocol):
    scorer = scorer_module('table3_scorer')
    a = admission()['tokenizer']
    require({p:metadata.version(p) for p in a['versions']} == a['versions'],
            'runtime differs from A–J tokenizer receipt')
    scorer.verify_token_assets(MODEL)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,
                                       trust_remote_code=False,use_fast=True)
    config = strict((MODEL/'tokenizer_config.json').read_bytes())
    require(tok.is_fast and tok.chat_template==config['chat_template'] and
            scorer.sha(tok.chat_template.encode('utf8'))==a['chat_template_sha256'], 'chat template drift')
    tok.padding_side, tok.clean_up_tokenization_spaces = 'left', False
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    protocol.bind_tokenizer(tok)
    return tok
