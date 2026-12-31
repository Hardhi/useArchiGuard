"""Closed public catalog, independent of model-generated checks."""
import ast
import hashlib
import json
import re

CV = 'Correctness Verification'
MODULES = set('sys math collections itertools functools heapq bisect statistics operator string re typing fractions decimal array copy dataclasses enum'.split())
BANNED = set('eval exec compile __import__ open globals locals vars dir getattr setattr delattr breakpoint help exit quit memoryview'.split())
SYS_OK = {'stdin', 'stdout', 'setrecursionlimit', 'maxsize', 'exit', 'version_info'}


def digest(x):
    return text_hash(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')))


def text_hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def strict(s):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError('duplicate key')
        return dict(pairs)
    return json.loads(s, object_pairs_hook=unique)


def safety(code, mode):
    try:
        tree = ast.parse(code)
        compile(tree, '<candidate>', 'exec')
    except (ValueError, SyntaxError, RecursionError):
        return 'SYNTAX'
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            roots = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module]
            if getattr(n, 'level', 0) or any(t not in MODULES for t in roots):
                return 'IMPORT'
            if any(a.name.startswith('_') or (a.asname and a.asname.startswith('__')) for a in n.names):
                return 'ALIAS'
            if isinstance(n, ast.ImportFrom) and n.module == 'sys' and any(a.name not in SYS_OK for a in n.names):
                return 'SYS'
            if isinstance(n, ast.Import) and any(a.name == 'sys' and a.asname for a in n.names):
                return 'SYS'
        if isinstance(n, ast.Name) and (n.id in BANNED or (n.id.startswith('__') and n.id != '__name__')):
            return 'NAME'
        if isinstance(n, ast.Attribute):
            if n.attr.startswith('_') or n.attr in {'open','system','popen','unlink','remove','rmtree','fileno','settrace','setprofile','modules','builtins','frame','gi_frame','f_globals','f_back','tb_frame'}:
                return 'ATTRIBUTE'
            if isinstance(n.value, ast.Name) and n.value.id == 'sys' and n.attr not in SYS_OK:
                return 'SYS'
        if isinstance(n, ast.Name) and n.id == 'input' and mode != 'stdin':
            return 'UNEXPECTED_INPUT'
    if mode == 'stdin':
        names = {getattr(n.func, 'id', getattr(n.func, 'attr', '')) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        if not names & {'input','read','readline','readlines'} or not names & {'print','write','writelines'}:
            return 'IO_INTERFACE'
    return None


def assertion(s):
    tree = ast.parse(s.strip())
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert) or tree.body[0].msg:
        raise ValueError('not a plain assertion')
    c = tree.body[0].test
    if not (isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.Eq)
            and isinstance(c.left, ast.Call) and isinstance(c.left.func, ast.Name)
            and not c.left.func.id.startswith('_') and not c.left.keywords):
        raise ValueError('unsupported assertion')
    args = [ast.literal_eval(a) for a in c.left.args]
    return [c.left.func.id, repr(args)], repr(ast.literal_eval(c.comparators[0]))


def integer_contract(question):
    m = re.search(r'(?ims)^output[ :\t]*\r?\n(.+?)(?=^examples?\s*$|^samples?\s*$|^input\s*$|\Z)', question)
    if not m or re.search(r'(?i)\binteractive\b', question):
        return False
    spec = ' '.join(m[1].lower().split())
    return bool(re.search(r'\b(?:one|a single|the single) integer\b', spec) and
                not re.search(r'\b(?:any|several|multiple|arbitrary|precision|tolerance|approximate|either)\b', spec))


def public_examples(question):
    """Conservative paired examples, never harvest new tests from statement text."""
    pairs={}
    phase='spec'
    inputs=[];outputs=[]
    for original in question.splitlines()+['Note']:
        marker=original.strip().casefold().rstrip(':').strip()
        if phase=='spec':
            if marker in ('example','examples','sample','samples'):
                phase='waiting'
            continue
        if marker in ('input','output','note','notes','explanation'):
            if phase=='output':
                key=tuple(trim_empty(inputs))
                value=tuple(' '.join(outputs).split())
                if not key or not value or pairs.setdefault(key,value)!=value:
                    return {}
                inputs=[];outputs=[]
            if marker=='input':
                if phase not in ('waiting','output'):
                    return {}
                phase='input'
            elif marker=='output':
                if phase!='input':
                    return {}
                phase='output'
            else:
                if phase=='input':
                    return {}
                break
        elif phase=='input':
            inputs.append(original)
        elif phase=='output':
            outputs.append(original)
        elif original.strip():
            return {}
    return pairs


def trim_empty(lines):
    lo,hi=0,len(lines)
    while lo<hi and not lines[lo].strip():
        lo+=1
    while hi>lo and not lines[hi-1].strip():
        hi-=1
    return lines[lo:hi]


def interface_matches(tree,name,args):
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name]
    if len(functions)!=1 or functions[0].decorator_list:
        return False
    a=functions[0].args
    count=len(ast.literal_eval(args))
    capacity=len(a.args)+len(a.posonlyargs)
    return (capacity-len(a.defaults)<=count and (a.vararg is not None or count<=capacity)
            and all(value is not None for value in a.kw_defaults))


def catalog(row):
    p = row['public_test']
    if row['language'] != 'python' or not any(i['dimension'] == CV for i in row['items']):
        return [], 'OUT_OF_SCOPE'
    if not isinstance(p, dict) or type(p.get('is_assert')) is not bool or not isinstance(p.get('input'),list) or not p['input']:
        return [], 'NO_STRUCTURED_TEST'
    mode = 'assert' if p['is_assert'] else 'stdin'
    err = safety(row['code'], mode)
    if err:
        return [], err
    if mode == 'stdin':
        if not isinstance(p.get('output'), list) or len(p['output']) != len(p['input']):
            return [], 'UNPAIRED'
        if not integer_contract(row['question']):
            return [], 'UNRESOLVED_OUTPUT_CONTRACT'
    elif p.get('output') not in (None, []):
        return [], 'AMBIGUOUS_ASSERT'
    examples=public_examples(row['question']) if mode=='stdin' else None
    tree=ast.parse(row['code']) if mode=='assert' else None
    tests, seen = [], {}
    for idx, value in enumerate(p['input']):
        if not isinstance(value, str) or not value.strip() or len(value)>4096:
            return [], 'UNSUPPORTED_INPUT'
        if mode == 'assert':
            try:
                inp, expected = assertion(value)
                if not interface_matches(tree,*inp):
                    return [], 'UNBOUND_ASSERT_INTERFACE'
            except (SyntaxError, TypeError, ValueError, RecursionError):
                return [], 'UNSUPPORTED_ASSERT'
        else:
            expected = p['output'][idx]
            if not isinstance(expected,str) or not expected.strip() or len(expected)>4096 or not all(
                    re.fullmatch(r'[+-]?[0-9]{1,80}', t) for t in expected.split()):
                return [], 'UNSUPPORTED_OUTPUT'
            inp = value if value.endswith('\n') else value+'\n'
            if (chr(13) in value or tuple(expected.split())!=examples.get(tuple(value.splitlines()))):
                return [], 'UNBOUND_STATEMENT_EXAMPLE'
        key = digest(inp)
        if key in seen:
            if seen[key] != expected:
                return [], 'CONFLICTING_ORACLE'
            continue
        seen[key] = expected
        ref = digest([row['case_id'], row['fact_package_sha256'], p, idx])
        tests.append(dict(test_ref=ref, mode=mode, index=idx, input=inp, expected=expected))
    return tests, 'ELIGIBLE'
