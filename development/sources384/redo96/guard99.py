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
