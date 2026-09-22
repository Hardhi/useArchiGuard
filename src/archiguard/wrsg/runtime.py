"""
Clean public runtime augmentation for ArchiGuard WRSG.

The selected implementation is derived from the recovered historical
runtime behavior. Historical runtime features remain 20-D. V76 preprocessing
pads the runtime node to the frozen 25-D model input contract.
"""

from __future__ import annotations

import ast

import csv

import hashlib

import json

import math

import os

import re

import shutil

import subprocess

import sys

import tempfile

import time

from collections import Counter, defaultdict

from pathlib import Path

from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import torch

RUN_VERSION = 'step5c_v4d_safe_multilang_runtime_expansion'

MAX_TESTS_PER_SAMPLE = int(os.environ.get('MAX_TESTS_PER_SAMPLE', '10'))

EXEC_TIMEOUT_SEC = float(os.environ.get('EXEC_TIMEOUT_SEC', '2.0'))

COMPILE_TIMEOUT_SEC = float(os.environ.get('COMPILE_TIMEOUT_SEC', '8.0'))

MAX_CODE_CHARS = int(os.environ.get('MAX_CODE_CHARS', '60000'))

MAX_STDIN_CHARS = int(os.environ.get('MAX_STDIN_CHARS', '20000'))

MAX_STDOUT_CHARS = int(os.environ.get('MAX_STDOUT_CHARS', '20000'))

MAX_STDERR_CHARS = int(os.environ.get('MAX_STDERR_CHARS', '12000'))

PUBLIC_PASS_IS_WEAK_ONLY = True

PYTHON2_UNSUPPORTED_IS_NO_PATCH = os.environ.get('PYTHON2_UNSUPPORTED_IS_NO_PATCH', 'true').lower() in {'1', 'true', 'yes', 'y'}

UNSUPPORTED_TOOLCHAIN_IS_NO_PATCH = os.environ.get('UNSUPPORTED_TOOLCHAIN_IS_NO_PATCH', 'true').lower() in {'1', 'true', 'yes', 'y'}

STRIP_JAVA_PACKAGE = os.environ.get('STRIP_JAVA_PACKAGE', 'false').lower() in {'1', 'true', 'yes', 'y'}

COMPACT_GRAPH_METADATA = os.environ.get('COMPACT_GRAPH_METADATA', 'true').lower() in {'1', 'true', 'yes', 'y'}

RUNTIME_FEATURE_DIM = 20

RUNTIME_PATCH_VERSION = 4.4

def now() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')

def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode('utf-8', errors='ignore')).hexdigest()

def normalize_output(s: str) -> str:
    lines = str(s).replace('\r\n', '\n').replace('\r', '\n').split('\n')
    lines = [x.rstrip() for x in lines]
    while lines and lines[-1] == '':
        lines.pop()
    return '\n'.join(lines).strip()

def get_meta(g: Dict[str, Any]) -> Dict[str, Any]:
    md = g.get('metadata', g.get('meta', {}))
    return md if isinstance(md, dict) else {}

def ensure_meta(g: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(g.get('metadata'), dict):
        if isinstance(g.get('meta'), dict):
            g['metadata'] = dict(g['meta'])
        else:
            g['metadata'] = {}
    return g['metadata']

def detect_language(code: str, manifest_language: str='') -> str:
    """Detect executable language safely.

    CodeContests raw manifests use numeric language ids. In v4B, Java code
    with language id "4" was accidentally treated as Python because it contains
    "import java..."; this produced many Python syntax_error patches and can
    poison training. v4C explicitly handles Java and only returns Python when
    the code actually looks Python-like.
    """
    ml = str(manifest_language or '').strip().lower()
    c = code[:4000]
    cl = c.lower()
    java_markers = 'import java' in cl or 'public class ' in cl or 'public static void main' in cl or (re.search('\\bclass\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\{', c) is not None and 'System.out' in c)
    cpp_markers = '#include' in c or 'int main' in c or 'using namespace' in c or ('std::' in c)
    py_markers = 'def ' in c or 'input(' in c or 'print(' in c or ('sys.stdin' in c) or (re.search('^\\s*import\\s+(sys|math|collections|heapq|bisect|itertools)', c, re.M) is not None)
    if ml in {'java', 'javac', '4'}:
        return 'java' if not cpp_markers else 'cpp'
    if ml in {'cpp', 'c++', 'cxx', 'gnu++17', '2'}:
        if py_markers and (not cpp_markers) and (not java_markers):
            return 'python'
        if java_markers and (not cpp_markers):
            return 'java'
        return 'cpp'
    if ml in {'python', 'py', 'python3', '3'}:
        if cpp_markers:
            return 'cpp'
        if java_markers:
            return 'java'
        return 'python'
    if cpp_markers:
        return 'cpp'
    if java_markers:
        return 'java'
    if py_markers:
        return 'python'
    return 'unknown'

def run_subprocess(cmd: List[str], stdin: str, timeout: float, cwd: Optional[str]=None) -> Dict[str, Any]:
    start = time.time()
    try:
        p = subprocess.run(cmd, input=stdin[:MAX_STDIN_CHARS], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', timeout=timeout, cwd=cwd, env={'PATH': os.environ.get('PATH', ''), 'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1'})
        return {'ok': p.returncode == 0, 'status': 'ok' if p.returncode == 0 else 'runtime_error', 'returncode': p.returncode, 'stdout': p.stdout[:MAX_STDOUT_CHARS], 'stderr': p.stderr[:MAX_STDERR_CHARS], 'timeout': False, 'elapsed_sec': time.time() - start}
    except subprocess.TimeoutExpired as e:
        return {'ok': False, 'status': 'timeout', 'returncode': -999, 'stdout': (e.stdout or '')[:MAX_STDOUT_CHARS] if isinstance(e.stdout, str) else '', 'stderr': (e.stderr or '')[:MAX_STDERR_CHARS] if isinstance(e.stderr, str) else '', 'timeout': True, 'elapsed_sec': time.time() - start}
    except Exception as e:
        return {'ok': False, 'status': 'exec_exception', 'returncode': -998, 'stdout': '', 'stderr': repr(e)[:MAX_STDERR_CHARS], 'timeout': False, 'elapsed_sec': time.time() - start}

def looks_like_python2(code: str) -> bool:
    """Detect common Python2 constructs that Python3 cannot parse safely."""
    c = code[:4000]
    if re.search('\\braw_input\\s*\\(', c):
        return True
    if re.search('\\bxrange\\s*\\(', c):
        return True
    if re.search('^\\s*print\\s+[^(\\n].*$', c, re.M):
        return True
    if re.search('except\\s+\\w+\\s*,\\s*\\w+\\s*:', c):
        return True
    return False

def syntax_ok_python(code: str) -> Tuple[bool, str]:
    try:
        ast.parse(code)
        return (True, '')
    except Exception as e:
        return (False, f'{e.__class__.__name__}: {e}')

def execute_python(code: str, tests: List[Dict[str, str]]) -> Dict[str, Any]:
    (ok, err) = syntax_ok_python(code)
    if not ok:
        status = 'python2_unsupported' if PYTHON2_UNSUPPORTED_IS_NO_PATCH and looks_like_python2(code) else 'syntax_error'
        return {'backend': 'python', 'compile_status': status, 'compile_ok': False, 'compile_stderr_hash': sha1_text(err)[:12], 'case_results': []}
    with tempfile.TemporaryDirectory(prefix='wrsg_py_') as td:
        script = Path(td) / 'main.py'
        script.write_text(code, encoding='utf-8', errors='ignore')
        cases = []
        for (i, tc) in enumerate(tests[:MAX_TESTS_PER_SAMPLE]):
            res = run_subprocess([sys.executable, str(script)], str(tc.get('input', '')), EXEC_TIMEOUT_SEC, cwd=td)
            exp = normalize_output(str(tc.get('output', '')))
            got = normalize_output(res.get('stdout', ''))
            cases.append(case_result_from_exec(i, res, got, exp))
        return {'backend': 'python', 'compile_status': 'ok', 'compile_ok': True, 'compile_stderr_hash': '', 'case_results': cases}

def gxx_path() -> Optional[str]:
    return shutil.which('g++') or shutil.which('clang++')

def execute_cpp(code: str, tests: List[Dict[str, str]]) -> Dict[str, Any]:
    compiler = gxx_path()
    if not compiler:
        return {'backend': 'cpp', 'compile_status': 'compiler_missing', 'compile_ok': False, 'compile_stderr_hash': sha1_text('compiler_missing')[:12], 'case_results': []}
    with tempfile.TemporaryDirectory(prefix='wrsg_cpp_') as td:
        src = Path(td) / 'main.cpp'
        exe = Path(td) / 'main'
        src.write_text(code, encoding='utf-8', errors='ignore')
        start = time.time()
        try:
            cp = subprocess.run([compiler, '-std=c++17', '-O2', '-pipe', '-DONLINE_JUDGE', str(src), '-o', str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', timeout=COMPILE_TIMEOUT_SEC, cwd=td)
            compile_elapsed = time.time() - start
            if cp.returncode != 0:
                return {'backend': 'cpp', 'compile_status': 'compile_error', 'compile_ok': False, 'compile_returncode': cp.returncode, 'compile_elapsed_sec': compile_elapsed, 'compile_stderr_hash': sha1_text(cp.stderr[:MAX_STDERR_CHARS])[:12], 'case_results': []}
        except subprocess.TimeoutExpired as e:
            return {'backend': 'cpp', 'compile_status': 'compile_timeout', 'compile_ok': False, 'compile_returncode': -999, 'compile_elapsed_sec': time.time() - start, 'compile_stderr_hash': sha1_text('compile_timeout')[:12], 'case_results': []}
        except Exception as e:
            return {'backend': 'cpp', 'compile_status': 'compile_exception', 'compile_ok': False, 'compile_returncode': -998, 'compile_elapsed_sec': time.time() - start, 'compile_stderr_hash': sha1_text(repr(e))[:12], 'case_results': []}
        cases = []
        for (i, tc) in enumerate(tests[:MAX_TESTS_PER_SAMPLE]):
            res = run_subprocess([str(exe)], str(tc.get('input', '')), EXEC_TIMEOUT_SEC, cwd=td)
            exp = normalize_output(str(tc.get('output', '')))
            got = normalize_output(res.get('stdout', ''))
            cases.append(case_result_from_exec(i, res, got, exp))
        return {'backend': 'cpp', 'compile_status': 'ok', 'compile_ok': True, 'compile_returncode': 0, 'compile_elapsed_sec': compile_elapsed, 'compile_stderr_hash': '', 'case_results': cases}

def case_result_from_exec(i: int, res: Dict[str, Any], got: str, exp: str) -> Dict[str, Any]:
    passed = bool(res.get('ok')) and got == exp
    status = res.get('status', 'unknown')
    if bool(res.get('ok')) and got != exp:
        status = 'output_mismatch'
    return {'idx': i, 'status': status, 'returncode': res.get('returncode'), 'timeout': bool(res.get('timeout')), 'elapsed_sec': float(res.get('elapsed_sec', 0.0)), 'pass': passed, 'stdout_hash': sha1_text(got)[:12], 'expected_hash': sha1_text(exp)[:12], 'stderr_hash': sha1_text(str(res.get('stderr', '')))[:12], 'stdout_preview': got[:160], 'expected_preview': exp[:160]}

def javac_path() -> Optional[str]:
    return shutil.which('javac')

def java_path() -> Optional[str]:
    return shutil.which('java')

def parse_java_main_class(code: str) -> Tuple[str, str]:
    """Return (package_name, main_class_name)."""
    package = ''
    m_pkg = re.search('^\\s*package\\s+([A-Za-z_][A-Za-z0-9_.]*)\\s*;', code, re.M)
    if m_pkg:
        package = m_pkg.group(1)
    m = re.search('\\bpublic\\s+class\\s+([A-Za-z_][A-Za-z0-9_]*)', code)
    if not m:
        candidates = re.findall('\\bclass\\s+([A-Za-z_][A-Za-z0-9_]*)[^{]*\\{', code)
        cls = candidates[0] if candidates else 'Main'
    else:
        cls = m.group(1)
    return (package, cls)

def execute_java(code: str, tests: List[Dict[str, str]]) -> Dict[str, Any]:
    javac = javac_path()
    java = java_path()
    if not javac or not java:
        return {'backend': 'java', 'compile_status': 'java_compiler_missing', 'compile_ok': False, 'compile_stderr_hash': sha1_text('java_compiler_missing')[:12], 'case_results': []}
    (package, cls) = parse_java_main_class(code)
    if STRIP_JAVA_PACKAGE and package:
        code = re.sub('^\\s*package\\s+[A-Za-z_][A-Za-z0-9_.]*\\s*;\\s*', '', code, count=1, flags=re.M)
        package = ''
    full_cls = f'{package}.{cls}' if package else cls
    with tempfile.TemporaryDirectory(prefix='wrsg_java_') as td:
        src_dir = Path(td)
        src = src_dir / f'{cls}.java'
        src.write_text(code, encoding='utf-8', errors='ignore')
        start = time.time()
        try:
            cp = subprocess.run([javac, '-encoding', 'UTF-8', '-d', td, str(src)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', timeout=COMPILE_TIMEOUT_SEC, cwd=td)
            compile_elapsed = time.time() - start
            if cp.returncode != 0:
                return {'backend': 'java', 'compile_status': 'compile_error', 'compile_ok': False, 'compile_returncode': cp.returncode, 'compile_elapsed_sec': compile_elapsed, 'compile_stderr_hash': sha1_text(cp.stderr[:MAX_STDERR_CHARS])[:12], 'case_results': []}
        except subprocess.TimeoutExpired:
            return {'backend': 'java', 'compile_status': 'compile_timeout', 'compile_ok': False, 'compile_returncode': -999, 'compile_elapsed_sec': time.time() - start, 'compile_stderr_hash': sha1_text('compile_timeout')[:12], 'case_results': []}
        except Exception as e:
            return {'backend': 'java', 'compile_status': 'compile_exception', 'compile_ok': False, 'compile_returncode': -998, 'compile_elapsed_sec': time.time() - start, 'compile_stderr_hash': sha1_text(repr(e))[:12], 'case_results': []}
        cases = []
        for (i, tc) in enumerate(tests[:MAX_TESTS_PER_SAMPLE]):
            res = run_subprocess([java, '-cp', td, full_cls], str(tc.get('input', '')), EXEC_TIMEOUT_SEC, cwd=td)
            exp = normalize_output(str(tc.get('output', '')))
            got = normalize_output(res.get('stdout', ''))
            cases.append(case_result_from_exec(i, res, got, exp))
        return {'backend': 'java', 'compile_status': 'ok', 'compile_ok': True, 'compile_returncode': 0, 'compile_elapsed_sec': compile_elapsed, 'case_results': cases}

def execute_candidate(code: str, language: str, tests: List[Dict[str, str]]) -> Dict[str, Any]:
    if not code:
        return {'backend': 'none', 'compile_status': 'missing_code', 'compile_ok': False, 'case_results': []}
    if len(code) > MAX_CODE_CHARS:
        return {'backend': language, 'compile_status': 'code_too_large', 'compile_ok': False, 'case_results': []}
    if not tests:
        return {'backend': language, 'compile_status': 'missing_tests', 'compile_ok': False, 'case_results': []}
    lang = detect_language(code, language)
    if lang == 'python':
        return execute_python(code, tests)
    if lang == 'cpp':
        return execute_cpp(code, tests)
    if lang == 'java':
        return execute_java(code, tests)
    return {'backend': 'unknown', 'compile_status': 'unknown_language', 'compile_ok': False, 'case_results': []}

def summarize_execution(exec_result: Dict[str, Any], num_tests_available: int) -> Dict[str, Any]:
    cases = exec_result.get('case_results', [])
    nrun = len(cases)
    npass = sum((1 for c in cases if c.get('pass')))
    statuses = Counter((str(c.get('status', '')) for c in cases))
    first_fail = next((c for c in cases if not c.get('pass')), None)
    compile_status = str(exec_result.get('compile_status', 'unknown'))
    compile_ok = bool(exec_result.get('compile_ok'))
    unsupported_or_missing = compile_status in {'compiler_missing', 'java_compiler_missing', 'unknown_language', 'python2_unsupported', 'missing_code', 'missing_tests'}
    if not UNSUPPORTED_TOOLCHAIN_IS_NO_PATCH and compile_status in {'compiler_missing', 'java_compiler_missing'}:
        unsupported_or_missing = False
    too_large = compile_status == 'code_too_large'
    compile_error = compile_status in {'syntax_error', 'compile_error', 'compile_timeout', 'compile_exception'}
    runtime_error = statuses.get('runtime_error', 0) > 0 or statuses.get('exec_exception', 0) > 0
    timeout = statuses.get('timeout', 0) > 0
    output_mismatch = statuses.get('output_mismatch', 0) > 0
    all_pass = nrun > 0 and npass == nrun
    if unsupported_or_missing or too_large:
        evidence_class = 'no_patch'
        evidence_weight = 0.0
    elif compile_error:
        evidence_class = 'trusted_strong_negative'
        evidence_weight = 1.0
    elif runtime_error or timeout:
        evidence_class = 'trusted_strong_negative'
        evidence_weight = 0.95
    elif output_mismatch or (nrun > 0 and npass < nrun):
        evidence_class = 'trusted_strong_negative'
        evidence_weight = 0.85
    elif all_pass:
        evidence_class = 'trusted_weak_public_pass'
        evidence_weight = 0.25
    else:
        evidence_class = 'no_patch'
        evidence_weight = 0.0
    return {'present': int(bool(exec_result.get('backend')) and exec_result.get('backend') != 'none' and (not unsupported_or_missing)), 'source': RUN_VERSION, 'version': RUNTIME_PATCH_VERSION, 'backend': str(exec_result.get('backend', '')), 'evidence_class': evidence_class, 'evidence_weight': evidence_weight, 'compile_status': compile_status, 'compile_ok': int(compile_ok), 'compile_error': int(compile_error), 'runtime_error': int(runtime_error), 'timeout': int(timeout), 'output_mismatch': int(output_mismatch), 'candidate_pass_rate': float(npass / max(1, nrun)), 'num_tests_run': int(nrun), 'num_tests_available': int(num_tests_available), 'num_tests_pass': int(npass), 'num_tests_fail': int(nrun - npass), 'first_failed_test_type': str(first_fail.get('status', '')) if first_fail else '', 'first_failed_test_idx': int(first_fail.get('idx', -1)) if first_fail else -1, 'public_pass_is_weak_only': PUBLIC_PASS_IS_WEAK_ONLY, 'reference_code_available': 0, 'differential_fail': 0, 'case_result_hash': sha1_text(json.dumps([{key: value for key, value in item.items() if key != 'elapsed_sec'} for item in exec_result.get('case_results', [])], sort_keys=True, ensure_ascii=False))[:16]}

def runtime_feature_vector(patch: Dict[str, Any]) -> torch.Tensor:
    nrun = max(0.0, float(patch.get('num_tests_run', 0)))
    navail = max(0.0, float(patch.get('num_tests_available', 0)))
    pass_rate = max(0.0, min(1.0, float(patch.get('candidate_pass_rate', 0.0))))
    first_idx = float(patch.get('first_failed_test_idx', -1))
    first_idx_norm = 0.0 if first_idx < 0 else first_idx / max(1.0, nrun)
    backend = str(patch.get('backend', ''))
    compile_status = str(patch.get('compile_status', ''))
    evidence = str(patch.get('evidence_class', ''))
    vec = [float(patch.get('present', 0)), float(patch.get('evidence_weight', 0.0)), float(evidence == 'trusted_strong_negative'), float(evidence == 'trusted_weak_public_pass'), float(patch.get('compile_ok', 0)), float(patch.get('compile_error', 0)), float(patch.get('runtime_error', 0)), float(patch.get('timeout', 0)), float(patch.get('output_mismatch', 0)), pass_rate, 1.0 - pass_rate, min(1.0, nrun / max(1.0, MAX_TESTS_PER_SAMPLE)), min(1.0, navail / max(1.0, MAX_TESTS_PER_SAMPLE)), first_idx_norm, float(backend == 'python'), float(backend == 'cpp'), float(backend == 'java'), float(compile_status in {'compiler_missing', 'java_compiler_missing', 'python2_unsupported', 'unknown_language'}), float(patch.get('differential_fail', 0)), RUNTIME_PATCH_VERSION / 10.0]
    return torch.tensor([vec[:RUNTIME_FEATURE_DIM]], dtype=torch.float32)

def compact_patch_for_graph(patch: Dict[str, Any]) -> Dict[str, Any]:
    keys = ['present', 'source', 'version', 'backend', 'evidence_class', 'evidence_weight', 'compile_status', 'compile_ok', 'compile_error', 'runtime_error', 'timeout', 'output_mismatch', 'candidate_pass_rate', 'num_tests_run', 'num_tests_available', 'num_tests_pass', 'num_tests_fail', 'first_failed_test_type', 'first_failed_test_idx', 'public_pass_is_weak_only', 'reference_code_available', 'differential_fail', 'case_result_hash']
    return {k: patch.get(k) for k in keys}

def patch_graph(g: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    md = ensure_meta(g)
    md['step5d_runtime_patch'] = compact_patch_for_graph(patch) if COMPACT_GRAPH_METADATA else dict(patch)
    md['step5c_v4b_runtime_manifest_expansion'] = {'applied': True, 'source': RUN_VERSION, 'time': now(), 'no_label_used': True, 'candidate_role_failure_type_not_used': True, 'public_pass_is_weak_only': PUBLIC_PASS_IS_WEAK_ONLY, 'manifest_exact_match_only': True}
    nf = g.get('node_features', {})
    if not isinstance(nf, dict):
        nf = {}
        g['node_features'] = nf
    nf['runtime_patch'] = runtime_feature_vector(patch)
    ei = g.get('edge_index', {})
    if not isinstance(ei, dict):
        ei = {}
        g['edge_index'] = ei
    cand_n = 0
    test_n = 0
    try:
        t = nf.get('candidate_code')
        cand_n = int(t.shape[0]) if torch.is_tensor(t) else len(t) if t is not None else 0
    except Exception:
        cand_n = 0
    try:
        t = nf.get('test')
        test_n = int(t.shape[0]) if torch.is_tensor(t) else len(t) if t is not None else 0
    except Exception:
        test_n = 0
    if cand_n > 0:
        ei['runtime_patch', 'observes', 'candidate_code'] = torch.tensor([[0], [0]], dtype=torch.long)
        ei['candidate_code', 'has_runtime', 'runtime_patch'] = torch.tensor([[0], [0]], dtype=torch.long)
    if test_n > 0:
        src = torch.zeros((test_n,), dtype=torch.long)
        dst = torch.arange(test_n, dtype=torch.long)
        ei['runtime_patch', 'runs_on', 'test'] = torch.stack([src, dst], dim=0)
        ei['test', 'has_runtime_result', 'runtime_patch'] = torch.stack([dst, src], dim=0)
    return g


def build_runtime_patch(
    candidate_code,
    language,
    tests,
):
    """Execute candidate code and return the historical patch schema."""

    if candidate_code is None:
        candidate_code = ""

    if not isinstance(tests, list):
        tests = []

    execution = execute_candidate(
        str(candidate_code),
        str(language or ""),
        tests,
    )

    return summarize_execution(
        execution,
        len(tests),
    )


def apply_runtime_patch(graph, patch):
    """Apply a runtime patch using the historical graph augmentation logic."""

    return patch_graph(graph, patch)
