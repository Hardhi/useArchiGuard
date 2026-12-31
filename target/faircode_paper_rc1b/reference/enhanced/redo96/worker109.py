"""Executed only by the isolated Python inside bubblewrap. Oracle stays outside."""
import ast
import hashlib
import io
import json
import resource
import sys
import typing


def worker():
    for variable, limit in [('CPU',4), ('AS',1024**3), ('FSIZE',65536), ('NOFILE',64), ('NPROC',0), ('CORE',0)]:
        resource.setrlimit(getattr(resource,'RLIMIT_'+variable), (limit, limit))
    packet = sys.stdin.buffer.read()
    data = json.loads(packet)
    seen = set()
    prev = {}
    edges = set()
    output = io.BytesIO()
    stream = io.TextIOWrapper(output, encoding='utf8', write_through=True)
    script = data['mode']=='stdin'
    sys.stdin = io.TextIOWrapper(io.BytesIO(data['input'].encode() if script else b''), encoding='utf8')
    real = sys.stdout
    sys.stdout = sys.stderr = stream
    scope = {'__name__': '__main__' if script else 'candidate'}
    if data['mode']=='solution':
        scope.update({key:getattr(typing,key) for key in ('List','Tuple','Dict','Set','Optional')})
    def trace(frame, event, arg):
        if frame.f_code.co_filename=='<candidate>':
            k=id(frame)
            if event=='line':
                n=frame.f_lineno
                seen.add(n)
                if k in prev:
                    edges.add((prev[k],n))
                    if len(edges)>1024:
                        raise RuntimeError('trace limit')
                prev[k]=n
            elif event in ('return','call','exception'):
                prev.pop(k,None)
        return trace
    status, actual = 'UNKNOWN', ''
    started = False
    try:
        unit = compile(data['code'], '<candidate>', 'exec')
        if script:
            sys.settrace(trace)
        exec(unit,scope,scope)
        if script:
            actual = output.getvalue().decode('utf8')
        else:
            name, args = data['input']
            function = getattr(scope['Solution'](),name) if data['mode']=='solution' else scope[name]
            values = ast.literal_eval(args)
            sys.settrace(trace)
            started = True
            value = function(*values)
            sys.settrace(None)
            actual = repr(value)
        status = 'RETURNED'
    except (ZeroDivisionError, IndexError, KeyError, TypeError, ValueError, AssertionError, AttributeError, NameError) as e:
        if (started or script) and seen and not isinstance(e, (UnicodeError, ImportError)):
            status, actual = 'EXCEPTION', type(e).__name__
    except BaseException:
        pass
    finally:
        sys.settrace(None)
    if len(actual)>4096:
        status, actual = 'UNKNOWN',''
    real.write(json.dumps(dict(packet_sha256=hashlib.sha256(packet).hexdigest(), status=status,
                               actual=actual, lines=sorted(seen), edges=sorted(edges))))
    real.flush()


if __name__ == '__main__' and sys.flags.isolated and sys.argv[0] == '/worker.py':
    worker()
