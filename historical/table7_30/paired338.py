"""After receipt only. The pairing key stays off the inference machine."""
from families import *
from collections import Counter,defaultdict
import math,random
def stats(rows,keys):
    groups=defaultdict(dict);metrics={}
    for k in keys:
        row=rows[k['pid']]
        assert row['pid']==k['pid']
        assert k['variant'] not in groups[k['cluster']]
        groups[k['cluster']][k['variant']]=row
    diffs={}
    for arm in ('direct','single','old','no_scope','first','full'):
        t=Counter();win=[];out=Counter();stage=Counter()
        for k in sorted(keys,key=lambda a:a['cluster']):
            if k['variant']!='fault':continue
            c=groups[k['cluster']]
            j=k['target'];fam=k['family']
            good,bad,neutral=[c[u]['scores'][arm] for u in ('base','fault','rename')]
            a,b,n=[z[j]['score'] for z in (good,bad,neutral)]
            y=int(a>b);win.append(y)
            t.update(pairs=1,wins=y,tie=int(a==b),reversed=int(a<b),rename_changed=int(a!=n),
                     rename_abs=abs(a-n),other_change=int(good[1-j]['score']!=bad[1-j]['score']),
                     other_abs=abs(good[1-j]['score']-bad[1-j]['score']),
                     repairs=int(bad[j]['first']!=b),delta=a-b)
            t[fam]+=y
            raw=c['fault']['scores']['direct'][j]['score']
            if arm=='direct':continue
            h=c['fault']['history']['full' if arm in ('first','no_scope') else arm]
            if arm=='first':h=h[:1]
            fail=[e for e in h if e['status']=='fail']
            if fail:
                assert all(e['refuted']==[j] for e in fail)
                stage.update(discovered=1,late_first=int(fail[0]['round']>1),shown=int(bad[j]['shown']>0),
                    has_control=int(bad[j]['paired']>0),decreased=int(raw>b),increased=int(raw<b),
                    unchanged=int(raw==b),initial10=int(raw==10),kept10=int(raw==10 and b==10))
        for r in rows.values():
            if arm=='direct':break
            h=r['history']['full' if arm in ('first','no_scope') else arm]
            if arm=='first':h=h[:1]
            out.update(a['status'] for a in h)
        metrics[arm]=dict(t,accuracy=t['wins']/len(win),actions=dict(out),fault_path=dict(stage))
        diffs[arm]=win
    contrasts=[]
    for other in ('old','no_scope'):
        d=[y-z for y,z in zip(diffs['full'],diffs[other],strict=True)]
        pos=d.count(1);neg=d.count(-1);m=pos+neg
        p=min(1.,2*sum(math.comb(m,i) for i in range(min(pos,neg)+1))/(2**m))
        rng=random.Random(42)
        boot=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
        contrasts.append(dict(right=other,extra_wins=pos,lost_wins=neg,delta=sum(d)/len(d),p=p,ci95=[boot[249],boot[9749]]))
    a,b=sorted(contrasts,key=lambda c:c['p'])
    a['holm']=min(1.,a['p']*2);b['holm']=max(a['holm'],b['p'])
    return dict(arms=metrics,tests=contrasts if len(groups)==30 else [],units=len(groups))
if __name__=='__main__':
    split,receipt=sys.argv[1:]
    assert __debug__ and split in ('dev','test')
    p=HERE/('g2_'+split);c=HERE/'corpus'
    assert sha(p/'receipt.json')==receipt and read(p/'receipt.json')['complete']==sha(p/'complete.json')
    info=read(p/'complete.json')
    assert not list(p.rglob('STOP*')) and all(sha(p/n)==h for n,h in info['files'].items())
    assert hashval(read(p/'protocol.json'))==info['protocol']==read(p/'receipt.json')['protocol']
    assert sha(c/'receipt.json')=='6b79c714513dfc9bc61e8128c0de95c70830b778c3c80a68709b50b62f3df297' and sha(c/'complete.json')==read(c/'receipt.json')['complete']
    assert sha(c/'private_pairs.json')==read(c/'complete.json')['files']['private_pairs.json']
    keys=[x for x in read(c/'private_pairs.json') if x['split']==split]
    pred=list(map(json.loads,(p/'predictions.jsonl').read_text().splitlines()))
    rows={x['pid']:x for x in pred}
    assert len(rows)==len(pred)==len(keys)==info['rows'] and set(rows)=={k['pid'] for k in keys}
    report=stats(rows,keys)
    report.update(split=split,receipt=receipt,cost=info['cost'],stat_code=sha(HERE/'paired338.py'))
    path=HERE/('paired_'+split+'_metrics.json')
    if path.exists():assert read(path)==report
    else:save(path,report)
    print(dump(report))
