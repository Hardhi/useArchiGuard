"""Offline regression fixtures; not benchmark answers or measurements."""
import json, tempfile, unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from faircode import r98, structure, controller as ctl, tables
from inference import ledger,hrsg
from reference.enhanced.natural339 import scope348

class Tokenizer:
    def encode(self,s,**kw):return list(s.encode())
    def decode(self,s,**kw):return bytes(s).decode()
    def apply_chat_template(self,p,**kw):return p[0]['content']+p[1]['content']
    def __call__(self,rows,**kw):
        return SimpleNamespace(input_ids=[SimpleNamespace(tolist=lambda:self.encode(rows[0]))])
tok=Tokenizer()
def case():
    def part(k,v):return f'--- Start of {k} ---\n{v}\n--- End of {k} ---'
    source='\n'.join(f'x = {i} + 1' for i in range(1,6))
    q='\n'.join([part('Question','Evaluate arithmetic'),part('Code',source),
           part('Evaluation Problems','\n'.join(f'{i}. Check {i}' for i in range(1,11)))])
    v=r98.ids(tok,q)
    tag=dict(index=7,source='fixture',prompt_sha256=r98.raw(q.encode()),encoded=r98.dig(v),input_tokens=len(v))
    ranges=[[i,i] for i in range(1,6)]
    row=dict(index=7,prompt=tag['prompt_sha256'],split='development',eight=[ranges]*10,
        five={k:[] if k=='NO_ROUTING' else ranges[:int(k[-1])] for k in tables.T5},
        six={k:[ranges[:3]]*10 for k in tables.T6})
    return tag,q,row

def reply(stage):
    if stage=='lead':return 'S01 | guess only | smallest input',False
    i=int(stage[-1]);nxt='STOP' if i==5 else 'S%02d'%(i+1)
    return f'A1 | boundary | {i} | {i+1} | divergence | {nxt}',False

class Tests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(len(hrsg.paths()),9)
        hrsg.rank.test()
        self.assertTrue(scope348.tests())
    def test_contract(self):
        self.assertEqual(r98.selftest(),12)
        self.assertTrue(structure.controls())
    def test_no_eligibility_leak(self):
        t,q,v=case()
        with self.assertRaises(AssertionError):
            tables.project(tok,t,q,v,None,None)
    def test_all_tables(self):
        t,q,v=case()
        prompts={}
        main=dict(index=7,prompt=v['prompt'],main=v.pop('eight'),paper_a=True)
        def ask(a,s,m,l):return reply(s)
        def emit(n,m,d):
            self.assertTrue(m.endswith(q))
            self.assertNotIn('guess only',m)
            self.assertNotIn('divergence',m)
            prompts[n]=m
        z=tables.project(tok,t,q,v,ask,emit)
        self.assertEqual(len(prompts),10)
        self.assertEqual(len(z),3)
        self.assertEqual(prompts['T5/NO_ROUTING'],q)
        self.assertIn('[5,5]',prompts['T5/HRSG_K5'])
        track=tables.project(tok,t,q,main,ask,emit)
        self.assertEqual(len(track['T3']['history']),5)
        self.assertNotEqual(prompts['T8/0'],q)
        self.assertNotEqual(prompts['T8/1'],prompts['T8/0'])
        self.assertEqual(list(prompts)[-3:],['T3','T8/0','T8/1'])
        main['paper_a']=False
        prompts.clear()
        tables.project(tok,t,q,main,ask,emit)
        self.assertEqual(list(prompts),['T3'])
    def test_reject(self):
        _,q,v=case()
        _,menu=ctl.body(q,v['eight'])
        for raw in ['A1 | boundary | 2 | 2 | x | STOP',
                    'A9 | boundary | a | b | x | STOP',
                    'A1 | boundary | a | b | x | S01','STOP\nextra']:
            self.assertIsNone(ctl.accept(menu,'S01',[],raw)[0])
        self.assertEqual(ctl.explore(q,v['eight'],lambda *_:('STOP',False),len)['stop'],'lead_abstain')
        self.assertEqual(ctl.explore(q,[[]]*10,None,len)['stop'],'no_anchor')
    def test_replay(self):
        import sys
        tag,q,v=case()
        row=dict(index=7,prompt=v['prompt'],main=v['eight'],paper_a=True)
        rows=[(tag,q,row)]
        spec=dict(programs=1,logical=3,max_calls=9,max_input=8192*9,max_output=8192,peak_limit=999)
        def mock(*args):
            return dict(ids=[128009],output_tokens=1,generated='',eos=True,elapsed=0.)
        fake=SimpleNamespace(manual_seed=lambda s:None,cuda=SimpleNamespace(max_memory_reserved=lambda:1))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,torch=fake), \
                patch.object(r98,'generate',mock),patch.object(r98,'draft',mock), \
                patch.object(tok,'decode',lambda y,**kw:'' if y==[128009] else bytes(y).decode()):
            d=Path(tmp)
            gen=ledger.replay(d,tok,rows,spec,object())
            self.assertEqual(gen['cost']['calls'],2)
            self.assertEqual(gen['cost']['cached'],2)
            self.assertEqual(gen,ledger.replay(d,tok,rows,spec))
            with self.assertRaises(FileExistsError):ledger.replay(d,tok,rows,spec,object())
            with (d/'events.jsonl').open('a') as f:f.write('{}\n')
            with self.assertRaises(AssertionError):ledger.replay(d,tok,rows,spec)
if __name__=='__main__':unittest.main()
