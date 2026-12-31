import json,unittest
from pathlib import Path
from faircode import r98
from inference.ledger import read,sha
import run

class TestCandidate(unittest.TestCase):
    def test_machine_and_local_sources_agree(self):
        local={k.replace('\\','/'):v for k,v in run.project_files().items()}
        plans=read(Path('plans.json'))
        self.assertEqual(set(plans),{'development','tables','table3'})
        for name,n,logical in [('development',290,1760),('tables',1480,9838),('table3',3200,9308)]:
            doc=plans[name]['doc']
            self.assertEqual(plans[name]['p'],r98.dig(doc))
            self.assertEqual(doc['code'],local)
            self.assertEqual((doc['programs'],doc['logical']),(n,logical))
        self.assertEqual(r98.dig(read(Path('reference/r98/protocol.json'))),r98.PH)
    def test_enhanced_code(self):
        root=Path('reference/enhanced')
        pins=read(root/'review347.plan.json')['code']
        self.assertEqual(len(pins),47)
        for k,h in pins.items():self.assertEqual(sha(root/k),h,k)
    def test_source_syntax(self):
        for p in [Path('table8.py'),Path('run.py'),*Path('experiments').glob('*.py')]:
            compile(p.read_bytes(),str(p),'exec')
