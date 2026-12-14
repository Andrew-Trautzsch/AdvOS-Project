"""Exercise the actual controller's retry selection without Podman or inference."""
import argparse
import ast
import json
from pathlib import Path
import tempfile
import unittest

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);(self.root/'cells').mkdir()
        base=Path(__file__).resolve().parents[1]
        controller=base/'rq3/run_full.py'
        if not controller.exists():controller=base.parent/'scripts/run_full.py'
        source=ast.parse(controller.read_text())
        functions=[node for node in source.body if isinstance(node,ast.FunctionDef) and node.name in ('selected','execute_cell')]
        self.calls=[];self.env={'ROOT':self.root,'json':json,'args':argparse.Namespace(resume=True),
            'CONFIG':{'max_attempts_per_cell':2},'event':lambda *a,**k:None,
            'execute_attempt':lambda cell,cache,container,attempt:self.calls.append(attempt)}
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(controller),'exec'),self.env)
        self.cell={'cell_id':'gsm8k_small_full_c1'};self.logical=self.cell['cell_id']+'_on'

    def tearDown(self):self.temp.cleanup()

    def state(self,attempt,status):
        folder=self.root/'cells'/('full_'+self.logical+'_a'+str(attempt).zfill(2));folder.mkdir()
        path=folder/'run.json';path.write_text(json.dumps({'logical_id':self.logical,'attempt':attempt,'status':status}))
        return path

    def test_completed_cell_is_never_repeated(self):
        path=self.state(1,'complete');before=path.read_bytes()
        self.env['execute_cell'](self.cell,'on','owned-server')
        self.assertEqual(self.calls,[]);self.assertEqual(path.read_bytes(),before)

    def test_failed_attempt_is_preserved_and_next_attempt_has_a_new_identity(self):
        path=self.state(1,'failed');before=path.read_bytes()
        self.env['execute_cell'](self.cell,'on','owned-server')
        self.assertEqual(self.calls,[2]);self.assertEqual(path.read_bytes(),before)

    def test_third_attempt_is_refused(self):
        self.state(1,'failed');self.state(2,'failed')
        with self.assertRaises(AssertionError):self.env['execute_cell'](self.cell,'on','owned-server')
        self.assertEqual(self.calls,[])

    def test_unvalidated_incomplete_attempt_is_refused(self):
        self.state(1,'measuring')
        with self.assertRaises(AssertionError):self.env['execute_cell'](self.cell,'on','owned-server')
        self.assertEqual(self.calls,[])

    def test_duplicate_completed_attempts_are_rejected(self):
        self.state(1,'complete');self.state(2,'complete')
        with self.assertRaises(AssertionError):self.env['selected']()

if __name__=='__main__':unittest.main()
