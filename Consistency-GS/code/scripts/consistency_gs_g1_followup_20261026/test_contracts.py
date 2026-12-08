import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from . import controller as ctl
from . import dependency as dep

SOURCE=Path(__file__).parent
OLD=SOURCE.parent/'consistency_gs_scale_20261025'

def function(path,name,cls=None):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes=tree.body if cls is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body
    node=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.dump(node,include_attributes=False)

class Scientific(unittest.TestCase):
    def test_optimizer_unchanged(self):
        self.assertEqual(function(SOURCE/'training.py','optimizer'),function(OLD/'training.py','optimizer'))
    def test_full_state_restore_unchanged(self):
        for name in ('state','restore','forward','data'):
            self.assertEqual(function(SOURCE/'training.py',name,'Trainer'),function(OLD/'training.py',name,'Trainer'))
    def test_only_input_mode_changed(self):
        old=(OLD/'training.py').read_text().replace("modes=['normal',row['augmentation']]", "modes=['normal','normal']")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'reference.py';p.write_text(old)
            self.assertEqual(function(SOURCE/'training.py','inputs','Trainer'),function(p,'inputs','Trainer'))
    def test_update_equations_identical(self):
        old=(OLD/'training.py').read_text().replace('return dict(**extra,repair_losses=repairs',"return dict(**extra,effective_modes=['normal','normal'],repair_losses=repairs")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'reference.py';p.write_text(old)
            self.assertEqual(function(SOURCE/'training.py','update','Trainer'),function(p,'update','Trainer'))
    def test_inference_unchanged(self):
        self.assertEqual(function(SOURCE/'inference.py','run'),function(OLD/'inference.py','run'))
    def test_native_reconstruction_unchanged(self):
        old=SOURCE.parent/'consistency_gs_scale_reconstruction_20261026'
        for filename,names in {'worker.py':['native_module','run'],'scene.py':['import_parent'],'evaluation.py':['evaluate']}.items():
            for name in names:self.assertEqual(function(SOURCE/'reconstruction'/filename,name),function(old/filename,name))
    def test_models_only_two_fresh_seeds(self):
        from .common import GROUPS
        self.assertEqual(GROUPS,{'G1_A':(0.,20261023),'G1_B':(0.,20261025)})
    def test_no_consistency_diagnostic(self):
        source=(SOURCE/'training.py').read_text()
        self.assertNotIn('native.weight=1.0',source)
        self.assertIn('repair_gradient_nonzero=True,consistency_gradient_zero=True',source)
    def test_full_manifest(self):
        from .build import stages
        with patch('scripts.consistency_gs_g1_followup_20261026.build.read',return_value={s:{} for s in ['kitchen','KITTI','treehill','Train']}):
            manifest=ctl.validate_manifest(stages())
        self.assertEqual(len(manifest['stages']),20)
        self.assertEqual(sum(s['name'].startswith('reconstruct_') for s in manifest['stages']),8)
        self.assertEqual(manifest['stages'][-1]['wall_seconds'],1740)
        for s in manifest['stages'][2:10]:self.assertEqual(s['requires'],['train_G1_A','train_G1_B'])
    def test_schedules_pair_all_rng_fields(self):
        from .contracts import schedule
        old=__import__('scripts.consistency_gs_scale_20261025.contracts',fromlist=['schedule'])
        pairs=[str(i) for i in range(48)]
        for seed in (20261023,20261025):self.assertEqual(schedule(pairs,seed),old.schedule(pairs,seed))

class Scheduling(unittest.TestCase):
    def submit(self,released=False):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);run=Path(tmp.name)
        (run/'control').mkdir();(run/'logs').mkdir()
        if released:(run/'release.json').write_text('{}')
        c=object.__new__(ctl.Controller);c.root=run;c.run=run;c.state=run/'control';c.protocol_hash='frozen';c.manifest_path=run/'planning/stages.json'
        c.manifest={'cap_gpu_seconds':259200}
        stage=dict(name='train_G1_A',gpu=True,command=['python','train'],wall_seconds=7200,ready='done.json',estimate_minutes=[20,110])
        rows=[]
        with patch.object(ctl.subprocess,'run',return_value=SimpleNamespace(stdout='123456\n',stderr='',returncode=0)):
            self.assertEqual(c.submit(stage,rows),'SUBMITTED')
        return rows[0]
    def test_initial_submit_held(self):
        row=self.submit();self.assertIn('--hold',row['sbatch_command']);self.assertTrue(row['held_for_predecessor'])
        self.assertIn('--gres=gpu:a800:1',row['sbatch_command']);self.assertIn('--exclude=gpu1-36',row['sbatch_command'])
    def test_resumed_submit_not_held(self):
        self.assertNotIn('--hold',self.submit(True)['sbatch_command'])
    def test_full_reservation(self):
        self.assertEqual(ctl.gpu_committed([dict(gpu=True,status='PENDING',wall_seconds=7200)]),7200)
    def test_failed_seconds_retained(self):
        self.assertEqual(ctl.gpu_committed([dict(gpu=True,status='FAILED',wall_seconds=7200,elapsed_seconds=31)]),31)
    def test_partial_predecessor_does_not_release(self):
        with patch.object(dep,'read',return_value={'status':'RUNNING','cases':{'0':'COMPLETE'}}):self.assertIsNone(dep.predecessor_evidence())
    def test_report_submitted_not_complete(self):
        with patch.object(dep,'read',return_value={'status':'REPORT_SUBMITTED'}):self.assertIsNone(dep.predecessor_evidence())
    def test_missing_release_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):dep.require_release(Path(d))
    def test_twenty_cases_required(self):
        with patch.object(dep,'read',return_value={'status':'COMPLETE','cases':{'0':'COMPLETE'}}):
            with self.assertRaises(AssertionError):dep.predecessor_evidence()
    def test_pairs_reject_wrong_camera(self):
        from .report import frame_delta
        with self.assertRaises(AssertionError):frame_delta({'a':{}},{'b':{}})
    def test_pairs_reject_wrong_gt(self):
        from .report import frame_delta
        with self.assertRaises(AssertionError):frame_delta({'a':{'GT_sha256':'x'}},{'a':{'GT_sha256':'y'}})

if __name__=='__main__':unittest.main()
