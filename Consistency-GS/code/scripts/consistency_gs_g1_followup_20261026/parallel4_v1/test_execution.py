import ast,copy,unittest,os
from pathlib import Path
from . import controller as c

class ExecutionTests(unittest.TestCase):
    def row(self,count=2,status='RUNNING',elapsed=60):
        return dict(gpu=True,gpu_count=count,status=status,wall_seconds=7200,elapsed_seconds=elapsed)
    def test_two_training_allocations(self):
        self.assertTrue(c.can_allocate(dict(gpu=True,gpu_count=2),[self.row()]))
        self.assertFalse(c.can_allocate(dict(gpu=True,gpu_count=2),[self.row(),self.row()]))
    def test_four_single_lanes(self):
        self.assertTrue(c.can_allocate(dict(gpu=True),[self.row(1)]*3))
        self.assertFalse(c.can_allocate(dict(gpu=True),[self.row(1)]*4))
    def test_pending_counts(self):
        self.assertFalse(c.can_allocate(dict(gpu=True,gpu_count=2),[self.row(2,'PENDING')]*2))
    def test_cpu_does_not_consume_gpu(self):
        self.assertTrue(c.can_allocate(dict(gpu=False),[self.row()]*2))
    def test_settled_actual_times_cards(self):
        self.assertEqual(c.gpu_committed([self.row(2,'COMPLETED')]),120)
    def test_full_pending_reservation(self):
        self.assertEqual(c.gpu_committed([self.row(2,'PENDING')]),14400)
    def test_old_single_gpu_row(self):
        r=self.row(1,'FAILED');del r['gpu_count']
        self.assertEqual(c.gpu_committed([r]),60)
    def test_only_unallocated_named_cancellations(self):
        r=dict(job_id='13344611',status='CANCELLED',elapsed_seconds=0,allocated_gpu_seconds=0,
            superseded_unallocated_resource_change=True)
        self.assertTrue(c.resource_superseded(r))
        for field,val in [('job_id','999'),('status','FAILED'),('elapsed_seconds',1),('allocated_gpu_seconds',1)]:
            bad=copy.deepcopy(r);bad[field]=val
            with self.assertRaises(AssertionError):c.resource_superseded(bad)
    def test_scientific_failures_not_skipped(self):
        self.assertFalse(c.resource_superseded(dict(status='FAILED')))
    def test_dependency_is_original(self):
        source=Path(c.__file__).read_text()
        self.assertIn('from ..dependency import release_if_ready',source)
        self.assertIn('from ..dependency import require_release',source)
    def test_trainer_one_step_two_videos(self):
        tree=ast.parse(Path(__file__).with_name('trainer.py').read_text())
        update=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='update')
        calls=[n for n in ast.walk(update) if isinstance(n,ast.Call)]
        self.assertEqual(sum(isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
            and n.func.value.id=='opt' and n.func.attr=='step' for n in calls),1)
        text=ast.unparse(update)
        self.assertIn('range(2)',text);self.assertIn('p.grad.add_',text)
    @unittest.skipIf(os.name=='nt','Complete frozen vendor sources exist on HPC; mandatory test runs there in both environments')
    def test_old_science_sources_preserved(self):
        root=Path(__file__).resolve().parents[3]
        import json,hashlib
        freeze=json.loads((root/'runs/consistency_gs_g1_followup_20261026/planning/source_freeze.json').read_text())
        for path,sha in freeze['files'].items():
            self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),sha,path)

if __name__=='__main__':unittest.main()
