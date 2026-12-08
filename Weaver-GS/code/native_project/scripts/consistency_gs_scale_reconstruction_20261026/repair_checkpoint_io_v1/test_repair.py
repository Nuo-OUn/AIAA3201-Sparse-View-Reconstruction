import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from . import policy


class RecoveryTests(unittest.TestCase):
    def test_periodic_only(self):
        err=RuntimeError('Checkpoint exceeded reserved exit margin: 210.9s')
        self.assertTrue(policy.eligible(err,'periodic_training',21000))
        for step in (7000,7008,17000,27000,30000):
            self.assertFalse(policy.eligible(err,'periodic_training',step))

    def test_other_failures_not_recoverable(self):
        for err in (RuntimeError('CUDA out of memory'),RuntimeError('Checkpoint checksum mismatch'),
                    ValueError('Checkpoint exceeded reserved exit margin: 210.9s')):
            self.assertFalse(policy.eligible(err,'periodic_training',21000))

    def test_signal_and_milestone_save_not_intercepted(self):
        err=RuntimeError('Checkpoint exceeded reserved exit margin: 210.9s')
        for reason in ('bounded_training_endpoint','fixed_evaluation_endpoint','generation_clip'):
            self.assertFalse(policy.eligible(err,reason,21000))

    def publication(self, folder):
        checkpoint=folder/'checkpoints/checkpoint_000034_iter021000.pt'
        checkpoint.parent.mkdir(); checkpoint.write_bytes(b'committed')
        ptr=dict(path=str(checkpoint),sha256='checked-in-test',bytes=9)
        (folder/'latest_checkpoint.json').write_text(json.dumps(ptr))
        runtime=SimpleNamespace(root=folder,latest=ptr,state=dict(checkpoint_serial=34,iteration=21000))
        return runtime,ptr,checkpoint

    def test_exact_new_publication(self):
        with tempfile.TemporaryDirectory() as f:
            rt,ptr,path=self.publication(Path(f))
            self.assertEqual(policy.validate_publication(rt,None,lambda p:path),ptr)

    def test_old_pointer_refused(self):
        with tempfile.TemporaryDirectory() as f:
            rt,ptr,path=self.publication(Path(f))
            with self.assertRaises(AssertionError):policy.validate_publication(rt,ptr,lambda p:path)

    def test_pointer_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as f:
            rt,ptr,path=self.publication(Path(f));rt.latest=None
            with self.assertRaises(AssertionError):policy.validate_publication(rt,None,lambda p:path)

    def test_wrong_iteration_refused(self):
        with tempfile.TemporaryDirectory() as f:
            rt,ptr,path=self.publication(Path(f));rt.state['iteration']=22000
            with self.assertRaises(AssertionError):policy.validate_publication(rt,None,lambda p:path)

    def test_hash_error_propagates(self):
        with tempfile.TemporaryDirectory() as f:
            rt,ptr,path=self.publication(Path(f))
            def bad(p):raise AssertionError('bad hash')
            with self.assertRaisesRegex(AssertionError,'bad hash'):policy.validate_publication(rt,None,bad)

    def test_slow_commit_exits_before_more_updates(self):
        with tempfile.TemporaryDirectory() as f:
            rt,ptr,path=self.publication(Path(f));written=[];statuses=[]
            class Stop(Exception):pass
            class Base:
                def save(self,reason):
                    self.latest=ptr
                    raise RuntimeError('Checkpoint exceeded reserved exit margin: 210.9s')
            runner=SimpleNamespace(Continuation=Base,SegmentComplete=Stop)
            policy.install(runner,lambda p:path,lambda p,v:written.append(v))
            obj=Base();obj.root=rt.root;obj.latest=None;obj.state=rt.state
            obj.options=SimpleNamespace(checkpoint_margin_seconds=150)
            obj.status=lambda *a,**k:statuses.append((a,k))
            with self.assertRaises(Stop):obj.save('periodic_training')
            self.assertEqual(obj.options.checkpoint_margin_seconds,150)
            self.assertEqual(written[0]['checkpoint'],ptr)
            self.assertEqual(statuses[0][0],('SEGMENT_COMPLETE',))

    def test_success_unchanged(self):
        class Base:
            def save(self,reason):return 123
        runner=SimpleNamespace(Continuation=Base,SegmentComplete=Exception)
        policy.install(runner,None,None);obj=Base();obj.latest=None
        self.assertEqual(obj.save('ordinary'),123)

    def test_unrelated_error_propagates(self):
        class Base:
            def save(self,reason):raise RuntimeError('Nonfinite native loss')
        runner=SimpleNamespace(Continuation=Base,SegmentComplete=Exception)
        policy.install(runner,None,None);obj=Base();obj.latest=None;obj.state={'iteration':21000}
        with self.assertRaisesRegex(RuntimeError,'Nonfinite'):obj.save('periodic_training')

    def test_submission_waits_for_whole_array(self):
        source=(Path(__file__).parent/'controller.py').read_text()
        self.assertIn('if not live:',source)
        self.assertIn("row['job_id'] == '13343252_7'",source)
        self.assertIn("read(checked(audit['envelope']))['status'] == 'FAILED'",source)
        self.assertIn("old.submit_report()",source)


if __name__=='__main__':unittest.main()
