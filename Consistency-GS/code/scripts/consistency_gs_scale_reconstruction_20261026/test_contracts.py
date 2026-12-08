"""CPU negative-case tests for split isolation, safe continuation and loss accounting."""
import copy
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .prepare import split_new_frames,camera_contract,MODELS,SCENES,SEEDS
from . import control,report
from .diagnosis import product_error

class Contracts(unittest.TestCase):
    def camera(self):return dict(w2c=np.eye(4).tolist(),K=[[500,0,256],[0,500,171],[0,0,1]],width=512,height=342)
    def test_camera_valid(self):camera_contract(self.camera())
    def test_camera_nonfinite(self):
        c=self.camera();c['w2c'][0][0]=float('nan')
        with self.assertRaises(AssertionError):camera_contract(c)
    def test_camera_reflection(self):
        c=self.camera();c['w2c'][0][0]=-1
        with self.assertRaises(AssertionError):camera_contract(c)
    def test_camera_rounded(self):
        c=self.camera();c['w2c'][0][0]+=1e-6;c['w2c'][0][3]=3000;camera_contract(c)
    def frames(self):return [dict(name=str(i),decoded_rgb_sha256=str(i)) for i in range(14)]
    def test_split_all_assigned(self):
        r=split_new_frames(self.frames(),set(map(str,range(8))),{'8','9'});self.assertEqual([len(v) for v in r.values()],[8,2,4])
    def test_split_overlap_rejected(self):
        with self.assertRaises(AssertionError):split_new_frames(self.frames(),set(map(str,range(8))),{'7','9'})
    def test_content_leak_rejected(self):
        f=self.frames();f[-1]['decoded_rgb_sha256']='0'
        with self.assertRaises(AssertionError):split_new_frames(f,set(map(str,range(8))),{'8','9'})
    def test_unknown_camera_rejected(self):
        with self.assertRaises(AssertionError):split_new_frames(self.frames(),set(map(str,range(8))),{'unknown'})
    def test_empty_test_rejected(self):
        with self.assertRaises(AssertionError):split_new_frames(self.frames(),set(map(str,range(8))),set(map(str,range(8,14))))
    def test_paired_training_seeds(self):
        for x in ('A','B'):self.assertEqual(SEEDS['W0_'+x],SEEDS['W5_'+x])
        self.assertNotEqual(SEEDS['W0_A'],SEEDS['W0_B'])
    def test_scope(self):self.assertEqual(len(SCENES)*len(MODELS)*21,420)
    def test_projection_roundoff_pass(self):product_error(np.eye(4),np.eye(4),np.eye(4))
    def test_projection_corruption_rejected(self):
        with self.assertRaises(AssertionError):product_error(np.eye(4),np.eye(4),np.eye(4)*1.001)
    def test_accounting_full_pending_reserve(self):
        with patch.object(control,'command',return_value='123_0|RUNNING|0:0|50|gres/gpu=1\n123_1|PENDING|0:0|0|\n'):
            rows=control.accounting([dict(job_id='123',indices=[0,1],attempt=1)])
        self.assertEqual(sum(x['reserved_seconds'] for x in rows),28800)
    def test_accounting_failed_preserved(self):
        with patch.object(control,'command',return_value='123_0|FAILED|1:0|45|gres/gpu=1\n'):
            row=control.accounting([dict(job_id='123',indices=[0],attempt=1)])[0]
        self.assertEqual((row['seconds'],row['reserved_seconds']),(45,0))
    def test_missing_accounting_reserves(self):
        with patch.object(control,'command',return_value=''):
            row=control.accounting([dict(job_id='123',indices=[0],attempt=1)])[0]
        self.assertEqual(row['reserved_seconds'],14400)
    def test_unknown_submission_no_duplicate(self):
        with self.assertRaises(RuntimeError):control.accounting([dict(indices=[0],attempt=1)])
    def test_only_safe75_resume(self):
        rec=dict(job_id='1_0',protocol_sha256='hash',status='FAILED')
        with patch.object(control,'read',return_value=rec),patch.object(control,'digest',return_value='hash'):
            self.assertEqual(control.validate_terminal(dict(job_id='1_0',state='TIMEOUT',exit='0:15')),'FAILED')
    def test_bound_receipt_must_match_job(self):
        with patch.object(control,'read',return_value=dict(job_id='other',protocol_sha256='hash')),patch.object(control,'digest',return_value='hash'):
            with self.assertRaises(AssertionError):control.validate_terminal(dict(job_id='1_0',state='COMPLETED',exit='0:0'))
    def test_loss_final_na(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.jsonl'
            rows=[dict(iteration=i,native_total_loss=.5,generated_weight=float(np.sin((i-7000)/23000*np.pi)) if i<30000 else 0.,generated_loss=.1 if i<30000 else None) for i in range(7001,30001)]
            p.write_text('\n'.join(json.dumps(r) for r in rows));self.assertEqual(len(report.loss_records(Path(d))),23000)
    def test_missing_losses_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(AssertionError):report.loss_records(Path(d))
    def test_runtime_target_and_metric(self):
        from . import worker,evaluation
        self.assertIn("saved['completed_updates']==960",inspect.getsource(worker))
        self.assertIn("net='vgg'",inspect.getsource(evaluation))
        self.assertNotIn("net='alex'",inspect.getsource(evaluation))
        self.assertIn("+'%8'",inspect.getsource(control.submit))
        self.assertNotIn('def train(',inspect.getsource(worker))

if __name__=='__main__':unittest.main()
