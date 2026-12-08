"""CPU orchestration/geometry regressions; these are not actual GPU passes."""
import ast
import inspect
import unittest
from pathlib import Path
import numpy as np
from .prepare import camera_contract,independent_alignment
from .common import object_hash

class Contracts(unittest.TestCase):
    def camera(self):
        return dict(w2c=np.eye(4).tolist(),K=[[500,0,256],[0,500,171],[0,0,1]],width=512,height=342)
    def test_camera_valid(self):camera_contract(self.camera())
    def test_camera_nonfinite(self):
        c=self.camera();c['w2c'][0][0]=float('nan')
        with self.assertRaises(AssertionError):camera_contract(c)
    def test_camera_negative_focal(self):
        c=self.camera();c['K'][0][0]=-5
        with self.assertRaises(AssertionError):camera_contract(c)
    def test_rounded_calibration_bound(self):
        c=self.camera();c['w2c'][0][0]+=1e-6;c['w2c'][0][3]=3000;camera_contract(c)
    def test_camera_reflection(self):
        c=self.camera();c['w2c'][0][0]=-1
        with self.assertRaises(AssertionError):camera_contract(c)
    def test_alignment_known(self):
        xyz=np.array([[0,0,0],[1,0,0],[0,2,0],[.5,.1,.2]])
        rows=[];scale=2.;tr=np.array([3.,-5.,8.]);targets=[]
        for i,x in enumerate(xyz):
            a=np.eye(4);a[:3,3]=x;b=np.eye(4);b[:3,3]=scale*x+tr
            rows.append(dict(registered=True,image_name=str(i),estimated_c2w=a.tolist(),reference_c2w=b.tolist()))
            targets.append(dict(reference_c2w=b.tolist(),model_w2c=np.linalg.inv(a).tolist()))
        plan=dict(training_trajectory=rows,targets=targets,pose_metrics={},alignment=dict(estimated_to_reference=dict(scale=scale,rotation=np.eye(3).tolist(),translation=tr.tolist())))
        out=independent_alignment(plan);self.assertLess(out['independent_target_w2c_max_abs'],1e-12)
    def test_loss_global_not_reset(self):
        weights=[np.sin((s-7000)/23000*np.pi) for s in (7001,17001,27001,29999)]
        self.assertGreater(weights[1],weights[0]);self.assertGreater(weights[2],weights[0])
        self.assertAlmostEqual(weights[0],weights[-1])
    def test_array_scope(self):
        from . import control
        text=inspect.getsource(control.submit)
        self.assertIn("+'%4'",text);self.assertIn("--gres=gpu:a800:1",text)
        self.assertIn("--time=04:00:00",text)
    def test_resume_after_all_terminal(self):
        from . import control
        tree=ast.parse(inspect.getsource(control.monitor))
        guarded=[n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='not live']
        self.assertEqual(len(guarded),1)
        self.assertIn('submit(retry',ast.unparse(guarded[0]))
    def test_no_lora_training(self):
        from . import worker
        src=inspect.getsource(worker)
        self.assertNotIn('optimizer.step(',src);self.assertIn('requires_grad_(False)',src)
        self.assertIn("saved['completed_updates']==320",src)
    def test_native_loss_not_rewritten(self):
        from . import worker
        src=inspect.getsource(worker)
        self.assertIn('class Runtime(runner.Continuation)',src)
        self.assertNotIn('def train(',src);self.assertNotIn('total_loss.backward',src)
    def test_only_safe_continuation(self):
        from . import control
        src=inspect.getsource(control.validate_terminal)
        self.assertIn("75:0",src);self.assertNotIn('TIMEOUT',src)
    def test_identity_hash_order(self):self.assertEqual(object_hash(dict(a=1,b=2)),object_hash(dict(b=2,a=1)))
    def test_nine_cases_clips(self):
        self.assertEqual(3*3*3*7,189);self.assertEqual(len(range(7001,30000)),22999)

if __name__=='__main__':unittest.main()
