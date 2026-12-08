import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter
import torch
from .common import GROUPS
from .contracts import schedule,common_indices,clean_estimate,noisy_target
from .perceptual import VGGFeatures,select_mu

def toy_vgg():
    obj=VGGFeatures.__new__(VGGFeatures);torch.nn.Module.__init__(obj)
    obj.features=torch.nn.Sequential(torch.nn.Conv2d(3,3,1,bias=False),torch.nn.ReLU())
    obj.features[0].weight.data.copy_(torch.eye(3).reshape(3,3,1,1));obj.layers=(0,1)
    obj.register_buffer('mean',torch.zeros(1,3,1,1));obj.register_buffer('std',torch.ones(1,3,1,1))
    return obj.requires_grad_(False).eval()

class LossContracts(unittest.TestCase):
    def test_mu_rule_train_only_gradient_balance(self):
        rows=[{'repair_lora_norm':a,'perceptual_lora_norm':b} for a,b in [(2,4),(2,2),(1,4),(4,2)]]
        mu=select_mu(rows)
        self.assertAlmostEqual(mu,.125)
        self.assertTrue(all(mu*r['perceptual_lora_norm']<=.5*r['repair_lora_norm']+1e-10 for r in rows))
        with self.assertRaises(AssertionError):select_mu(rows[:3])
        with self.assertRaises(AssertionError):select_mu([dict(repair_lora_norm=1,perceptual_lora_norm=0)]*4)

    def test_vgg_prediction_has_gradient_weights_and_gt_do_not(self):
        model=toy_vgg();pred=torch.full((5,3,3,4),.6,requires_grad=True);gt=torch.full_like(pred,.2,requires_grad=True)
        loss=model(pred,gt,[1,2,3]);loss.backward()
        self.assertGreater(float(pred.grad.norm()),0)
        self.assertEqual(float(pred.grad[[0,4]].abs().sum()),0)
        self.assertIsNone(gt.grad);self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(float(model(pred,pred,[1,2,3])),0.)

    def test_exact_recomputed_temporal_vjp_matches_unbroken_graph(self):
        vgg=toy_vgg();x=torch.linspace(.2,.8,5*3*2*2).reshape(5,3,2,2)
        gt=x*.1
        a=torch.tensor(.3,requires_grad=True)
        direct=vgg((a*x).cumsum(0),gt,[1,2,3]);direct.backward();expected=a.grad.clone()
        b=torch.tensor(.3,requires_grad=True)
        with torch.no_grad():saved=b*x
        prediction=saved.clone().requires_grad_(True)
        loss=vgg(prediction.cumsum(0),gt,[1,2,3])
        upstream=torch.autograd.grad(loss,prediction)[0]
        output=b*x;self.assertTrue(torch.equal(output.detach(),saved));output.backward(upstream)
        self.assertTrue(torch.allclose(b.grad,expected,atol=1e-6,rtol=1e-6))
        self.assertGreater(float(upstream[0].norm()),0) # earlier latent affects later RGB

    def test_scheduler_x0_and_real_target(self):
        x=torch.randn(2,3);noise=torch.randn_like(x)
        for kind in ('epsilon','sample','v_prediction'):
            z,t=noisy_target(x,noise,.4,kind)
            self.assertTrue(torch.allclose(clean_estimate(z,t,.4,kind),x,atol=1e-6))

    def test_seed_pairing_and_independence(self):
        ids=[str(i) for i in range(16)]
        a=schedule(ids,20261023);b=schedule(ids,20261025)
        self.assertNotEqual(a,b)
        for rows in (a,b):
            self.assertEqual(len(rows),320)
            self.assertEqual(set(Counter((r['pair'],r['augmentation']) for r in rows).values()),{10})
        self.assertEqual(GROUPS['P0A']['seed'],GROUPS['P1A']['seed'])
        self.assertEqual(GROUPS['P0B']['seed'],GROUPS['P1B']['seed'])
        self.assertNotEqual(GROUPS['P0A']['seed'],GROUPS['P0B']['seed'])

    def test_physical_mapping_not_time_index(self):
        x,y,ids=common_indices(list(range(49)),list(range(48,-1,-1)))
        self.assertEqual(x,list(range(1,48)));self.assertEqual(y,list(range(47,0,-1)))
        self.assertEqual(len(ids),47)

    def test_actual_update_one_step_and_two_repairs_plus_perceptual(self):
        from .training import Trainer,optimizer
        obj=object.__new__(Trainer);obj.weight=0.;obj.mu=.2;obj.seed=20261023;obj.group='P0A'
        obj.model=torch.nn.Linear(1,1,bias=False);obj.model.weight.data.fill_(.3)
        obj.params={'w':obj.model.weight};obj.vgg=torch.nn.Identity();obj.vae=None
        items=[({},torch.tensor([[2.]]),torch.tensor([[1.]])),({},torch.tensor([[3.]]),torch.tensor([[2.]]))]
        obj.inputs=lambda *a:(items,torch.tensor(.5));obj.forward=lambda z,c,r:obj.model(z)
        obj.credits=lambda predictions,*a:({j:.2*(v-.1) for j,v in predictions.items()},{'perceptual_l1':.1,'perceptual_output_gradient_norm':1.,'consistency_output_gradient_norm':0.})
        o=optimizer(obj.params);reference=torch.nn.Parameter(torch.tensor([[.3]]));ro=optimizer({'w':reference})
        reference_loss=((2*reference-1).square()+(3*reference-2).square())/2+.2*((2*reference-.1).square()+(3*reference-.1).square())/2
        reference_loss.sum().backward();ro.step()
        with patch.object(torch.Tensor,'cuda',lambda x,*a,**kw:x):rec=obj.update({'receiver':0},o)
        self.assertTrue(torch.equal(reference,obj.model.weight))
        self.assertEqual(rec['optimizer_steps'],1);self.assertEqual(rec['transformer_backwards'],2)
        self.assertFalse(rec['consistency_enabled']);self.assertTrue(rec['perceptual_enabled'])

    def test_nonfinite_mu_refused(self):
        with self.assertRaises(AssertionError):select_mu([dict(repair_lora_norm=1,perceptual_lora_norm=float('nan'))]*4)

class PipelineContracts(unittest.TestCase):
    def fixture(self,d):
        from . import build as b
        root=Path(d);run=root/'run';old=root/'old';reference=root/'ref'
        (reference/'planning').mkdir(parents=True);(old/'planning').mkdir(parents=True)
        def put(p,x):p.write_text(json.dumps(x))
        training=dict(inference={},optimizer={'lr':1e-5})
        put(reference/'protocol.json',dict(generator_training=training))
        put(reference/'planning/assets.json',dict(train_pairs=[str(i) for i in range(16)],validation_pairs=['kitchen__p0','KITTI__p0']))
        put(reference/'planning/schedule.json',schedule([str(i) for i in range(16)]));put(reference/'planning/scenes.json',{})
        vgg=root/'vgg';vgg.write_bytes(b'existing fixture, not weights')
        with patch.multiple(b,ROOT=root,RUN=run,OLD=old,REFERENCE=reference,VGG_PATH=vgg),patch.object(Path,'symlink_to'):b.build()
        return run

    def test_training_before_serial_debug_and_no_gs(self):
        from .controller import validate_manifest
        with tempfile.TemporaryDirectory() as d:
            run=self.fixture(d);mf=json.loads((run/'planning/stages.json').read_text());validate_manifest(mf)
            stages={s['name']:s for s in mf['stages']};self.assertEqual(len(stages),9)
            for g in GROUPS:
                s=stages['train_'+g];self.assertEqual(s['partition'],'emergency_gpu');self.assertEqual(s['gpu_type'],'a800')
                self.assertEqual(s['requires'],['calibrate']);self.assertTrue(s['early_afterok'])
            self.assertEqual(set(stages['generate_serial']['requires']),{'train_'+g for g in GROUPS})
            self.assertEqual(stages['generate_serial']['partition'],'debug');self.assertEqual(stages['generate_serial']['gpu_type'],'a40')
            self.assertEqual(stages['generate_serial']['wall_seconds'],1680)
            self.assertFalse(any('gs_' in k for k in stages))
            tasks=json.loads((run/'planning/inference.json').read_text())
            self.assertEqual(len(tasks),48);self.assertEqual(len({t['task'] for t in tasks}),48)
            self.assertEqual(Counter(t['model'] for t in tasks),{g:12 for g in GROUPS})
            self.assertEqual(json.loads((run/'planning/schedule_A.json').read_text()),json.loads((run/'planning/schedule.json').read_text()))

    def test_budget_includes_all_held_reservations_and_failed_work(self):
        from .controller import gpu_committed
        rows=[dict(gpu=True,status='FAILED',elapsed_seconds=101,wall_seconds=7200)]
        rows+=[dict(gpu=True,status='PENDING',wall_seconds=7200,held_for_calibration=True) for _ in range(4)]
        self.assertEqual(gpu_committed(rows),28901)

    def test_calibration_continuation_not_deadlocked_by_four_held_jobs(self):
        from .controller import occupies_slot,gpu_committed
        rows=[dict(gpu=True,status='PENDING',wall_seconds=7200,held_for_calibration=True) for _ in range(4)]
        self.assertEqual(sum(map(occupies_slot,rows)),0)
        self.assertEqual(gpu_committed(rows),28800)
        rows[0]['release_done']=True
        self.assertEqual(sum(map(occupies_slot,rows)),1)
        rows[1]['status']='RUNNING'
        self.assertEqual(sum(map(occupies_slot,rows)),2)

    def test_training_submission_is_held_not_waiting_on_allocated_gpu(self):
        from . import controller as c
        with tempfile.TemporaryDirectory() as d:
            run=self.fixture(d);mf=json.loads((run/'planning/stages.json').read_text())
            obj=object.__new__(c.Controller);obj.run=run;obj.root=Path(d);obj.state=run/'control';obj.manifest=mf;obj.manifest_path=run/'planning/stages.json';obj.protocol_hash='x'
            stage=next(s for s in mf['stages'] if s['name']=='train_P0A');rows=[]
            response=SimpleNamespace(returncode=0,stdout='12345\n',stderr='')
            with patch.object(c,'check_stage_gate',lambda *a:dict(status='PASS',evidence=None)),patch.object(c.subprocess,'run',lambda *a,**kw:response):
                obj.submit(stage,rows)
            cmd=rows[0]['sbatch_command'];self.assertIn('--hold',cmd);self.assertIn('--gres=gpu:a800:1',cmd)
            self.assertTrue(rows[0]['held_for_calibration'])

if __name__=='__main__':unittest.main()
