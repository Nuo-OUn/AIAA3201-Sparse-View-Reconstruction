"""CPU regressions for new coefficient and automatic-release behavior.

The toy graph tests execution/math only; real full-resolution GPU gates still
run independently inside each allocated training lane.
"""
import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from .common import WEIGHTS
from .contracts import schedule, common_indices, consistency
from .controller import gpu_committed, validate_manifest, stage_states
from .training import Trainer, optimizer


class Coefficients(unittest.TestCase):
    def test_zero_keeps_augmentation_and_paired_noise(self):
        row=schedule([str(i) for i in range(16)])[0]
        outputs=[]
        for name,weight in WEIGHTS.items():
            obj=object.__new__(Trainer);obj.weight=weight
            obj.scheduler=SimpleNamespace(alphas_cumprod=torch.ones(1000)*.5,config=SimpleNamespace(prediction_type='v_prediction'))
            calls=[]
            def data(pair,mode):
                calls.append((pair,mode));return {'mode':mode},torch.ones(2,3)*(1 if mode=='normal' else 2)
            obj.data=data
            items,alpha=obj.inputs(row,name)
            self.assertEqual(calls,[(row['pair'],'normal'),(row['pair'],row['augmentation'])])
            outputs.append(items)
        for other in outputs[1:]:
            for a,b in zip(outputs[0],other):
                self.assertTrue(torch.equal(a[1],b[1]));self.assertTrue(torch.equal(a[2],b[2]))

    def test_balanced_unchanged_schedule(self):
        rows=schedule([str(i) for i in range(16)])
        count=Counter((r['pair'],r['augmentation']) for r in rows)
        self.assertEqual(len(rows),320);self.assertEqual(len(count),32);self.assertEqual(set(count.values()),{10})
        self.assertEqual(Counter(r['receiver'] for r in rows),{0:160,1:160})

    def test_actual_zero_weight_update_retains_both_repair_gradients(self):
        obj=object.__new__(Trainer);obj.weight=0.
        obj.model=torch.nn.Linear(1,1,bias=False);obj.model.weight.data.fill_(.3)
        obj.params={'w':obj.model.weight};opt=optimizer(obj.params)
        data=[({},torch.tensor([[2.]]),torch.tensor([[1.]])),({},torch.tensor([[3.]]),torch.tensor([[2.]]))]
        obj.inputs=lambda row,group:(data,torch.tensor(.5))
        obj.forward=lambda z,c,row:obj.model(z)
        obj.vae_credit=lambda *args: self.fail('Zero coefficient must not decode consistency')
        reference=torch.nn.Parameter(torch.tensor([[.3]]));refopt=optimizer({'w':reference})
        ((2*reference-1).square()/2+(3*reference-2).square()/2).sum().backward();refopt.step()
        with patch.object(torch.Tensor,'cuda',lambda x,*a,**kw:x):
            result=obj.update({'receiver':0},'W0',opt)
        self.assertTrue(torch.equal(obj.model.weight,reference))
        self.assertEqual(result['transformer_forwards'],2);self.assertEqual(result['transformer_backwards'],2)
        self.assertFalse(result['consistency_enabled']);self.assertEqual(int(opt.state[obj.model.weight]['step']),1)
        self.assertEqual(result['optimizer_steps'],1)

    def test_actual_vae_cotangent_coefficient_applied_once(self):
        import sys
        obj=object.__new__(Trainer);obj.model=object()
        class Dummy:
            def to(self,*a,**kw):return self
        fake=SimpleNamespace(load_vae=lambda:Dummy(),decode_rgb=lambda vae,x:x)
        ids=list(range(49));pred={0:torch.ones(49,3,2,2)*.6,1:torch.ones(49,3,2,2)*.2}
        items=[({'camera_ids':ids},torch.zeros_like(pred[0]),None)]*2
        obj.scheduler=SimpleNamespace(config=SimpleNamespace(prediction_type='sample'))
        gradients=[]
        with patch.dict(sys.modules,{'scripts.teachgs_20261020.repair_v10.memory':fake}), \
             patch.object(torch.Tensor,'cuda',lambda x,*a,**kw:x), \
             patch(__package__+'.training.release',lambda x:None):
            for w in [0.,1.,2.,5.]:
                obj.vae=None;obj.weight=w
                credit,evidence=obj.vae_credit(pred,items,torch.tensor(.5),0)
                gradients.append(credit);self.assertEqual(evidence['self_consistency'],0.)
        for w,grad in zip([0.,1.,2.,5.],gradients):
            self.assertTrue(torch.allclose(grad,gradients[1]*w,atol=1e-9,rtol=1e-6))
        self.assertEqual(float(gradients[0].abs().sum()),0.)
        self.assertGreater(float(gradients[-1].norm()),0.)
        self.assertEqual(float(gradients[-1][[0,48]].abs().sum()),0.)

    def test_optimizer_is_fixed_and_fresh(self):
        p=torch.nn.Parameter(torch.ones(1));o=optimizer({'p':p});g=o.param_groups[0]
        self.assertEqual(len(o.state),0);self.assertEqual(g['lr'],1e-5);self.assertEqual(g['betas'],(.9,.999))
        self.assertEqual(g['eps'],1e-8);self.assertEqual(g['weight_decay'],.01)

    def test_physical_matching_excludes_reference(self):
        ids=list(range(49));a=torch.randn(49,3,2,2)
        self.assertEqual(float(consistency(a,a.flip(0),ids,ids[::-1])[0]),0.)
        x,y,common=common_indices(ids,ids[::-1]);self.assertEqual(len(common),47)
        self.assertNotIn(0,common);self.assertNotIn(48,common)

class ScaleContracts(unittest.TestCase):
    def test_48_pairs960_and_seed_pairing(self):
        ids=[f's{j//4}_p{j%4}' for j in range(48)]
        a=schedule(ids,20261023);b=schedule(ids,20261025)
        self.assertEqual(a,schedule(ids,20261023));self.assertNotEqual(a,b)
        for rows in (a,b):
            self.assertEqual(len(rows),960)
            self.assertEqual(set(Counter((r['pair'],r['augmentation']) for r in rows).values()),{10})
            self.assertEqual(Counter(r['receiver'] for r in rows),{0:480,1:480})

    def test_numerical_training_kernel_unchanged(self):
        import ast
        from .common import ROOT
        old=ast.parse((ROOT/'scripts/gsfixer_multimode_high_weights_20261024/training.py').read_text())
        new=ast.parse((ROOT/'scripts/consistency_gs_scale_20261025/training.py').read_text())
        def node(tree,name):return next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
        for name in ('inputs','vae_credit','update','optimizer'):
            self.assertEqual(ast.dump(node(old,name)),ast.dump(node(new,name)))

    def test_full_plan_has_all_training_barrier_and_four_lanes(self):
        from . import build
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'run'
            with patch.multiple(build,RUN=run,ROOT=root,prepare=lambda scenes:dict(validation_pairs=['k__p0','kit__p0','treehill__p0','tandt_train__p0'])):
                build.build()
            manifest=json.loads((run/'planning/stages.json').read_text());validate_manifest(manifest)
            self.assertEqual(len(manifest['stages']),15);self.assertEqual(manifest['lanes'],4)
            stages={s['name']:s for s in manifest['stages']}
            for lane in range(4):
                self.assertEqual(set(stages[f'generate_{lane}']['requires']),{'train_W0_A','train_W5_A','train_W0_B','train_W5_B'})
            tasks=json.loads((run/'planning/inference.json').read_text());assignment=json.loads((run/'planning/assignment.json').read_text())
            flat=[t for lane in assignment.values() for t in lane['tasks']]
            self.assertEqual(len(tasks),120);self.assertEqual(len(flat),len(set(flat)))
            self.assertEqual(set(flat),{r['task'] for r in tasks});self.assertTrue(all(len(v['tasks'])==30 for v in assignment.values()))
            self.assertFalse(any(s['name'].startswith('gs_') for s in manifest['stages']))

    def test_ledger_never_discards_failed_or_pending(self):
        rows=[dict(gpu=True,status='FAILED',elapsed_seconds=321,wall_seconds=7200)]
        rows.extend(dict(gpu=True,status='PENDING',wall_seconds=7200) for _ in range(4))
        self.assertEqual(gpu_committed(rows),29121)

    def test_nonuniform_is_monotone_not_shuffle(self):
        from .contracts import modes
        m=modes(65)
        self.assertEqual(m['normal'][::-1],m['reverse'])
        self.assertEqual(sorted(m['nonuniform']),m['nonuniform'])
        self.assertNotEqual(m['normal'],m['nonuniform'])
        self.assertEqual(len(set(m['nonuniform'])),49)
        self.assertEqual(m['nonuniform'][0],m['normal'][0]);self.assertEqual(m['nonuniform'][-1],m['normal'][-1])

    def test_vgg_only_no_perceptual_training(self):
        from .common import ROOT
        metrics=(ROOT/'scripts/consistency_gs_scale_20261025/metrics.py').read_text()
        self.assertIn("net='vgg'",metrics);self.assertNotIn("net='alex'",metrics)
        training=(ROOT/'scripts/consistency_gs_scale_20261025/training.py').read_text()
        self.assertNotIn('lpips.',training);self.assertNotIn('vgg16',training.lower())

if __name__=='__main__':unittest.main()
