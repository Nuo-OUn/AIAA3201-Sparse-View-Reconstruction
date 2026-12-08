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
from .wait_and_launch import all_terminal_success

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
            for w in WEIGHTS.values():
                obj.vae=None;obj.weight=w
                credit,evidence=obj.vae_credit(pred,items,torch.tensor(.5),0)
                gradients.append(credit);self.assertEqual(evidence['self_consistency'],0.)
        for w,grad in zip(WEIGHTS.values(),gradients):
            self.assertTrue(torch.allclose(grad,gradients[-1]*w,atol=1e-9,rtol=1e-6))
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

class Release(unittest.TestCase):
    def fixture(self):
        names=['gs_lane0','gs_lane1','gs_lane2','gs_lane3','gs_report']
        return ({'status':'COMPLETE','stages':dict.fromkeys(names,'COMPLETE')},
            {'stages':[{'name':n} for n in names]},
            [{'stage':n,'status':'COMPLETED','exit_code':'0:0'} for n in names],
            {'status':'PASS','cases':38})
    def test_complete_only(self):self.assertTrue(all_terminal_success(*self.fixture()))
    def test_empty_queue_does_not_suffice(self):
        s,m,j,r=self.fixture();self.assertFalse(all_terminal_success(s,m,[],r))
    def test_training_complete_not_final_report(self):
        s,m,j,r=self.fixture();s['stages']['gs_report']='WAITING_DEPENDENCY'
        self.assertFalse(all_terminal_success(s,m,j,r))
    def test_missing_report_rejected(self):
        s,m,j,r=self.fixture();self.assertFalse(all_terminal_success(s,m,j,{}))
    def test_missing_case_rejected(self):
        s,m,j,r=self.fixture();r['cases']=37;self.assertFalse(all_terminal_success(s,m,j,r))
    def test_pending_job_rejected_even_stale_complete(self):
        s,m,j,r=self.fixture();j.append({'stage':'gs_lane0','status':'PENDING'})
        self.assertFalse(all_terminal_success(s,m,j,r))
    def test_last_failed_attempt_rejected(self):
        s,m,j,r=self.fixture();j.append({'stage':'gs_lane0','status':'FAILED','exit_code':'1:0'})
        self.assertFalse(all_terminal_success(s,m,j,r))
    def test_history_preserved_after_verified_repair(self):
        s,m,j,r=self.fixture();j.insert(0,{'stage':'gs_lane0','status':'FAILED','exit_code':'75:0'})
        self.assertTrue(all_terminal_success(s,m,j,r))
    def test_failed_slurm_exit_rejected(self):
        s,m,j,r=self.fixture();j[-1]['exit_code']='1:0';self.assertFalse(all_terminal_success(s,m,j,r))
    def test_four_reservations_and_failures_all_count(self):
        rows=[dict(gpu=True,status='FAILED',elapsed_seconds=97,wall_seconds=7200)]
        rows += [dict(gpu=True,status='PENDING',wall_seconds=7200) for _ in range(4)]
        self.assertEqual(gpu_committed(rows),28897)

class FullPlan(unittest.TestCase):
    def test_complete_dag_and_coefficients(self):
        from . import build as b
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'run';old=root/'old';previous=root/'previous'
            for p in (old/'planning',previous/'planning'):p.mkdir(parents=True)
            def dump(p,obj):p.write_text(json.dumps(obj))
            dump(old/'protocol.json',{'inference':{},'resources':{}})
            dump(previous/'protocol.json',{'generated_weight':.3})
            dump(old/'planning/assets.json',{'validation_pairs':['kitchen__p0','KITTI__p0']})
            dump(old/'planning/schedule.json',schedule([str(i) for i in range(16)]))
            dump(previous/'planning/scenes.json',{})
            with patch.multiple(b,ROOT=root,RUN=run,OLD=old,PREVIOUS_GS=previous),patch.object(Path,'symlink_to'):
                b.build()
            mf=json.loads((run/'planning/stages.json').read_text());validate_manifest(mf)
            self.assertEqual(len(mf['stages']),16);self.assertEqual(mf['lanes'],4);self.assertEqual(mf['cap_gpu_seconds'],115200)
            mapping={s['name']:s for s in mf['stages']}
            for g in WEIGHTS:
                self.assertEqual(mapping['generate_'+g]['requires'],['train_'+g])
                self.assertEqual(mapping['gs_'+g]['requires'],['prepare_gs'])
                self.assertIn('gs_'+g,mapping['report']['requires'])
                self.assertEqual(mapping['train_'+g]['ready_checks'],{'completed_updates':320})
            self.assertEqual(set(mapping['prepare_gs']['requires']),{'generate_'+g for g in WEIGHTS})
            tasks=json.loads((run/'planning/inference.json').read_text());self.assertEqual(len(tasks),48)
            self.assertEqual(len({r['task'] for r in tasks}),48)
            self.assertEqual(Counter(r['model'] for r in tasks),dict.fromkeys(WEIGHTS,12))
            self.assertFalse((run/'launch.json').exists());self.assertFalse((run/'control/jobs.json').exists())
            protocol=json.loads((run/'protocol.json').read_text());self.assertEqual(protocol['weights'],WEIGHTS)
            self.assertEqual(protocol['generated_weight'],.3)

if __name__=='__main__':unittest.main()
