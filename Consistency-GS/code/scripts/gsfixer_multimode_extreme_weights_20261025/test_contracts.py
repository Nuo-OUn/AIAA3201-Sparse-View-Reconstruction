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
            for w in [0.,1.,*WEIGHTS.values()]:
                obj.vae=None;obj.weight=w
                credit,evidence=obj.vae_credit(pred,items,torch.tensor(.5),0)
                gradients.append(credit);self.assertEqual(evidence['self_consistency'],0.)
        for w,grad in zip([0.,1.,*WEIGHTS.values()],gradients):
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

class FullPlan(unittest.TestCase):
    def fixture(self,d):
        from . import build as b
        root=Path(d);run=root/'run';old=root/'old';reference=root/'reference'
        for path in (old/'planning',reference/'planning'):path.mkdir(parents=True)
        def dump(path,value):path.write_text(json.dumps(value),encoding='utf-8')
        dump(reference/'protocol.json',dict(generator_training={'inference':{}},generated_weight=.3))
        dump(reference/'planning/assets.json',{'validation_pairs':['kitchen__p0','KITTI__p0']})
        dump(reference/'planning/schedule.json',schedule([str(i) for i in range(16)]))
        dump(reference/'planning/scenes.json',{})
        with patch.multiple(b,ROOT=root,RUN=run,OLD=old,REFERENCE=reference),patch.object(Path,'symlink_to'):
            b.build()
        return run

    def test_full_chain_and_four_lanes(self):
        with tempfile.TemporaryDirectory() as d:
            run=self.fixture(d);mf=json.loads((run/'planning/stages.json').read_text());validate_manifest(mf)
            self.assertEqual(mf['lanes'],4);self.assertEqual(mf['cap_gpu_seconds'],129600)
            self.assertEqual(len(mf['stages']),24)
            stages={s['name']:s for s in mf['stages']}
            self.assertEqual({n for n in stages if n.startswith('train_')},{'train_'+g for g in WEIGHTS})
            tasks=json.loads((run/'planning/inference.json').read_text());mapping=json.loads((run/'planning/assignment.json').read_text())
            self.assertEqual(len(tasks),48);self.assertEqual(Counter(r['model'] for r in tasks),{g:12 for g in WEIGHTS})
            flat=[t for a in mapping.values() for t in a['tasks']]
            self.assertEqual(len(flat),len(set(flat)));self.assertEqual(set(flat),{r['task'] for r in tasks})
            for lane,assignment in mapping.items():
                self.assertEqual(len(assignment['tasks']),6)
                self.assertEqual(stages['generate_'+lane]['requires'],['train_'+assignment['model']])
                self.assertEqual(stages['gs_'+lane]['requires'],['prepare_gs'])
                self.assertIn('gs_'+lane,stages['report']['requires'])
                self.assertIn('scripts.gsfixer_multimode_extreme_weights_20261025.gs_entry',stages['gs_'+lane]['command'])
            self.assertEqual(set(stages['prepare_gs']['requires']),{'generate_'+str(i) for i in range(8)})
            self.assertFalse((run/'launch.json').exists());self.assertFalse((run/'control/jobs.json').exists())
            self.assertEqual(json.loads((run/'protocol.json').read_text())['generated_weight'],.3)

    def test_frozen_training_algorithm_inherited(self):
        # Only explanatory wording differs. No numerical/optimizer change is
        # allowed when extending the coefficient domain.
        from .common import ROOT
        new=(ROOT/'scripts/gsfixer_multimode_extreme_weights_20261025/training.py').read_text(encoding='utf-8')
        old=(ROOT/'scripts/gsfixer_multimode_weight_sweep_20261023/training.py').read_text(encoding='utf-8')
        self.assertEqual(new,old.replace('All four arms','Both added arms'))

    def test_ledger_counts_all_four_reservations_and_failures(self):
        rows=[dict(gpu=True,status='FAILED',elapsed_seconds=97,wall_seconds=7200)]
        rows += [dict(gpu=True,status='PENDING',wall_seconds=7200) for _ in range(4)]
        self.assertEqual(gpu_committed(rows),28897)

    def test_generate_dispatches_exact_partition(self):
        from . import worker
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);run.joinpath('planning').mkdir()
            assignment={str(i):{'tasks':[f'lane{i}_{j}' for j in range(6)]} for i in range(8)}
            run.joinpath('planning/assignment.json').write_text(json.dumps(assignment))
            for lane in assignment:
                for task in assignment[lane]['tasks']:
                    p=run/'generation'/task/'complete.json';p.parent.mkdir(parents=True)
                    p.write_text(json.dumps(dict(status='PASS',cache={},metrics={},video={})))
            finished=[]
            segment=SimpleNamespace(resumed=False,finish=lambda r:finished.append(r))
            with patch.multiple(worker,RUN=run,allocated=lambda:None,Segment=lambda p:segment,checked=lambda p:None):
                for lane in assignment:self.assertEqual(worker.generated(lane),0)
            self.assertEqual([r['tasks'] for r in finished],[r['tasks'] for r in assignment.values()])
            self.assertTrue(all(r['count']==6 for r in finished))

    def test_reference_metrics_pair_on_seed_mode_and_scene(self):
        from .reference_comparison import paired_rows,ALL_WEIGHTS
        allrows=[dict(pair='k',mode='normal',seed=42,model=g,psnr=w) for g,w in ALL_WEIGHTS.items()]
        old=[r for r in allrows if r['model'] not in WEIGHTS];new=[r for r in allrows if r['model'] in WEIGHTS]
        rows=paired_rows(new,old,'generation',[('psnr','psnr')])
        self.assertEqual(len(rows),30)
        self.assertEqual(next(r['psnr'] for r in rows if r['contrast']=='W50-W10'),40.)
        with self.assertRaises(AssertionError):paired_rows(new,old+old[:1],'generation',[('psnr','psnr')])
        with self.assertRaises(KeyError):paired_rows(new[:-1],old,'generation',[('psnr','psnr')])

    def test_wrapper_preserves_original_allowlist_and_activates_before_worker(self):
        from . import gs_entry
        calls=[]
        with patch.object(gs_entry,'configure',lambda:calls.append('git')),patch.object(gs_entry,'activate',lambda:calls.append('sm80')), \
             patch.object(gs_entry.runpy,'run_module',lambda *a,**k:calls.append(a[0])),patch.object(gs_entry.sys,'argv',['entry','--mode','gs','--lane','0']):
            gs_entry.main()
        self.assertEqual(calls,['git','sm80','scripts.gsfixer_multimode_extreme_weights_20261025.worker'])

    def test_dispatch_caps_pending_and_running_across_all_stage_types(self):
        from . import controller as c
        for prior in ([], [dict(gpu=True,status='RUNNING'),dict(gpu=True,status='PENDING')]):
            with tempfile.TemporaryDirectory() as d:
                obj=object.__new__(c.Controller);obj.run=Path(d);obj.state=Path(d)
                obj.protocol_hash='fixture';obj.check_identity=lambda:None
                obj.live_jobs=lambda:{};obj.reconcile=lambda rows,live:None
                obj.live_quota=lambda:dict(submit_limit=50,gpu_limit=4)
                obj.forecast_block=lambda rows,states:None
                names=['train_1','train_2','generate_0','generate_1','gs_0','gs_1','sensitivity']
                obj.manifest=dict(cap_gpu_seconds=129600,stages=[dict(name=n,gpu=True) for n in names])
                c.write(obj.state/'jobs.json',[dict(r,wall_seconds=7200) for r in prior])
                submitted=[]
                def submit(stage,rows):
                    submitted.append(stage['name'])
                    rows.append(dict(gpu=True,status='PENDING',wall_seconds=7200))
                    return 'SUBMITTED'
                obj.submit=submit
                with patch.object(c,'stage_states',lambda *a,**kw:({n:'READY' for n in names},{})):
                    status,active=obj.tick()
                self.assertEqual(len(submitted),4-len(prior))
                self.assertTrue(active)
                self.assertEqual(status,'RUNNING_OR_QUEUED')

if __name__=='__main__':unittest.main()
