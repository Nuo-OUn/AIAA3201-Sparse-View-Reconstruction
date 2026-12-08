"""Run unchanged native training statements, with full-state/whole-clip boundaries."""
import argparse
import copy
import importlib.util
import math
import signal
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np
import torch
from .common import *

def native_module(case,output):
    environment()
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v1.entry import activate
    configure();activate()
    sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(SOURCE/'gsfixer/vggt'))
    spec=importlib.util.spec_from_file_location('consistency_gs_native_train',SOURCE/'train.py')
    native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
    argv=read(RUN/'planning/native_template.json')['argv'][:]
    replacements={'--data_dir':case['dataset'],'--data_factor':'1','--sparse_view':str(len(case['splits']['train_registered'])),
                  '--save_dir':str(output/'native_temporary')}
    for flag,value in replacements.items():argv[argv.index(flag)+1]=value
    old=sys.argv
    try:
        sys.argv=['native',*argv,'-m',str(output/'native_model')];args=native.config_args()
    finally:sys.argv=old
    assert args.iterations==30000 and args.position_lr_max_steps==30000 and args.lambda_reg==1
    assert not native.SPARSE_ADAM_AVAILABLE and not args.train_test_exp
    write(output/'resolved_arguments.json',dict(argv=argv,opt=vars(args.opt),pipe=vars(args.pipe),dataset=vars(args.dataset)))
    return native,args

def run(task,probe=False):
    from scripts.gsfixer_reproduction_20261012.runtime import runner
    from scripts.gsfixer_reproduction_20261012.runtime.state import capture_gaussians,rng_state,restore_rng
    from scripts.gsfixer_multimode_reconstruction_20261023.common import equal_state
    from .scene import Scene,import_parent,info
    from .evaluation import camera_probe,evaluate
    verify_freeze();started=time.monotonic();torch.set_num_threads(4)
    assert os.environ.get('SLURM_JOB_ID') and 'A800' in torch.cuda.get_device_name()
    assert torch.cuda.device_count()==1
    case=next(c for c in read(RUN/'planning/cases.json') if c['task']==task)
    plan=read(RUN/'planning/scenes.json')[case['scene']];output=RUN/'cases'/task;output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'runtime.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    native,args=native_module(plan,output)
    native.safe_state(True)
    manager=object.__new__(native.TrainManager);manager.args=args;manager.tb_writer=None;manager.extrapolator=None
    manager.scene=Scene(args,plan,output);manager.init_constants();manager.init_ema_log()
    pairing=import_parent(manager.scene,plan,args)
    provenance=dict(source_sha256=read(RUN/'planning/source_freeze.json')['native_sha256'],
                    protocol_sha256=digest(RUN/'protocol.json'),case=case,plan_sha256=digest(RUN/'planning/scenes.json'),
                    source_freeze_sha256=digest(RUN/'planning/source_freeze.json'),models=read(RUN/'planning/models.json')[case['model']])
    options=SimpleNamespace(output_run=output,max_seconds=float(os.environ.get('CGS_SOFT_SECONDS','13200')),
         hard_stop_seconds=float(os.environ.get('CGS_HARD_SECONDS','14160')),checkpoint_margin_seconds=150,
         estimated_clip_seconds=500,clip_safety_factor=1.3,stop_after_updates=0)

    class Runtime(runner.Continuation):
        def save(self,reason):
            ptr=super().save(reason)
            if self.state['iteration'] in (7000,17000,27000,30000):
                write(self.root/'milestones'/f"{self.state['iteration']}_{reason}.json",ptr)
            return ptr
        def generation_pose(self,outpaint,round_index):
            value=np.asarray(plan['paths'][round_index]);self.state['generation']['random_pose']=value
            return value
        def iteration_boundary(self,iteration,observed=None):
            assert torch.isfinite(observed['total_loss']).all(), 'Nonfinite native loss'
            for name in ('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity'):
                if iteration<=7008 or iteration%100==0:
                    assert torch.isfinite(getattr(manager.scene.gaussians,name)).all(),name
            if 7000<iteration<30000:
                expected=math.sin((iteration-7000)/23000*math.pi)
                assert abs(float(observed['reg_weight'])-expected)<1e-12
            super().iteration_boundary(iteration,observed)
            if iteration%1000==0:self.save('periodic_training')
            if iteration in (17000,27000,30000):
                ptr=self.save('fixed_evaluation_endpoint');evaluate(manager,plan,output,iteration,ptr)
                self.last_training_boundary=time.monotonic()
            if probe and iteration==7008 and not (output/'cold_restore_pass.json').exists():
                ptr=self.save('formal_eight_update_cold_probe')
                write(output/'probe_saved.json',dict(status='PASS',checkpoint=ptr,iteration=7008,pid=os.getpid()))
                raise ColdProbe()
        def clip_boundary(self,start_index):
            # Original float RGB cache and all corresponding native cameras are retained.
            before=self.state['generation']['next_clip']
            try:super().clip_boundary(start_index)
            finally:
                gen=self.state['generation']
                if gen['next_clip']>before:
                    ptr=self.state['clips'][-1]
                    from torchvision.io import write_video
                    rgb=torch.stack([row['image'] for row in manager.scene.regset.data[self.last_regset_size:]])
                    assert tuple(rgb.shape)==(49,480,720,3) and torch.isfinite(rgb).all()
                    video=output/'videos'/f"r{gen['round']}_c{gen['next_clip']-1}.mp4";video.parent.mkdir(exist_ok=True)
                    write_video(str(video),(rgb*255).round().to(torch.uint8).cpu(),fps=8,video_codec='libx264',options={'crf':'12'})
                    write(output/'clip_receipts'/f"r{gen['round']}_c{gen['next_clip']-1}.json",dict(status='PASS',clip=ptr,
                          parent=gen['parent_model_checkpoint'],model=case['model'],adapter=provenance['models'],frames=49,video=pointer(video)))
        def generate(self):
            # Construct diffusion only after camera/state gates pass, and keep it
            # across rounds. The no-grad feature extraction is the prior verified guard.
            if manager.extrapolator is None:
                preserved=rng_state()
                from scripts.gsfixer_reproduction_20261012.adapter.generation_memory_v3 import install
                install(native);manager.extrapolator=native.GSFixer(args)
                if case['model']!='G0':
                    from scripts.tracegs_reproduction_20261021 import adapters as ad
                    ptr=provenance['models']['adapter'];saved=torch.load(checked(ptr),map_location='cpu',weights_only=False)
                    assert saved['group']==case['model'] and saved['completed_updates']==960
                    model=manager.extrapolator.pipeline.transformer
                    injection=ad.install(model,seed=provenance['models']['training_seed']);assert injection['target_count']==336
                    ad.load_role(model,'warm',saved['adapter_state']);ad.activate(model,'warm');model.requires_grad_(False)
                    assert equal_state(saved['adapter_state'],ad.export_role(model,'warm'))
                    write(output/'loaded_generator.json',dict(status='PASS',adapter=ptr,injection=injection,all_frozen=True))
                else:write(output/'loaded_generator.json',dict(status='PASS',adapter=None,original=True))
                restore_rng(preserved)
            super().generate()

    runtime=Runtime(manager,native,options,provenance,started)
    restored=runtime.restore()
    if restored:
        manager.scene.real_draw=runtime.state['iteration']
        saved=torch.load(checked(runtime.latest),map_location='cpu',weights_only=False)
        assert equal_state(saved['gaussians'],capture_gaussians(manager.scene.gaussians))
        assert equal_state(saved['rng'],rng_state())
        for key in ('trainloader','renderloader','valloader'):
            assert equal_state(saved['loaders'][key],getattr(manager.scene,key).state_dict())
        assert equal_state(saved['regset'],manager.scene.regset.state_dict(include_data=False))
        rec=dict(status='PASS',iteration=runtime.state['iteration'],checkpoint=runtime.latest,gaussian_adam_rng_loaders_cache_exact=True,pid=os.getpid())
        write(output/'restores'/f"{os.environ['SLURM_JOB_ID']}_{os.getpid()}.json",rec)
        if (output/'probe_saved.json').exists() and runtime.state['iteration']==7008:
            assert read(output/'probe_saved.json')['pid']!=os.getpid();write(output/'cold_restore_pass.json',rec)
        del saved
    else:
        runtime.state.update(iteration=7000,phase='generation',schedule_index=0,
               generation=dict(round=0,next_clip=0,random_pose=None,parent_model_checkpoint=None),
               optimizer_updates=pairing['parent_native_updates'])
        camera_probe(manager,plan,output)
        write(output/'initial_pairing.json',dict(status='PASS',**pairing,provenance=provenance))
        ptr=runtime.save('imported_common_7k');evaluate(manager,plan,output,7000,ptr)
    # This temporary real-only check runs before the first expensive video,
    # even when recovering an interrupted initial gate. Restore every state
    # afterward; it is not a formal update or generated-supervision test.
    if not (output/'native_update_gate.json').exists():
        assert runtime.state['iteration']==7000 and not runtime.state['clips']
        before=torch.load(checked(runtime.latest),map_location='cpu',weights_only=False)
        observations=[];callback=manager._p4_iteration_boundary
        def gate_boundary(step,values):
            assert torch.isfinite(values['total_loss']).all()
            assert all(torch.isfinite(p).all() for pg in manager.scene.gaussians.optimizer.param_groups for p in pg['params'])
            observations.append(dict(iteration=step,loss=float(values['total_loss'].detach())))
        manager._p4_iteration_boundary=gate_boundary;args.repair=False
        try:manager.train(7000,7008)
        finally:args.repair=True;manager._p4_iteration_boundary=callback
        assert len(observations)==8
        runtime.restore();manager.scene.real_draw=7000
        assert equal_state(before['gaussians'],capture_gaussians(manager.scene.gaussians))
        assert equal_state(before['rng'],rng_state())
        write(output/'native_update_gate.json',dict(status='PASS',temporary_updates=8,formal_updates=0,
              restored_original_gaussian_adam_rng=True,observations=observations))
        del before
    for sig in (signal.SIGUSR1,signal.SIGTERM):signal.signal(sig,lambda *a:setattr(runtime,'stop_requested',True))
    try:
        runtime.run()
    except ColdProbe:return 76
    except runner.SegmentComplete:return 75
    finally:
        if runtime.scalar_stream:runtime.scalar_stream.close()
    assert runtime.state['iteration']==30000 and runtime.state['optimizer_updates']-pairing['parent_native_updates']==22999
    assert len(runtime.state['completed_clip_seconds'])==21
    assert (output/'cold_restore_pass.json').exists()
    evaluations=[pointer(output/'evaluation'/str(i)/'complete.json') for i in (7000,17000,27000,30000)]
    final=read(output/'selected_model.json');write(output/'complete.json',dict(status='PASS',case=case,iteration=30000,
        new_optimizer_step_calls=22999,native_final_no_step=True,clips=21,selected_model=pointer(output/'selected_model.json'),
        actual_adam_steps={pg['name']:float(manager.scene.gaussians.optimizer.state[pg['params'][0]]['step']) for pg in manager.scene.gaussians.optimizer.param_groups},
        checkpoint=runtime.latest,evaluations=evaluations,protocol_sha256=digest(RUN/'protocol.json'),utc=utc(),
        training_seconds=final['training_elapsed_seconds'],generation_seconds=final['generation_elapsed_seconds']))
    return 0

class ColdProbe(Exception):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--probe',action='store_true');a=p.parse_args()
    try:code=run(a.task,a.probe)
    except BaseException as e:
        write(RUN/'cases'/a.task/'failures'/f"{os.environ.get('SLURM_JOB_ID')}_{os.getpid()}.json",dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()));raise
    raise SystemExit(code)
