"""Read-only native i3dgs camera/render validation; no training or submission.

Reference: pristine SceneModel.from_scene, metadata Rt, stock projection,
update_cut_for_test and native render. Project: real I3DGSEvaluator.frame,
with a transparent render hook capturing float RGB. Async cut stability is
measured, not assumed; no external locks, monkeypatched cuts or model updates.
This checks saved-model geometry rendering only, never learned exposure.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from scripts.validation_stage01.camera_checks import (
    SCENES, difference, digest_file, fresh_output, read_json,
    reference_camera, reference_colmap, write_json,
)

COMMIT = "cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42"
BASE = ROOT / "runs/validation_stage01_20261007"
CPU = BASE / "stage1_i3dgs_cpu"
GPU = BASE / "stage1_i3dgs_gpu"
SOURCE_FILES = ["p4/part2/evaluation.py", "p4/geometry.py",
                "scripts/validation_stage01/camera_checks.py"]


def criteria():
    return {"schema_version": 1, "case_selection": "3 required scenes x full/sparse; lexicographically middle native TRAIN keyframe",
            "native_commit": COMMIT, "render_tau": 1.0, "near": .01, "far": 10000.,
            "cpu_K_max_abs": 1e-10, "cpu_pose_scaled_max_abs": float(64*np.finfo(np.float32).eps),
            "gpu_matrix_scaled_max_abs": float(64*np.finfo(np.float32).eps),
            "gpu_pixels_max_abs": .001, "gpu_rgb_max_abs": 2/255, "gpu_rgb_rmse": .1/255,
            "repeat_rgb_max_abs": 1e-6, "repeat_rgb_rmse": 1e-7,
            "thread_join_timeout_seconds": 30,
            "basis": "Matrix bound: 64 float32 eps; projection 0.001 pixel. Independent fp32/fov arithmetic allows 2 uint8 levels maximum and 0.1 level RMS; same-path repeats require float32-level stability. Fixed before reading RGB differences.",
            "exposure_scope": "EXCLUDED: native metadata does not save trained colour_corr; from_json initializes identity; no exposure compensation/fitting is invoked.",
            "async_policy": "No outside lock or cut monkeypatch. Call official update_cut_for_test then render; join finitely and compare active-cut ID hashes before/after. If changed, geometry parity is INCONCLUSIVE_ASYNC_CUT.",
            "nonleaf_policy": "Zero nonleaf nodes certifies only the saved static leaf case; never general hierarchical-camera switching.",
            "cold_async_policy": "First project frame before synchronous cut convergence is descriptive evidence, not a projection-only pass/fail gate.",
            "no_test_RGB": True, "no_reference_poses": True, "no_optimizer": True}


def sources():
    return {name: digest_file(ROOT/name) for name in SOURCE_FILES}


def vendor_identity(vendor):
    commit = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(vendor), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if commit != COMMIT or changed:
        raise ValueError("Native i3dgs reference must be the pristine locked commit")
    paths = ["scene/scene_model.py", "scene/scene_model_renderer.py", "scene/scene_model_evaluation.py",
             "scene/hierarchy_cut.py", "scene/hierarchy_io.py", "scene/keyframe.py", "utils.py"]
    return {"commit": commit, "sources": {name:digest_file(vendor/name) for name in paths}}


def hierarchy_counts(path):
    import meshio
    mesh = meshio.read(path)
    fields = sorted(name for name in mesh.point_data if name.startswith("child_"))
    if not fields:
        raise ValueError("Expected complete native hierarchy PLY, not exported bridge/leaf PLY")
    children = np.column_stack([np.asarray(mesh.point_data[name]).reshape(-1) for name in fields])
    parent = np.asarray(mesh.point_data["parent"]).reshape(-1)
    return {"nodes":len(mesh.points), "nonleaf_nodes":int(np.any(children >= 0, axis=1).sum()),
            "leaf_nodes":int(np.all(children < 0, axis=1).sum()), "root_nodes":int((parent < 0).sum()),
            "children_fields":fields}


def cpu_checks(args):
    output = fresh_output(args.output or CPU, CPU)
    frozen = criteria()
    write_json(output/"criteria.json", frozen)  # Written before model inspection.
    report = {"status":"running", "all_passed":False, "cases":[], "script_sha256":digest_file(__file__),
              "criteria_sha256":digest_file(output/"criteria.json"), "implementation_sha256":sources(),
              "vendor":vendor_identity(args.vendor), "scope":"static native metadata/export and hierarchy inventory"}
    write_json(output/"summary.json", report)
    for scene in SCENES:
        for setting in ["full", "sparse"]:
            run=args.runs_root/scene/setting
            manifest=read_json(run/"input_manifest.json")
            if manifest['split']!='train' or manifest['diagnostic'] or manifest.get('reference_poses_used'):
                raise ValueError("Expected completed formal train-only native run")
            native=read_json(run/"native_complete.json")
            if native['status']!='complete':
                raise ValueError("Native model is incomplete")
            for name,digest in native['model_sha256'].items():
                if Path(name).is_absolute() or '..' in Path(name).parts or digest_file(run/'model'/name)!=digest:
                    raise ValueError("Native saved model differs from completion evidence")
            meta=read_json(run/'model/metadata.json');config=meta['config'];width,height=config['width'],config['height']
            cameras,images=reference_colmap(run/'dataset/sparse/0')
            train={frame['name']:frame for frame in manifest['frames']}
            pose_errors=[];k_errors=[]
            for keyframe in meta['keyframes']:
                name=keyframe['info']['name']
                if name not in train or keyframe['info'].get('is_test') or 'gt_Rt' in keyframe['info']:
                    raise ValueError("Native metadata contains nontraining/GT information")
                item=images[name]; cam=cameras[item['camera_id']]
                reference=np.asarray(keyframe['Rt'],dtype=np.float64)
                pose_errors.append(difference(reference_camera(item['q'],item['t'])[2],reference))
                f=keyframe.get('f',config['f']);k=np.array([[f,0,width/2],[0,f,height/2],[0,0,1.]])
                k_errors.append(difference(cam['K'],k))
            selected=sorted(meta['keyframes'],key=lambda row:row['info']['name'])[len(meta['keyframes'])//2]
            name=selected['info']['name'];actual_rgb=run/'input/images'/name
            if digest_file(actual_rgb)!=train[name]['sha256']:
                raise ValueError("Selected keyframe RGB differs from train-only input receipt")
            item=images[name];calibration=cameras[item['camera_id']]
            inventory=hierarchy_counts(run/'model/hierarchy.ply')
            gates={'all_export_poses_match_native':all(e['scaled_max_abs']<=frozen['cpu_pose_scaled_max_abs'] for e in pose_errors),
                   'all_export_K_match_native_plus_half_pixel':all(e['max_abs']<=frozen['cpu_K_max_abs'] for e in k_errors),
                   'selected_f_matches_global_native_f':abs(selected.get('f',config['f'])-config['f'])<=frozen['cpu_K_max_abs'],
                   'RGB_dimensions':Image.open(actual_rgb).size==(width,height),
                   'same_exported_camera_set':set(images)=={row['info']['name'] for row in meta['keyframes']}}
            case={'scene':scene,'setting':setting,'image_name':name,'keyframe_index':meta['keyframes'].index(selected),
                  'width':width,'height':height,'metadata_Rt':selected['Rt'],'f':config['f'],
                  'native_integer_center':[(width-1)/2,(height-1)/2],
                  'exported_boundary_K':calibration['K'].tolist(),'train_RGB_sha256':train[name]['sha256'],
                  'model_sha256':native['model_sha256'],'metadata_sha256':digest_file(run/'model/metadata.json'),
                  'hierarchy':inventory,'nonleaf_coverage':inventory['nonleaf_nodes']>0,
                  'export_pose_max_scaled_abs':max(e['scaled_max_abs'] for e in pose_errors),
                  'export_K_max_abs':max(e['max_abs'] for e in k_errors),
                  'colour_corr_saved':any('colour_corr' in row or 'color_corr' in row for row in meta['keyframes']),
                  'gates':gates,'passed':all(gates.values())}
            report['cases'].append(case);write_json(output/scene/setting/'summary.json',case)
            write_json(output/'summary.json',report)
            print(scene,setting,'passed=',case['passed'],'hierarchy=',inventory,flush=True)
    report.update(status='complete',all_passed=all(case['passed'] for case in report['cases']),
                  nonleaf_cases=sum(case['nonleaf_coverage'] for case in report['cases']))
    write_json(output/'summary.json',report)
    return report


def join_update(scene, seconds):
    thread=scene.hierarchy.update_thread
    if thread is not None and thread.is_alive():
        thread.join(timeout=seconds)
        if thread.is_alive():
            raise TimeoutError("Native hierarchy update did not finish within the fixed join bound")


def cut(scene):
    values=scene.hierarchy.active_gaussians['id_in_hierarchy']['val'][:scene.hierarchy.active_gaussians_count]
    ids=values.detach().cpu().numpy().astype(np.int64)
    import hashlib
    return {'active_count':len(ids),'ordered_ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
            'set_ids_sha256':hashlib.sha256(np.sort(ids).tobytes()).hexdigest()}


def settle(scene,center,frozen):
    join_update(scene,frozen['thread_join_timeout_seconds'])
    scene.hierarchy.update_cut_for_test(center,frozen['render_tau'])
    first=cut(scene)
    scene.hierarchy.update_cut_for_test(center,frozen['render_tau'])
    second=cut(scene)
    return {'first':first,'second':second,'fixed_point_observed':first==second}


def gpu_checks(args):
    frozen=read_json(args.criteria);cpu=read_json(args.criteria.parent/'summary.json')
    if frozen!=criteria() or not cpu.get('all_passed') or cpu['criteria_sha256']!=digest_file(args.criteria):
        raise ValueError("Require successful unchanged predeclared CPU evidence")
    if cpu['script_sha256']!=digest_file(__file__) or cpu['implementation_sha256']!=sources():
        raise ValueError("Validation or project sources changed after CPU checks")
    if vendor_identity(args.vendor)!=cpu['vendor']:
        raise ValueError("Native vendor changed after CPU checks")
    output=fresh_output(args.output or GPU,GPU);write_json(output/'criteria.json',frozen)
    report={'status':'running','all_passed':False,'cases':[],'script_sha256':digest_file(__file__),
            'criteria_sha256':digest_file(args.criteria),'implementation_sha256':sources(),'vendor':cpu['vendor'],
            'exposure_validation':False,'model_updated':False,'heldout_RGB_accessed':False,'reference_pose_accessed':False,
            'reference_path':'SceneModel.from_scene + metadata Rt + native stock projection + update_cut_for_test + render',
            'reference_uses_p4_conversion':False,'outside_locks_used':False}
    write_json(output/'summary.json',report);started=time.perf_counter()
    try:
        if any(name in sys.modules for name in ('scene','utils')):
            raise RuntimeError("Run native i3dgs in a fresh process, separate from 3DGS validation")
        sys.path.insert(0,str(args.vendor));torch=importlib.import_module('torch')
        if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):
            raise RuntimeError("Requires an allocated HPC A40")
        SceneModel=importlib.import_module('scene.scene_model').SceneModel
        from p4.part2.evaluation import I3DGSEvaluator
        to_np=lambda tensor:tensor.detach().cpu().numpy()
        report.update(torch=str(torch.__version__),device=torch.cuda.get_device_name(0))
        for static in cpu['cases']:
            scene_name,setting=static['scene'],static['setting'];run=args.runs_root/scene_name/setting
            for name,digest in static['model_sha256'].items():
                if digest_file(run/'model'/name)!=digest:
                    raise ValueError("Model changed after static checks")
            width,height=static['width'],static['height'];w2c=np.asarray(static['metadata_Rt'],dtype=np.float64)
            pose=torch.tensor(w2c,dtype=torch.float32,device='cuda').T.contiguous()
            center=-(pose[:3,:3]@pose[3,:3])
            truth=np.asarray(Image.open(run/'input/images'/static['image_name']).convert('RGB')).copy()
            native=SceneModel.from_scene(str(run/'model'),SimpleNamespace(render_tau=1.0))
            reference_projection=to_np(native.projection_matrix).copy()
            identity=np.eye(3,4);loaded_identity=all(np.allclose(to_np(k.colour_corr),identity,atol=0,rtol=0) for k in native.keyframes)
            reference_settle=settle(native,center,frozen)
            before=cut(native)
            with torch.no_grad():
                reference=to_np(native.render(width,height,pose,1.0)['render'].clamp(0,1))
            join_update(native,frozen['thread_join_timeout_seconds']);after=cut(native)
            with torch.no_grad():
                repeated=to_np(native.render(width,height,pose,1.0)['render'].clamp(0,1))
            join_update(native,frozen['thread_join_timeout_seconds']);after_repeat=cut(native)
            reference_repeat=difference(reference,repeated)
            del native;gc.collect();torch.cuda.empty_cache()
            evaluator=I3DGSEvaluator(run/'model')
            original_render=evaluator.scene.render;captured={}
            def capture(*positional,**keywords):
                result=original_render(*positional,**keywords)
                captured['RGB']=to_np(result['render'].clamp(0,1))
                return result
            evaluator.scene.render=capture  # Transparent output capture; native function and arguments unchanged.
            target={'K_colmap':static['exported_boundary_K'],'width':width,'height':height,'model_w2c':static['metadata_Rt']}
            cold_before=cut(evaluator.scene)
            evaluator.frame(target,truth);cold=captured['RGB'].copy()
            join_update(evaluator.scene,frozen['thread_join_timeout_seconds']);cold_after=cut(evaluator.scene)
            project_settle=settle(evaluator.scene,center,frozen);project_before=cut(evaluator.scene)
            evaluator.frame(target,truth);project=captured['RGB'].copy()
            join_update(evaluator.scene,frozen['thread_join_timeout_seconds']);project_after=cut(evaluator.scene)
            evaluator.frame(target,truth);project_again=captured['RGB'].copy()
            join_update(evaluator.scene,frozen['thread_join_timeout_seconds']);project_after_repeat=cut(evaluator.scene)
            projection=to_np(evaluator.scene.projection_matrix)
            probes=np.array([[-.5,-.3,2.],[.2,.4,3.],[1.1,-.4,5.],[0,0,1.]])
            points=torch.tensor(np.column_stack([probes,np.ones(len(probes))]),device='cuda',dtype=torch.float32)
            pixels=lambda matrix:to_np((((points@torch.tensor(matrix,device='cuda'))[:,:2]/(points@torch.tensor(matrix,device='cuda'))[:,3:4]+1)*torch.tensor([width,height],device='cuda')-1)/2)
            expected=np.column_stack([static['f']*probes[:,0]/probes[:,2]+(width-1)/2,
                                      static['f']*probes[:,1]/probes[:,2]+(height-1)/2])
            geometry=difference(project,reference);proj_stats=difference(projection,reference_projection)
            proj_pixels=difference(pixels(projection),expected);ref_pixels=difference(pixels(reference_projection),expected)
            repeat=difference(project,project_again)
            stable=(before==after==after_repeat==project_before==project_after==project_after_repeat
                    and reference_settle['fixed_point_observed'] and project_settle['fixed_point_observed'])
            gates={'same_stable_cut':stable,'native_repeat_stable':reference_repeat['max_abs']<=frozen['repeat_rgb_max_abs'] and reference_repeat['rmse']<=frozen['repeat_rgb_rmse'],
                   'project_repeat_stable':repeat['max_abs']<=frozen['repeat_rgb_max_abs'] and repeat['rmse']<=frozen['repeat_rgb_rmse'],
                   'projection_matrix':proj_stats['scaled_max_abs']<=frozen['gpu_matrix_scaled_max_abs'],
                   'projection_pixels':max(proj_pixels['max_abs'],ref_pixels['max_abs'])<=frozen['gpu_pixels_max_abs'],
                   'geometry_RGB':geometry['max_abs']<=frozen['gpu_rgb_max_abs'] and geometry['rmse']<=frozen['gpu_rgb_rmse'],
                   'loaded_colour_corr_identity':loaded_identity}
            case={**static,'reference_projection_T':reference_projection.tolist(),'project_projection_T':projection.tolist(),
                  'reference_settle':reference_settle,'project_settle':project_settle,'reference_cut_before':before,
                  'reference_cut_after':after,'reference_cut_after_repeat':after_repeat,'project_cut_before':project_before,
                  'project_cut_after':project_after,'project_cut_after_repeat':project_after_repeat,
                  'cold_async_cut_before':cold_before,'cold_async_cut_after':cold_after,
                  'cold_async_vs_converged_reference_RGB':difference(cold,reference),
                  'converged_project_vs_reference_RGB':geometry,'native_repeat_RGB':reference_repeat,'project_repeat_RGB':repeat,
                  'projection_matrix_difference':proj_stats,'native_projection_vs_analytic_pixels':ref_pixels,
                  'project_projection_vs_analytic_pixels':proj_pixels,'gates':gates,'passed':all(gates.values()),
                  'status':'PASS' if all(gates.values()) else 'INCONCLUSIVE_ASYNC_CUT' if not stable else 'FAIL',
                  'validity_scope':'saved nonleaf model at one stable cut' if static['nonleaf_coverage'] else 'saved leaf-only model; general hierarchy switching untested',
                  'exposure_validated':False}
            folder=output/scene_name/setting;folder.mkdir(parents=True)
            for tag,value in [('native_stock_converged',reference),('project_cold_async',cold),('project_converged',project)]:
                if not np.isfinite(value).all():
                    raise ValueError("Nonfinite RGB")
                Image.fromarray(np.rint(value.transpose(1,2,0)*255).astype(np.uint8)).save(folder/(tag+'.png'))
            write_json(folder/'summary.json',case);report['cases'].append(case);write_json(output/'summary.json',report)
            print(scene_name,setting,case['status'],geometry,'nonleaf=',static['hierarchy']['nonleaf_nodes'],flush=True)
            del evaluator,original_render,capture,captured,pose,center,points
            gc.collect();torch.cuda.empty_cache()
        report.update(status='complete',all_passed=all(case['passed'] for case in report['cases']),
                      nonleaf_cases=sum(case['nonleaf_coverage'] for case in report['cases']),elapsed_seconds=time.perf_counter()-started)
        write_json(output/'summary.json',report)
        return report
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error),elapsed_seconds=time.perf_counter()-started)
        write_json(output/'summary.json',report)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['cpu','gpu'],default='cpu')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--runs-root',type=Path,default=ROOT/'runs/part2')
    parser.add_argument('--vendor',type=Path,default=ROOT/'vendor/i3dgs')
    parser.add_argument('--criteria',type=Path,default=CPU/'criteria.json')
    args=parser.parse_args();result=cpu_checks(args) if args.mode=='cpu' else gpu_checks(args)
    print({'status':result['status'],'all_passed':result['all_passed'],'cases':len(result['cases']),
           'nonleaf_cases':result.get('nonleaf_cases')})
    return 0 if result['all_passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
