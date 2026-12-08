"""Allocated preparation adapter for fixed 3/6/9-view scene namespaces.

Import/check are CPU-only. Runtime never submits jobs. It reuses the historical
canonicalizer, geometry initialization, native p4/GS optimizer and diffusion
condition encoder. Geometry thresholds are unchanged; failed scenes remain
blocked. A preparation completion is not a formal 30k result.
"""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from types import SimpleNamespace
from scale399_plan import campaign_root as approved_campaign_root

VIEWS = (3, 6, 9)
GPU_STAGES = ("sparse7k", "parentplan", "p4probe", "nativeparent", "nativeimport", "render", "conditions")


def resolve_scene(scenes, scene):
    if scene in scenes:return scenes[scene]
    matching=[r for r in scenes.values() if r.get('capture')==scene]
    if len(matching)!=1:raise ValueError('Unrecognized physical scene identity: '+scene)
    return matching[0]


def materialize_spec(scene, view, account, campaign_root, inputs):
    """Build a complete stage spec from pinned roots/artifacts, no writes.

    inputs requires pointer dictionaries: camera_splits, source_freeze,
    runtime_knn and an exact task_id. Optional project_root/python/p4_python
    override only runtime locations. Authorization is supplied later by the
    SCALE399_EXECUTION_AUTHORIZATION environment variable, avoiding a circular
    spec/auth hash. Its preparation_specs must contain the exact spec fileSHA.
    All callers use the same scene/view namespace and returned completion path.
    """
    if any(k not in inputs for k in ('camera_splits','source_freeze','runtime_knn','task_id')):
        raise ValueError('Missing pinned preparation artifact')
    manifest=read(checked(inputs['camera_splits']))['scenes']
    record=resolve_scene(manifest,scene)
    root=PurePosixPath(campaign_root);project=PurePosixPath(inputs.get('project_root',f'/hpc2hdd/home/{account}/project/Project_4'))
    spec=dict(account=account,scene=scene,view=view,role=record['role'],seed=43,task_id=inputs['task_id'],
        run=str(root/'preparation'/scene/('v'+str(view))),canonical_root=str(root/'canonical_shared'),
        project_root=str(project),python=str(inputs.get('python',project/'envs/gsfixer_20261012/bin/python')),
        p4_python=str(inputs.get('p4_python',project/'envs/part1/bin/python')),maximum_training_paths=8,
        **{k:inputs[k] for k in ('camera_splits','source_freeze','runtime_knn')})
    validate_spec(spec)
    return spec


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pointer(path):
    p = Path(path)
    return dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)


def checked(ptr):
    p = Path(ptr["path"])
    if p.stat().st_size != ptr["bytes"] or sha(p) != ptr["sha256"]:
        raise ValueError("Artifact identity changed: " + str(p))
    return p


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def validate_spec(spec):
    if spec["account"] not in ("owner_a", "owner_b") or spec["view"] not in VIEWS:
        raise ValueError("Unapproved account/view")
    if spec["role"] not in ("train", "test", "ood") or spec.get("seed", 43) != 43:
        raise ValueError("Invalid role/seed")
    if spec.get("maximum_training_paths", 8) != 8:
        raise ValueError("The historical maximum eight paths is frozen")
    home = PurePosixPath("/hpc2hdd/home") / spec["account"]
    run = PurePosixPath(spec["run"])
    remote_paths=('run','canonical_root','project_root','python','p4_python')
    for field in remote_paths:
        value=spec.get(field)
        if value is not None and ('\\' in value or '..' in PurePosixPath(value).parts or not PurePosixPath(value).is_absolute()):
            raise ValueError('Runtime locations must be absolute canonical POSIX paths: '+field)
    approved=PurePosixPath(approved_campaign_root(spec['account']))
    isolated=(run.is_relative_to(approved) if spec['account']=='owner_b' else
        run.is_relative_to(home/'exp/ConsistencyGS') and 'scale399' in str(run))
    if not isolated:
        raise ValueError("Preparation must use an isolated scale399 namespace")
    if spec['account']=='owner_b' and 'canonical_root' in spec and not PurePosixPath(spec['canonical_root']).is_relative_to(approved):
        raise ValueError('sbian canonical outputs must remain in its approved exchange subtree')
    if run.name != "v" + str(spec["view"]):
        raise ValueError("Each view must have an independent output namespace")
    return run


def transform_publisher(source, view):
    """Parameterize ONLY the sparse-reference count assertion, inverse checked."""
    if view not in VIEWS:
        raise ValueError("Unsupported view")
    tree = ast.parse(source)
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Compare) and
             ast.unparse(n) == "len(ids) == len(set(ids)) == 8"]
    if len(nodes) != 1:
        raise ValueError("Publisher geometry source contract changed")
    nodes[0].comparators[-1] = ast.Constant(view)
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree)
    inverse = copy.deepcopy(tree)
    match = [n for n in ast.walk(inverse) if isinstance(n, ast.Compare) and
             ast.unparse(n) == f"len(ids) == len(set(ids)) == {view}"]
    match[0].comparators[-1] = ast.Constant(8)
    if ast.dump(inverse, include_attributes=False) != ast.dump(ast.parse(source), include_attributes=False):
        raise ValueError("Unexpected geometry/scientific transformation")
    return result


def transform_canonicalizer(source):
    """Only share the immutable canonical RGB directory between view namespaces."""
    tree = ast.parse(source)
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and
             len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "out" and
             ast.unparse(n.value) == "RUN / 'canonical' / name"]
    if len(nodes) != 1:
        raise ValueError("Canonicalizer source contract changed")
    original = copy.deepcopy(nodes[0].value)
    nodes[0].value = ast.parse("CANONICAL_ROOT / name", mode="eval").body
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree)
    nodes[0].value = original
    if ast.dump(tree, include_attributes=False) != ast.dump(ast.parse(source), include_attributes=False):
        raise ValueError("Unexpected preprocessing transformation")
    return result


def transform_parent_count(source, first_two_count):
    """Parameterize receipt count from actual native paths, not assumed21clips."""
    if first_two_count <= 0:
        raise ValueError("Invalid native generation count")
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "native_parent")
    changed = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Compare) and ast.unparse(n) == "len(st['runtime']['completed_clip_seconds']) == 14":
            changed.append((n, "comparators", copy.deepcopy(n.comparators)))
            n.comparators = [ast.Constant(first_two_count)]
        elif isinstance(n, ast.keyword) and n.arg == "generated_clips" and isinstance(n.value, ast.Constant) and n.value.value == 14:
            changed.append((n, "value", copy.deepcopy(n.value)))
            n.value = ast.Constant(first_two_count)
    if len(changed) != 2:
        raise ValueError("Native data-parent count contract changed")
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree)
    for n, name, old in changed:
        setattr(n, name, old)
    if ast.dump(tree, include_attributes=False) != ast.dump(ast.parse(source), include_attributes=False):
        raise ValueError("Native data-parent science changed")
    return result


def transform_probe_split_source(source):
    """Preserve two real-input plus two heldout render probes for test splits."""
    tree=ast.parse(source)
    expression="plan['splits']['train_registered'][:2] + plan['splits']['validation'][:2]"
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.BinOp) and ast.unparse(n)==expression]
    if len(nodes)!=1:raise ValueError('Independent p4 probe source contract changed')
    old=copy.deepcopy(nodes[0].right)
    nodes[0].right=ast.parse("(plan['splits']['validation'] + plan['splits']['test'])[:2]",mode='eval').body
    ast.fix_missing_locations(tree);result=ast.unparse(tree);nodes[0].right=old
    if ast.dump(tree,include_attributes=False)!=ast.dump(ast.parse(source),include_attributes=False):
        raise ValueError('Independent renderer numerical code changed')
    return result


def full_evaluation_splits(record,view,canonical_rows,current_registered):
    """Join declared physical cameras, retaining the parent's real camera order."""
    if record['role'] not in ('test','ood'):raise ValueError('Training probe splits must remain unchanged')
    declared=record['views'][str(view)]
    by={r['camera_id']:r for r in canonical_rows}
    if len(by)!=len(canonical_rows):raise ValueError('Duplicate canonical physical camera ID')
    inputs=declared['input_camera_ids'];targets=declared['evaluation_camera_ids']
    if len(inputs)!=view or len(set(inputs))!=view or not targets or len(set(targets))!=len(targets) or set(inputs)&set(targets):
        raise ValueError('Frozen input/evaluation camera split invalid')
    if not (set(inputs)|set(targets))<=set(by):raise ValueError('Frozen evaluation physical camera is missing')
    current=[r['camera_id'] for r in current_registered]
    if len(current)!=view or set(current)!=set(inputs):raise ValueError('Native parent used different input photos')
    for camera_id in set(inputs)|set(targets):
        if by[camera_id].get('physical_camera_id')!=camera_id:raise ValueError('Physical camera identity was lost')
    return dict(train_registered=[by[i] for i in current],validation=[],test=[by[i] for i in targets])


def eligible_paths(rows, sparse_indices, mode_indices, maximum=8, distance_angle=None):
    """Same historical numeric gates, actual available reference pairs.

    Three sparse images permit at most three distinct endpoint pairs. Return
    all eligible paths up to eight, requiring at least one; never repeat a path
    merely to claim eight. There is no target RGB/metric selection here.
    """
    import numpy as np
    from camera_math import camera_distances
    n = len(rows)
    refs = list(sparse_indices)
    if len(refs) not in VIEWS or refs != sorted(set(refs)) or not refs or refs[-1] >= n:
        raise ValueError("Frozen input camera indices invalid")
    distance, angle = camera_distances(rows) if distance_angle is None else distance_angle
    candidates = []
    for a in range(len(refs)):
        for b in range(a + 1, len(refs)):
            ids = [refs[a]] + [i for i in range(refs[a] + 1, refs[b]) if i not in refs] + [refs[b]]
            if len(ids) < 60:
                continue
            ar = np.asarray([angle[x, y] for x, y in zip(ids, ids[1:])])
            dr = np.asarray([distance[x, y] for x, y in zip(ids, ids[1:])])
            if np.rad2deg(ar).max() > 45 or np.quantile(np.rad2deg(ar), .95) > 20 or np.quantile(dr, .95) > .6:
                continue
            checks = {}
            valid = True
            for mode, chosen in mode_indices(len(ids)).items():
                actual = [ids[i] for i in chosen]
                if len(actual) != 49 or len(set(actual)) != 49 or set(actual[1:-1]) & set(refs):
                    raise ValueError("Invalid mode real-camera identity or reference leakage")
                ma = max(float(np.rad2deg(angle[x, y])) for x, y in zip(actual, actual[1:]))
                mt = max(float(distance[x, y]) for x, y in zip(actual, actual[1:]))
                checks[mode] = dict(max_angle=ma, max_translation=mt)
                if ma > 60 or mt > 1.2:
                    valid = False
            if valid:
                candidates.append(dict(indices=ids, endpoints=[refs[a], refs[b]], span=[refs[a], refs[b]],
                    max_angle_deg=float(np.rad2deg(ar).max()), p95_angle_deg=float(np.quantile(np.rad2deg(ar), .95)),
                    p95_translation_normalized=float(np.quantile(dr, .95)), mode_checks=checks))
    if not candidates:
        raise ValueError("No admissible real49-frame path; retain scene and block, never replace/drop")
    available = len(candidates)
    usage = np.zeros(n)
    paths = []
    for _ in range(min(maximum, available)):
        chosen = min(candidates, key=lambda p: (-sum(usage[p['indices']] == 0), float(usage[p['indices']].mean()), len(p['indices']), p['span']))
        paths.append(chosen)
        usage[chosen['indices']] += 1
        candidates.remove(chosen)
    return dict(sparse_indices=refs, paths=paths, available_paths=available, actual_paths=len(paths),
                unique_camera_coverage=int((usage > 0).sum()), camera_use_histogram=np.bincount(usage.astype(int)).tolist(),
                original_capture_cameras=n, retained_capture_cameras=n,
                selection="Fixed declared3/6/9 inputs; same legacy geometric thresholds; up to8 distinct eligible paths")


def _compiled_module(module, transformed_source):
    namespace = module.__dict__
    tree = ast.parse(transformed_source)
    # Execute definitions/imports only; never trigger an existing __main__.
    tree.body = [n for n in tree.body if not isinstance(n, ast.If) or ast.unparse(n.test) != "__name__ == '__main__'"]
    exec(compile(tree, module.__file__, "exec"), namespace)
    return module


def verify_runtime(spec, gpu=False):
    run = Path(validate_spec(spec))
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Prepared runtime action requires a later authorized allocation")
    auth_path=os.environ.get('SCALE399_EXECUTION_AUTHORIZATION')
    spec_path=os.environ.get('SCALE399_PREPARATION_SPEC')
    if not auth_path or not spec_path:
        raise RuntimeError('Missing explicit preparation authorization/spec binding')
    if read(spec_path)!=spec:
        raise ValueError('In-memory spec differs from the authorized file')
    auth = read(auth_path)
    if auth.get("status") != "AUTHORIZED" or sha(spec_path) not in auth.get('preparation_specs',[]):
        raise RuntimeError("User currently authorized preparation only")
    freeze = read(checked(spec["source_freeze"]))
    code = Path(__file__).resolve().parent
    required={'scale399_preparation.py','gpu_tasks.py','qualify.py','publisher_geometry.py','camera_math.py','geometry_math.py'}
    if not required <= set(freeze['files']) or not freeze['external_files']:
        raise ValueError('Preparation release does not pin all inherited scientific sources')
    for name, digest in freeze["files"].items():
        if sha(code / name) != digest:
            raise ValueError("Immutable preparation source changed: " + name)
    for path, digest in freeze["external_files"].items():
        if sha(path) != digest:
            raise ValueError("Pinned runtime source changed: " + path)
    if gpu:
        import torch
        if torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Each preparation needs exactly one allocated A800")
    return run


def _bind_common(spec):
    project = Path(spec["project_root"])
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    import common
    common.HOME = Path("/hpc2hdd/home") / spec["account"]
    common.ROOT = project
    common.RUN = Path(spec["run"])
    common.CODE = Path(__file__).resolve().parent
    common.PY = Path(spec["python"])
    common.verify = lambda: verify_runtime(spec)
    return common


def _raw_frames(spec, scene_record):
    import numpy as np
    from camera_math import opengl_to_cv
    account = spec["account"]
    source = scene_record["account_sources"][account]
    if scene_record["dataset"] == "DL3DV":
        t = read(source["transforms_path"])
        by_name = {Path(f['file_path']).name: f for f in t['frames']}
        rows = []
        for i, saved in enumerate(scene_record['frames']):
            f = by_name[saved['name']]
            if saved['colmap_image_id'] != f['colmap_im_id']:
                raise ValueError("Physical image ID changed")
            rows.append(dict(raw=str(Path(source['images_dir']) / saved['name']), name=saved['name'],
                physical_camera_id=saved['camera_id'], uid=saved['colmap_image_id'], acquisition_order=i,
                w2c=opengl_to_cv(f['transform_matrix']).tolist(), original_size=[f.get('w', t['w']), f.get('h', t['h'])],
                K=[[f.get('fl_x', t['fl_x']), 0, f.get('cx', t['cx'])], [0, f.get('fl_y', t['fl_y']), f.get('cy', t['cy'])], [0, 0, 1]],
                distortion=[f.get(k, t.get(k, 0)) for k in ('k1', 'k2', 'p1', 'p2', 'k3')]))
    else:
        if source.get('metadata_status') != 'RAW_METADATA_READY':
            raise ValueError("OOD metadata/source not available on assigned account")
        if source.get('preprocessing_blocker') == 'LEGACY_RETAINED_FRACTION_LT_0.65':
            raise ValueError("OOD portrait photos fail unchanged landscape crop-retention gate")
        import publisher_geometry as pg
        model = Path(source['geometry_model'])
        loader = pg.native_loader()
        ims = loader.read_extrinsics_binary(model/'images.bin')
        cams = loader.read_intrinsics_binary(model/'cameras.bin')
        rows = []
        for i, saved in enumerate(source['frames']):
            im = ims[saved['colmap_image_id']]
            if Path(im.name).name != saved['name']:
                raise ValueError("OOD COLMAP/name mismatch")
            cam = cams[im.camera_id]
            K, distortion = pg.intrinsic(cam)
            pose = np.eye(4); pose[:3, :3] = im.qvec2rotmat(); pose[:3, 3] = im.tvec
            rows.append(dict(raw=saved['image_path'], name=saved['name'], physical_camera_id=saved['camera_id'],
                uid=saved['colmap_image_id'], acquisition_order=i, w2c=pose.tolist(),
                original_size=[cam.width, cam.height], K=K.tolist(), distortion=distortion.tolist()))
    return rows, dict(source="Frozen scale399 physical-camera metadata", dataset=scene_record['dataset'],
                      source_camera_manifest=spec['camera_splits'], full_capture_publisher_SfM=True)


def admit(spec):
    """Future allocated CPU action: canonical RGB, selected-input geometry, plans."""
    run = verify_runtime(spec)
    _bind_common(spec)
    manifest = read(checked(spec['camera_splits']))['scenes']
    record = resolve_scene(manifest,spec['scene'])
    declared = record['views'][str(spec['view'])]
    if not declared.get('input_camera_ids'):
        raise ValueError("Actual physical-camera split is missing")
    import qualify
    import publisher_geometry as pg
    from scripts.consistency_gs_scale_20261025.contracts import modes, common_indices
    qualify = _compiled_module(qualify, transform_canonicalizer(Path(qualify.__file__).read_text()))
    qualify.RUN = run
    qualify.CANONICAL_ROOT = Path(spec['canonical_root'])
    qualify.raw_new = lambda _: _raw_frames(spec, record)
    ids = [f['camera_id'] for f in record['frames']]
    sparse = sorted(ids.index(x) for x in declared['input_camera_ids'])
    if len(sparse) != spec['view']:
        raise ValueError("Reference count mismatch")
    def paths(rows, unused_count):
        if [r['camera_id'] for r in rows] != ids:
            raise ValueError("Canonicalizer reordered physical cameras")
        if spec['role'] == 'train':
            return eligible_paths(rows, sparse, modes)
        return dict(sparse_indices=sparse, paths=[], actual_paths=0,
                    purpose="No real-target repair evaluation requested; native virtual paths admitted after7k")
    qualify.ordered_paths = paths
    # Shared RGB can be reused by another view only after the same critical section.
    import fcntl
    lockroot = qualify.CANONICAL_ROOT / '.locks';lockroot.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(spec['scene'].encode()).hexdigest()
    with (lockroot/(key+'.lock')).open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        q = qualify.canonicalize(dict(role='train' if spec['role']=='train' else 'validation',
            capture=record.get('capture', spec['scene']), domain='fixed_scale399'), spec['scene'], record['dataset'])
    pg = _compiled_module(pg, transform_publisher(Path(pg.__file__).read_text(), spec['view']))
    pg.RUN = run
    def model_for(q):
        source = record['account_sources'][spec['account']]
        directory = Path(source['geometry_model'])
        loader = pg.native_loader(); images = loader.read_extrinsics_binary(directory/'images.bin')
        if not all(images[f['uid']].name.split('/')[-1] == Path(f['raw']['path']).name for f in q['frames']):
            raise ValueError("Publisher camera-ID/name changed")
        return directory, images, loader.read_intrinsics_binary(directory/'cameras.bin')
    pg.model_for = model_for
    geo = pg.build(spec['scene'])
    # Correct inherited prose without changing any point/color/optimizer arithmetic.
    geo['sparse_reference_count'] = spec['view']
    geo['source'] = f"Publisher full-capture SfM; points observed and recolored from only selected{spec['view']}photos"
    geo['colors'] = f"ONLY selected{spec['view']} original photos after canonical crop"
    if 'sparse8_observed_colored_points' in geo:
        geo['selected_input_observed_colored_points'] = geo.pop('sparse8_observed_colored_points')
    write(run/'publisher_sparse'/spec['scene']/'complete.json', geo)
    pairs = []
    if spec['role'] == 'train':
        for stage in (7000, 17000, 27000):
            for clip, path in enumerate(q['paths']['paths']):
                pair = spec['scene'] + f"__v{spec['view']}__s{stage}__p{clip}"
                pool = []
                for index in path['indices']:
                    f = q['frames'][index]
                    camera = {k:f[k] for k in ('K','w2c','width','height')}
                    pool.append(dict(camera_id=f['camera_id'], name=f['name'], original_index=index, rgb=f['rgb'],
                        decoded_rgb_sha256=f['decoded_rgb_sha256'], camera=camera, source_camera=camera,
                        gt_kind='Original real photograph; never deployment input', source_split='train'))
                indices = modes(len(pool)); frames = {m:[pool[i] for i in ii] for m,ii in indices.items()}
                refs = set(declared['input_camera_ids'])
                for rr in frames.values():
                    if not {rr[0]['camera_id'],rr[-1]['camera_id']} <= refs or {f['camera_id'] for f in rr[1:-1]} & refs:
                        raise ValueError("Reference/target separation violated")
                row = dict(pair=pair,scene=spec['scene'],view=spec['view'],parent_iteration=stage,clip=clip,role='train',
                    source_pool=pool,modes=frames,indices=indices,
                    common_internal_ids=common_indices([f['camera_id'] for f in frames['normal']],[f['camera_id'] for f in frames['nonuniform']])[2])
                write(run/'samples/planning/pairs'/(pair+'.json'),row);pairs.append(pair)
    asset=dict(geo,role='train' if spec['role']=='train' else 'validation',view=spec['view'],pairs=pairs,backend='p4')
    write(run/'samples/planning/assets.json',dict(scenes={spec['scene']:asset},train_pairs=pairs,
        validation_pairs=[],locked_test_pairs=[],training_scenes=int(spec['role']=='train')))
    protocol=dict(updates_per_model=1000,groups={'W0_A':dict(weight=0,training_seed=20261023)},
        sparse_view=spec['view'],role=spec['role'],original_repair_targets=True)
    # Legacy parent_plan pins the outer protocol while the condition encoder
    # reads samples/protocol.json. Both are the same declared protocol.
    write(run/'protocol.json',protocol)
    write(run/'samples/protocol.json',protocol)
    result=dict(status='PASS',scene=spec['scene'],view=spec['view'],actual_paths=len(q['paths']['paths']),
        pairs=len(pairs),reference_ids=declared['input_camera_ids'],qualification=pointer(run/'qualification/scenes'/(spec['scene']+'.json')),
        geometry=pointer(run/'publisher_sparse'/spec['scene']/'complete.json'),assets=pointer(run/'samples/planning/assets.json'),
        gpu_math_admission='PENDING',scene_replacements=False)
    write(run/'admission.json',result)
    return result


def _bind_gpu(spec):
    run=verify_runtime(spec, gpu=True);common=_bind_common(spec)
    import gpu_tasks as task
    # Rebinding happens before any worker invocation; source stays immutable.
    task.HOME=common.HOME;task.ROOT=common.ROOT;task.CODE=common.CODE;task.RUN=run
    task.SAMPLE=run/'samples';task.PARENT=run/'native_parents';task.PY=common.PY
    task.P4PY=Path(spec['p4_python']);task.verify=lambda:verify_runtime(spec)
    os.environ['MEDIUM32_FREEZE']=str(checked(spec['source_freeze']))
    os.environ.setdefault('MEDIUM32_DEADLINE',str(time.monotonic()+float(os.environ.get('TEACHGS_SOFT_SECONDS','30000'))))
    original_bind=task.bind_scale
    def bind_scale():
        modules=original_bind()
        for m in modules.values():
            m.ROOT=common.ROOT;m.SOURCE=common.ROOT/'vendor/gsfixer_20261012/project_v1/Reconstruction'
        return modules
    task.bind_scale=bind_scale
    original_native=task.bind_native
    def bind_native(scene):
        modules=original_native(scene)
        for m in modules.values():
            m.ROOT=common.ROOT;m.SOURCE=common.ROOT/'vendor/gsfixer_20261012/project_v1/Reconstruction'
        probe=modules['p4_probe']
        _compiled_module(probe,transform_probe_split_source(Path(probe.__file__).read_text()))
        probe.RUN=task.PARENT/scene;probe.ROOT=common.ROOT
        probe.SOURCE=common.ROOT/'vendor/gsfixer_20261012/project_v1/Reconstruction'
        probe.verify_freeze=task.verify
        return modules
    task.bind_native=bind_native
    return task


def stage(spec, action):
    if action=='admit':return admit(spec)
    if action not in GPU_STAGES and action!='finalize':raise ValueError('Unknown preparation stage')
    run=verify_runtime(spec,gpu=action in GPU_STAGES)
    receipt=read(run/'admission.json')
    if receipt['status']!='PASS' or receipt['view']!=spec['view']:raise ValueError('CPU admission required')
    if action=='finalize':return finalize(spec)
    task=_bind_gpu(spec);scene=spec['scene']
    if action=='sparse7k':
        import knn_runtime
        knn_runtime.RUN=run
        write(run/'runtime/simple_knn_sm80/complete.json',read(checked(spec['runtime_knn'])))
        knn_runtime.verify_points(scene)
        code=task.bind_scale()['parent'].run(scene)
        if not code:
            p=run/'samples/parents'/scene/'complete.json';r=read(p)
            r['initialization_source']=f"Selected{spec['view']}photo RGB; publisher SfM geometry";r['input_view_count']=spec['view'];write(p,r)
        return code
    if action=='parentplan':
        task.parent_plan(scene)
        p=task.PARENT/scene
        if spec['role']!='train':
            plans=read(p/'planning/scenes.json');record=resolve_scene(read(checked(spec['camera_splits']))['scenes'],scene)
            canonical=read(run/'qualification/scenes'/(scene+'.json'))['frames']
            plans[scene]['splits']=full_evaluation_splits(record,spec['view'],canonical,plans[scene]['splits']['train_registered'])
            plans[scene]['evaluation_camera_manifest']=spec['camera_splits']
            plans[scene]['evaluation_coverage']='All frozen heldout physical camera IDs; no12-camera probe substitute'
            write(p/'planning/scenes.json',plans)
        # Resolve arguments through the same native parser, then derive counts.
        worker=task.bind_native(scene)['worker'];plan=read(p/'planning/scenes.json')[scene]
        native,args=worker.native_module(plan,p/'cases'/(scene+'__G0'))
        counts=[len(native.OutpaintSparse.generate_overlapping_indices(SimpleNamespace(args=args),len(path))[0]) for path in plan['paths']]
        write(p/'native_path_budget.json',dict(status='PASS',round_clip_counts=counts,pose_counts=[len(x) for x in plan['paths']],frames_per_clip=49,derived_from_native=True))
        protocol=read(p/'protocol.json');protocol.pop('only_sparse8_photos',None);protocol.update(only_selected_input_photos=True,sparse_view=spec['view']);write(p/'protocol.json',protocol)
        return 0
    if action=='p4probe':return task.bind_native(scene)['p4_probe'].run(scene+'__G0')
    if action in ('nativeparent','nativeimport'):
        if action=='nativeparent' and spec['role']!='train':raise ValueError('Only training scenes need27kG0data states')
        budget=read(task.PARENT/scene/'native_path_budget.json')
        source=Path(task.__file__).read_text();tree=ast.parse(transform_parent_count(source,sum(budget['round_clip_counts'][:2])))
        fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='native_parent')
        exec(compile(ast.Module(body=[fn],type_ignores=[]),task.__file__,'exec'),task.__dict__)
        return task.native_parent(scene,27000 if action=='nativeparent' else 7000)
    if spec['role']!='train':raise ValueError('No targetGT condition generation for evaluation scenes')
    if action=='render':return task.render_all(scene)
    return task.bind_scale()['data_gpu'].conditions(scene)


def finalize(spec):
    run=Path(validate_spec(spec));scene=spec['scene'];sample=run/'samples';native=run/'native_parents'/scene/'cases'/(scene+'__G0')
    parent=read(native/'parent_complete.json')
    expected=27000 if spec['role']=='train' else 7000
    if parent['status']!='PASS' or parent['iteration']!=expected:raise ValueError('Native data parent incomplete')
    if read(native/'independent_p4/complete.json')['status']!='PASS':raise ValueError('Independent p4/native bridge gate missing')
    stages=(7000,17000,27000) if spec['role']=='train' else (7000,)
    parents={str(s):read(native/'parent_milestones'/(str(s)+'.json'))['checkpoint'] for s in stages}
    for ptr in parents.values():checked(ptr)
    pairs=[]
    if spec['role']=='train':
        if read(native/'cold_restore_pass.json')['status']!='PASS':raise ValueError('Native exactcoldrestore missing')
        assets=read(sample/'planning/assets.json')['scenes'][scene]
        for name in assets['pairs']:
            plan=read(sample/'planning/pairs'/(name+'.json'))
            for mode in ('normal','reverse','nonuniform'):
                r=read(sample/'data'/name/mode/'complete.json')
                if r['status']!='PASS' or not r.get('clean'):raise ValueError('Incomplete realGT condition')
                checked(r['condition']);checked(r['clean'])
            pairs.append(dict(pair=name,scene=scene,view=spec['view'],parent_iteration=plan['parent_iteration'],
                plan=pointer(sample/'planning/pairs'/(name+'.json')),parent=parents[str(plan['parent_iteration'])]))
    result=dict(status='PASS',scene=scene,view=spec['view'],role=spec['role'],samples_root=str(sample),
                parents=parents,pairs=pairs,conditions=len(pairs)*3,source_spec_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest(),
                native_parent=parent,formal_30k_result=False,preparation_only=True)
    write(run/'complete.json',result);return result


def build_training_manifest(preparation_completes, camera_splits, destination=None):
    """Actual completed preparation -> the shared G1/W0 tensor manifest.

    No caller-supplied labels or guessed tensor paths: identities come from
    hash-checked producer completion, pair plans, render and condition receipts.
    Every112 x3 x3 cell is mandatory. Return both manifest and paired schedule;
    optionally write manifest.json/schedule.json/audit.json in destination.
    """
    from scale399_training import validate_data_manifest,build_schedule,schedule_audit
    metadata=read(checked(camera_splits))['scenes']
    training=sorted(r['capture'] for r in metadata.values() if r['role']=='train')
    testing=sorted(r['capture'] for r in metadata.values() if r['role']=='test')
    if len(training)!=112 or len(testing)!=28 or set(training)&set(testing):
        raise ValueError('Actual frozen112/28 split required')
    expected={(s,v) for s in training for v in VIEWS};seen=set();pairs={}
    for provenance in preparation_completes:
        done=read(checked(provenance))
        if done.get('status')!='PASS' or done.get('role')!='train' or done.get('formal_30k_result'):
            raise ValueError('Training data preparation is not complete')
        scene=resolve_scene(metadata,done['scene'])['capture'];view=done['view'];cell=(scene,view)
        if cell not in expected or cell in seen:raise ValueError('Duplicate/foreign preparation cell')
        seen.add(cell);sample=Path(done['samples_root']);declared=resolve_scene(metadata,scene)['views'][str(view)]
        for item in done['pairs']:
            plan=read(checked(item['plan']));stage=plan['parent_iteration']
            if plan['role']!='train' or plan['view']!=view or stage not in (7000,17000,27000):
                raise ValueError('Invalid original training plan')
            if resolve_scene(metadata,plan['scene'])['capture']!=scene or item['parent']!=done['parents'][str(stage)]:
                raise ValueError('Wrong scene/GS state for condition')
            name=plan['pair'];key=f'{scene}/v{view}/{name}'
            if key in pairs:raise ValueError('Duplicate physical training group')
            modes={}
            for mode in ('normal','reverse','nonuniform'):
                frames=plan['modes'][mode];folder=sample/'data'/name/mode
                render=read(folder/'render.json');complete=read(folder/'complete.json')
                references=[frames[0]['camera_id'],frames[-1]['camera_id']]
                if len(frames)!=49 or len({r['camera_id'] for r in frames})!=49:
                    raise ValueError('Training requires49 actual unique cameras')
                if not set(references)<=set(declared['input_camera_ids']) or set(r['camera_id'] for r in frames[1:-1])&set(declared['input_camera_ids']):
                    raise ValueError('Training input/reference leakage')
                if render.get('status')!='PASS' or render.get('interior_gt_used_as_input') is not False or render.get('gt_input_indices')!=[0,48]:
                    raise ValueError('Real targetGT entered condition rendering')
                if render['pair_plan']['sha256']!=item['plan']['sha256']:
                    raise ValueError('Control render built from another plan')
                if complete.get('status')!='PASS' or complete.get('role')!='train' or complete.get('test_access') is not False or complete.get('reference_ids')!=references:
                    raise ValueError('Condition encoder provenance mismatch')
                for ptr in (render['control'],complete['condition'],complete['clean']):checked(ptr)
                prove_tensor_metadata(render['control'],complete['condition'],complete['clean'],frames,item['parent'])
                modes[mode]=dict(camera_ids=[f['camera_id'] for f in frames],reference_camera_ids=references,
                    condition=complete['condition'],clean=complete['clean'],target_gt_in_condition=False,gt_kind='exact_real_camera',
                    render_receipt=pointer(folder/'render.json'),condition_receipt=pointer(folder/'complete.json'))
            pairs[key]=dict(pair=key,source_pair=name,scene=scene,view=view,stage=stage,parent=item['parent'],
                input_camera_ids=declared['input_camera_ids'],modes=modes,plan=item['plan'],preparation=provenance)
    if seen!=expected:raise ValueError('Missing preparation cells: '+str(sorted(expected-seen)[:8]))
    manifest=dict(status='PASS',train_scenes=training,test_scenes=testing,pairs=pairs,camera_splits=camera_splits,
                  preparatory_parent_model='Original frozenG0',old_LoRA_candidates_used=False,
                  exact_same_manifest_for_G1_and_W0=True)
    validate_data_manifest(manifest)
    schedule=build_schedule(list(pairs.values()),training);audit=schedule_audit(schedule,manifest)
    if destination:
        destination=Path(destination)
        write(destination/'manifest.json',manifest);write(destination/'schedule.json',schedule);write(destination/'audit.json',audit)
    return dict(manifest=manifest,schedule=schedule,audit=audit)


def validate_tensor_metadata(control, condition, clean, frames, parent):
    ids=[r['camera_id'] for r in frames];refs=[ids[0],ids[-1]]
    if control.get('camera_ids')!=ids or condition.get('camera_ids')!=ids or clean.get('camera_ids')!=ids:
        raise ValueError('Serialized tensor camera IDs differ from real-camera plan')
    if control.get('reference_ids')!=refs or condition.get('reference_ids')!=refs or control.get('parent')!=parent:
        raise ValueError('Serialized condition reference or exactGS parent differs')
    if clean.get('rgb_sources')!=[r['rgb'] for r in frames] or clean.get('kind')!='VAE posterior mode of real RGB; not teacher':
        raise ValueError('Target is not the planned exact real photographs')
    if tuple(control['control_rgb'].shape)!=(49,3,480,720) or tuple(condition['hidden_states'].shape)!=(2,13,32,60,90) or tuple(clean['clean'].shape)!=(1,13,16,60,90):
        raise ValueError('Canonical rendered/condition/target tensor dimensions changed')
    return True


def prove_tensor_metadata(control_pointer,condition_pointer,clean_pointer,frames,parent):
    # mmap only touches serialized metadata/headers here; no GPU and no new
    # encoding. Full file SHA was already checked above, and producer asserts
    # finite image/latent tensors before committing its original receipts.
    import torch
    packs=[torch.load(ptr['path'],map_location='cpu',weights_only=False,mmap=True)
           for ptr in (control_pointer,condition_pointer,clean_pointer)]
    try:return validate_tensor_metadata(*packs,frames,parent)
    finally:del packs


def commit_resume_ready(spec,spec_path,action,load_checkpoint=None):
    """Expose exit75 only after hash-checking actual saved computational state.

    Runtime/status logs are not checkpoints. The resume bundle names committed
    p4/native full states or completed tensors and has increasing phase progress.
    The unchanged original worker performs its exact RNG/Adam restore on resume.
    """
    run=Path(validate_spec(spec));scene=spec['scene'];sample=run/'samples'
    native=run/'native_parents'/scene/'cases'/(scene+'__G0')
    phases=[('sparse7k',sample/'parents'/scene/'complete.json'),
        ('parentplan',run/'native_parents'/scene/'native_path_budget.json'),
        ('p4probe',native/'independent_p4/complete.json'),
        ('nativeparent' if spec['role']=='train' else 'nativeimport',native/'parent_complete.json'),
        ('render',sample/'render_progress'/scene/'complete.json'),
        ('conditions',sample/'preparation'/scene/'complete.json')]
    if spec['role']!='train':phases=phases[:4]
    indices={name:i for i,(name,_) in enumerate(phases)}
    if action not in indices:raise ValueError('Unknown saved preparation phase')
    saved=[];progress=0;seen=set()
    def verify_tree(value):
        if isinstance(value,dict):
            if {'path','bytes','sha256'}<=value.keys():
                key=(value['path'],value['sha256'])
                if key not in seen:checked(value);seen.add(key)
            else:
                for x in value.values():verify_tree(x)
        elif isinstance(value,list):
            for x in value:verify_tree(x)
    for index,(_,gate) in enumerate(phases):
        if not gate.exists():break
        receipt=read(gate)
        if receipt.get('status')!='PASS':raise ValueError('Non-PASS committed phase')
        verify_tree(receipt);saved.append(pointer(gate));progress=(index+1)*10**9
    if load_checkpoint is None:
        def load_checkpoint(path):
            import torch
            return torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    phase=indices[action]
    if action=='sparse7k':
        path=sample/'parents'/scene/'model/checkpoints/latest.pth'
        if path.exists():
            ptr=pointer(path);state=load_checkpoint(checked(ptr))
            required={'iteration','gaussians','rng','camera_order','remaining_camera_indices','signature'}
            if not required<=state.keys() or not 0<int(state['iteration'])<=7000:raise ValueError('Incomplete p4 full checkpoint')
            saved.append(ptr);progress=max(progress,int(state['iteration']));del state
    elif action in ('nativeparent','nativeimport'):
        index=native/'latest_checkpoint.json'
        if index.exists():
            ptr=read(index);state=load_checkpoint(checked(ptr))
            required={'runtime','gaussians','loaders','regset','rng','provenance'}
            if not required<=state.keys():raise ValueError('Incomplete native full checkpoint')
            runtime=state['runtime'];iteration=int(runtime['iteration'])
            if not 7000<=iteration<=27000:raise ValueError('Wrong native preparation iteration')
            clips=runtime.get('clips',[])
            for ptr_clip in clips:checked(ptr_clip)
            saved.append(ptr);saved.extend(clips)
            progress=max(progress,phase*10**9+iteration*1000+len(clips));del state
    elif action in ('render','conditions'):
        assets=read(sample/'planning/assets.json')['scenes'][scene]
        basename='render.json' if action=='render' else 'complete.json';count=0
        for pair in assets['pairs']:
            for mode in ('normal','reverse','nonuniform'):
                gate=sample/'data'/pair/mode/basename
                if not gate.exists():continue
                receipt=read(gate)
                if receipt.get('status')!='PASS':raise ValueError('Incomplete cached tensor receipt')
                verify_tree(receipt);saved.append(pointer(gate));count+=1
        if count:progress=max(progress,phase*10**9+count)
    if not saved or progress<=0:raise RuntimeError('Exit75 has no verified persisted computational progress')
    bundle=run/'resume_checkpoints'/f'{os.environ.get("SLURM_JOB_ID","unknown")}_{time.time_ns()}.json'
    write(bundle,dict(status='PASS',spec_sha256=sha(spec_path),stage=action,progress=progress,
        artifacts=saved,all_artifact_hashes_verified=True,runtime_status_used=False))
    receipt=dict(status='PASS',spec_sha256=sha(spec_path),progress=progress,checkpoint=pointer(bundle),stage=action)
    write(run/'resume_ready.json',receipt)
    return receipt


def run_sequence(spec, spec_path, training):
    """One later allocated GPU job; cold-restores use fresh child processes.

    Exit75 leaves the existing full-state receipts for quota controller resume;
    exit76 is only the legacy deliberately saved cold-restore gate. No scheduler
    command or automatic retry of arbitrary failure is present.
    """
    run=verify_runtime(spec,gpu=True)
    if training != (spec['role']=='train'):
        raise ValueError('Wrong envelope for scene role')
    scene=spec['scene'];native=run/'native_parents'/scene/'cases'/(scene+'__G0')
    phases=[('sparse7k',run/'samples/parents'/scene/'complete.json'),
            ('parentplan',run/'native_parents'/scene/'native_path_budget.json'),
            ('p4probe',native/'independent_p4/complete.json'),
            ('nativeparent' if training else 'nativeimport',native/'parent_complete.json')]
    if training:
        phases += [('render',run/'samples/render_progress'/scene/'complete.json'),
                   ('conditions',run/'samples/preparation'/scene/'complete.json')]
    deadline=time.monotonic()+float(os.environ.get('TEACHGS_SOFT_SECONDS','30000'))
    for action,gate in phases:
        if gate.exists():
            if read(gate).get('status')!='PASS':raise ValueError('Existing stage receipt is not PASS')
            continue
        for cold_attempt in range(3):
            remaining=deadline-time.monotonic()
            if remaining<900:
                saved=commit_resume_ready(spec,spec_path,action)
                write(run/'progress.json',dict(status='CHECKPOINTED',stage=action,checkpoint=saved['checkpoint']));return 75
            env=dict(os.environ,TEACHGS_SOFT_SECONDS=str(remaining-180),TEACHGS_HARD_SECONDS=str(remaining-60),
                CGS_SOFT_SECONDS=str(remaining-180),CGS_HARD_SECONDS=str(remaining-60),MEDIUM32_DEADLINE=str(deadline))
            python=spec['p4_python'] if action in ('sparse7k','p4probe') else spec['python']
            write(run/'progress.json',dict(status='RUNNING',stage=action,job=os.environ['SLURM_JOB_ID']))
            child=subprocess.run([python,'-B','-u',str(Path(__file__).resolve()),action,'--spec',str(spec_path)],
                cwd=spec['project_root'],env=env)
            if child.returncode!=76:break
            if action!='nativeparent':raise RuntimeError('Unexpected cold-restore signal')
            if not (native/'probe_saved.json').exists() and not (native/'pre_generation_cold_probe.json').exists():
                raise RuntimeError('Cold-restore signal without saved probe')
        if child.returncode==75:commit_resume_ready(spec,spec_path,action)
        if child.returncode:return child.returncode
        if not gate.exists() or read(gate).get('status')!='PASS':raise RuntimeError('Worker exited without verified receipt')
    return finalize(spec)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('check','admit',*GPU_STAGES,'finalize','training_data','parent7k'));p.add_argument('--spec',required=True)
    args=p.parse_args();spec=read(args.spec);os.environ['SCALE399_PREPARATION_SPEC']=str(Path(args.spec).resolve())
    if args.action=='check':print(json.dumps(dict(status='SPEC_VALID',namespace=str(validate_spec(spec)),runtime_executed=False)))
    else:
        result=run_sequence(spec,args.spec,args.action=='training_data') if args.action in ('training_data','parent7k') else stage(spec,args.action)
        if isinstance(result,int):raise SystemExit(result)
        print(json.dumps(result))
