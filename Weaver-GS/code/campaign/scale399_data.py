"""Read-only data inventory and deterministic split manifests for scale399.

No scheduler, downloads, model loading, image decode, or GPU calls.  Remote
collection only reads small metadata, directory entries and COLMAP headers.
The output distinguishes RAW_METADATA_READY from geometry/path/GPU admission.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from scale399_plan import MAIN_CASES, OOD_CASES

ACCOUNTS = ("owner_a", "owner_b")
REVISION = "9684e8382278c5e18173c1e72bd246daf2874539"
VIEWS = (3, 6, 9)
MIP360 = ("bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill")
NERFBUSTERS = ("aloe", "art", "car", "century", "flowers", "garbage", "picnic", "pikachu", "pipe", "plant", "roses", "table")
NERFBUSTERS_SOURCE = "https://raw.githubusercontent.com/ethanweber/nerfbusters/main/nerfbusters/nerf/experiment_configs/experiments_baseline.py"
MIP_SPLIT_SOURCE = "https://raw.githubusercontent.com/google-research/multinerf/main/internal/datasets.py"
NERF_SPLIT_SOURCE = "https://raw.githubusercontent.com/ethanweber/nerfbusters/main/README_NERF_EXPERIMENTS.md"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def uniform_indices(size, count):
    """Integer exact nearest-even equivalent of the legacy rint(linspace).

    This extends the historical fixed sparse8 acquisition-order rule to each
    requested sparsity.  It does not claim geometry/path admission.
    """
    if count not in VIEWS or size <= count:
        raise ValueError("Insufficient heldout cameras or unsupported view count")
    indices = []
    for i in range(count):
        q, r = divmod(i * (size - 1), count - 1)
        if r * 2 > count - 1 or (r * 2 == count - 1 and q % 2):
            q += 1
        indices.append(q)
    if len(set(indices)) != count:
        raise ValueError("Sparse camera collision")
    return indices


def scene_partition(official, test):
    for name, rows, expected in (("official", official, 140), ("test", test, 28)):
        if len(rows) != expected or len(set(rows)) != expected:
            raise ValueError(f"{name} list count/uniqueness mismatch")
        if any(re.fullmatch(r"[0-9a-f]{64}", x) is None for x in rows):
            raise ValueError(f"{name} must use full 64-hex capture IDs")
    if not set(test) <= set(official):
        raise ValueError("Frozen GSFixer test IDs absent from official140")
    train = sorted(set(official) - set(test))
    assert len(train) == 112 and not set(train) & set(test)
    return train, list(test)


def camera_split(capture, frames, view):
    # Metadata is sorted numerically by acquisition filename, not by COLMAP UID.
    if len({f["camera_id"] for f in frames}) != len(frames):
        raise ValueError("Duplicate physical cameras")
    if len({f["name"] for f in frames}) != len(frames):
        raise ValueError("Duplicate photograph filenames")
    if any(not f["camera_id"].startswith("DL3DV:" + capture + ":") for f in frames):
        raise ValueError("Camera belongs to different physical capture")
    refs = set(uniform_indices(len(frames), view))
    inputs = [f["camera_id"] for i, f in enumerate(frames) if i in refs]
    heldout = [f["camera_id"] for i, f in enumerate(frames) if i not in refs]
    assert len(inputs) == view and set(inputs).isdisjoint(heldout)
    return dict(view=view, input_camera_ids=inputs, reference_camera_ids=inputs,
                evaluation_camera_ids=heldout, supervision_only_camera_ids=heldout,
                input_indices=sorted(refs), camera_order_sha256=digest([f["camera_id"] for f in frames]),
                input_gt_allowed=False, reference_rule="Only selected input_camera_ids",
                training_GT_rule="Real same-camera photo for label/repair supervision only; never candidate-score input",
                split_rule="Explicit new3/6/9 acquisition-order nearest-even split; legacy8 could select a continuous subsegment; not claimed identical",
                geometry_path_admission="PENDING; no threshold relaxation or replacement")


def ood_camera_split(dataset, frames, view):
    if dataset not in ("mipnerf360", "nerfbusters"):
        raise ValueError("Unknown OOD dataset")
    if len({x["camera_id"] for x in frames}) != len(frames):
        raise ValueError("Duplicate OOD camera")
    if dataset == "mipnerf360":
        evaluation = [r for i, r in enumerate(frames) if i % 8 == 0]
        training = [r for i, r in enumerate(frames) if i % 8 != 0]
        rule = "Sorted filename; every8th heldout;3/6/9 uniform from remaining training views"
        source = MIP_SPLIT_SOURCE
    else:
        # Official processed archives name video0 frame_00001.png and video1
        # frame_1_00001.png; explicit frame_0_ is also unambiguous.
        invalid = [r for r in frames if re.fullmatch(r"frame_(?:[01]_)?\d+\.[^.]+", r["name"]) is None]
        if invalid:
            raise ValueError("Unknown Nerfbusters acquisition/video index")
        training = [r for r in frames if re.fullmatch(r"frame_(?:0_)?\d+\.[^.]+", r["name"])]
        evaluation = [r for r in frames if r["name"].startswith("frame_1_")]
        rule = "Official separate-video rule: inputvideo0, evaluationvideo1;3/6/9 uniform from video0"
        source = NERF_SPLIT_SOURCE
    if not evaluation:
        raise ValueError("Missing OOD evaluation split")
    refs = [training[i]["camera_id"] for i in uniform_indices(len(training), view)]
    targets = [r["camera_id"] for r in evaluation]
    if set(refs) & set(targets):
        raise ValueError("OOD reference/evaluation leakage")
    return dict(view=view, input_camera_ids=refs, reference_camera_ids=refs,
                evaluation_camera_ids=targets, input_gt_allowed=False,
                camera_order_sha256=digest([r["camera_id"] for r in frames]),
                split_rule=rule, split_source=source,
                geometry_path_admission="PENDING preprocessing/pose/visibility/path admission")


def remote_program():
    """Source text for a read-only stdlib metadata query via hpc_exec.py."""
    return r'''
import datetime,hashlib,json,os,re,struct,zipfile
from pathlib import Path
H=Path.home(); base=H/'data/DL3DV/DL3DV-Benchmark/9684e8382278c5e18173c1e72bd246daf2874539'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def sortkey(name):return tuple(int(x) if x.isdigit() else x for x in re.split(r'(\d+)',name))
def images_bin(p,details=False):
 out={}
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]
  if n>1000000:raise ValueError('COLMAP header invalid')
  for _ in range(n):
   raw=f.read(64)
   if len(raw)!=64:raise ValueError('COLMAP truncated pose')
   row=struct.unpack('<idddddddi',raw);name=bytearray()
   while True:
    b=f.read(1)
    if not b:raise ValueError('COLMAP truncated name')
    if b==b'\0':break
    name+=b
   count=struct.unpack('<Q',f.read(8))[0];f.seek(count*24,1)
   basename=Path(name.decode()).name
   out[row[0]]={'name':basename,'colmap_image_id':row[0],'qvec':list(row[1:5]),'tvec':list(row[5:8]),'intrinsic_camera_id':row[8]} if details else basename
 return out
def cameras_bin(p):
 counts={0:3,1:4,2:4,3:5,4:8,5:8,6:12,7:5,8:4,9:5,10:12,11:16};out={}
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]
  for _ in range(n):
   uid,model,w,h=struct.unpack('<iiQQ',f.read(24));count=counts[model];params=struct.unpack('<'+'d'*count,f.read(8*count));out[uid]={'model_id':model,'width':w,'height':h,'params':params}
 return out
out={'account':H.name,'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'read_only':True,'GPU_used':False,'submissions':0,'scenes':{},'errors':[]}
idx=base/'benchmark140_index.json';d=read(idx);out['index']={'path':str(idx),'sha256':sha(idx),'revision':d['revision'],'complete':d['complete'],'official_scenes':d['official_scenes']}
for capture,item in sorted(d['scenes'].items()):
 try:
  tpath=Path(item['images']['transforms']);imdir=Path(item['images']['images']);t=read(tpath);frames=sorted(t['frames'],key=lambda x:sortkey(Path(x['file_path']).name));names={p.name for p in imdir.iterdir() if p.is_file()}
  rows=[]
  for f in frames:
   name=Path(f['file_path']).name;uid=f['colmap_im_id'];camera_id='DL3DV:'+capture+':'+str(uid)
   if name not in names:raise ValueError('Missing image '+name)
   rows.append({'camera_id':camera_id,'colmap_image_id':uid,'name':name,'image_path':str(imdir/name),'transform_matrix':f['transform_matrix']})
  wanted={r['colmap_image_id']:r['name'] for r in rows};matching=[]
  for model in item['geometry']['models']:
   p=Path(model);intr=p/'cameras.bin';ext=p/'images.bin';pts=p/'points3D.bin'
   if not all(q.is_file() and os.access(q,os.R_OK) for q in (intr,ext,pts)):continue
   lookup=images_bin(ext)
   if all(lookup.get(k)==v for k,v in wanted.items()):matching.append(str(p))
  if len(matching)!=1:raise ValueError('Expected one full COLMAP camera match, got '+str(matching))
  out['scenes'][capture]={'status':'RAW_METADATA_READY','transforms_path':str(tpath),'transforms_sha256':sha(tpath),'images_dir':str(imdir),'frame_count':len(rows),'frames':rows,'source_intrinsics':{k:v for k,v in t.items() if k not in ('frames',)},'geometry_model':matching[0],'image_pixel_sha_check':'PREVIOUS_COMPLETE_RECEIPT_NOT_REHASHED','canonical_720x480_admission':'PENDING'}
 except Exception as e:out['errors'].append({'capture':capture,'error':str(e)})
roster=H/'exp/ConsistencyGS/medium32_w0_w5_a8004_20261031/roster/complete.json'
if roster.is_file():
 out['historical_roster']=read(roster);old={}
 for scene in sum(out['historical_roster']['splits'].values(),[]):
  q=roster.parent.parent/'qualification/scenes'/(scene+'.json')
  if q.is_file():
   a=read(q);old[scene]={'capture':a.get('capture'),'domain':a.get('dataset',a.get('domain')),'qualification_path':str(q)}
 out['historical_capture_map']=old
out['ood']={}
for dataset,scenes in [('mipnerf360',['bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill']),('nerfbusters',['aloe','art','car','century','flowers','garbage','picnic','pikachu','pipe','plant','roses','table'])]:
 root=H/'data/ConsistencyGS/OOD'/dataset;record={'root':str(root),'extracted':{},'archives':[]}
 for scene in scenes:
  choices=[root/scene,root/'scenes'/scene,root/'nerfbusters-dataset'/scene]
  p=next((x for x in choices if x.is_dir()),None)
  entry={'path':str(p) if p else None,'ready':False,'reason':'CAMERA_SPLIT_ADMISSION_PENDING' if p else 'NO_EXTRACTED_SCENE'}
  if p:
   try:
    models=[q.parent for q in p.rglob('images.bin') if (q.parent/'cameras.bin').is_file() and (q.parent/'points3D.bin').is_file()]
    # Prefer the original bundle-adjusted model over a downsampled/undistorted copy.
    models=[q for q in models if 'undistort' not in str(q)]
    if len(models)!=1:raise ValueError('Expected unique OOD COLMAP model, got '+str(models))
    model=models[0];poses=images_bin(model/'images.bin',True);intrinsics=cameras_bin(model/'cameras.bin');rows=[]
    ts=p/'transforms.json';transform=read(ts) if ts.is_file() else None
    tframes={Path(x['file_path']).name:x for x in transform['frames']} if transform else None
    for pose in sorted(poses.values(),key=lambda r:r['name']):
     name=pose['name'];image=p/'images'/name
     if not image.is_file():raise ValueError('Missing original OOD photograph '+str(image))
     if tframes is not None and name not in tframes:continue
     cam=intrinsics[pose['intrinsic_camera_id']]
     row=dict(pose,camera_id=dataset+':'+scene+':'+str(pose['colmap_image_id']),image_path=str(image),source_intrinsics=cam)
     if tframes is not None:row['transform_matrix']=tframes[name]['transform_matrix']
     rows.append(row)
    if tframes is not None and len(rows)!=len(tframes):raise ValueError('Transforms/COLMAP name correspondence incomplete')
    landscape_fraction=min(min(c['width']/c['height']/1.5,1.5/(c['width']/c['height'])) for c in intrinsics.values())
    entry.update(metadata_status='RAW_METADATA_READY',frames=rows,frame_count=len(rows),geometry_model=str(model),source_files={str(q):sha(q) for q in [model/'cameras.bin',model/'images.bin']},
      transforms_path=str(ts) if transform else None,transforms_sha256=sha(ts) if transform else None,
      landscape_crop_fraction_before_undistortion=landscape_fraction,
      preprocessing_blocker='LEGACY_RETAINED_FRACTION_LT_0.65' if landscape_fraction<.65 else 'CANONICAL_PIXEL_AND_GEOMETRY_ADMISSION_PENDING')
   except Exception as e:entry['metadata_error']=str(e)
  record['extracted'][scene]=entry
 if root.exists():
  for z in list(root.glob('*.zip'))+list((root/'archives').glob('*.zip')):
   zr={'path':str(z),'bytes':z.stat().st_size,'valid_zip_directory':False}
   try:
    with zipfile.ZipFile(z) as f:
     entries=f.infolist();zr.update(valid_zip_directory=True,entries=len(entries),uncompressed_bytes=sum(e.file_size for e in entries),roots=sorted({e.filename.split('/')[0] for e in entries}))
   except Exception as e:zr['error']=str(e)
   record['archives'].append(zr)
  record['partial_downloads']=[{'path':str(p),'parts':len(list(p.glob('*.part')))} for p in list(root.glob('*.ranges'))+list((root/'archives').glob('*.ranges'))]
 out['ood'][dataset]=record
print(json.dumps(out,allow_nan=False))
'''


def collect(account, helper, dest):
    if account not in ACCOUNTS:
        raise ValueError("Unapproved account")
    command = [sys.executable, str(helper), "--user", account, "--", "python3", "-c", remote_program()]
    result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", timeout=180)
    value = json.loads(result.stdout)
    if value["account"] != account:
        raise ValueError("SSH destination account mismatch")
    save(Path(dest) / ("metadata_" + account + ".json"), value)
    return value


def build(workspace, dest):
    workspace, dest = Path(workspace), Path(dest)
    official_path = workspace / "results/dl3dv_benchmark140_20261107/official_scenes.json"
    test_path = workspace / "results/edge_wavelet640_garden_20261103/benchmark28_manifest.json"
    official = load(official_path)["scenes"]
    test = [r["capture"] for r in load(test_path)["candidates"]]
    train, test = scene_partition(official, test)
    data = {account: load(dest / ("metadata_" + account + ".json")) for account in ACCOUNTS}
    issues = []
    for account, meta in data.items():
        if set(meta["index"]["official_scenes"]) != set(official) or meta["index"]["revision"] != REVISION:
            raise ValueError("Official dataset snapshot mismatch")
        if meta["errors"] or len(meta["scenes"]) != 140:
            issues.append({"account": account, "issue": "INCOMPLETE_DL3DV_METADATA", "details": meta["errors"]})
    splits = {}
    for capture in sorted(official):
        a = data["owner_a"]["scenes"].get(capture)
        b = data["owner_b"]["scenes"].get(capture)
        if a is None or b is None:
            continue
        signature = lambda r: [(f["camera_id"], f["name"], f["transform_matrix"]) for f in r["frames"]]
        if signature(a) != signature(b) or a["transforms_sha256"] != b["transforms_sha256"]:
            raise ValueError("Cross-account physical camera mismatch: " + capture)
        split = {str(v): camera_split(capture, a["frames"], v) for v in VIEWS}
        splits["dl3dv_" + capture[:16]] = dict(capture=capture, dataset="DL3DV", role="train" if capture in train else "test",
            source_transforms_sha256=a["transforms_sha256"], frames=a["frames"], views=split,
            account_sources={account: {k: data[account]["scenes"][capture][k] for k in ("transforms_path", "images_dir", "geometry_model")} for account in ACCOUNTS})
    old = data["owner_a"].get("historical_roster", {}).get("splits", {})
    mapping = data["owner_a"].get("historical_capture_map", {})
    def oldcaptures(role):
        return sorted({mapping[s]["capture"] for s in old.get(role, []) if re.fullmatch(r"[0-9a-f]{64}", mapping.get(s, {}).get("capture", ""))})
    oldtrain, dev = oldcaptures("train"), oldcaptures("validation")
    ood_ids = ["mipnerf360/" + s for s in MIP360] + ["nerfbusters/" + s for s in NERFBUSTERS]
    for scene in ood_ids:
        dataset, name = scene.split("/")
        sources={account: data[account]["ood"][dataset]["extracted"][name] for account in ACCOUNTS}
        available=next((r for r in sources.values() if r.get('metadata_status')=='RAW_METADATA_READY'), None)
        record=dict(dataset=dataset, scene=name, role="ood", status="BLOCKED_DATA_ADMISSION", account_sources=sources)
        if available:
            record.update(frames=available['frames'], views={str(v):ood_camera_split(dataset,available['frames'],v) for v in VIEWS},
                          metadata_status="CAMERA_SPLIT_METADATA_READY",preprocessing_blocker=available['preprocessing_blocker'])
        else:
            record['views']={str(v): {"input_camera_ids": None, "evaluation_camera_ids": None, "status": "NOT_INVENTED_DATA_PENDING"} for v in VIEWS}
        splits[scene]=record
    audit = dict(status="MAIN_SPLIT_METADATA_PASS_OOD_PENDING" if not issues else "BLOCKED",
        generated_utc=datetime.now(timezone.utc).isoformat(), no_submissions=True,
        official_count=140, train_count=len(train), test_count=len(test), ood_count=21,
        train_test_intersection=sorted(set(train) & set(test)),
        old32_train_full_capture_ids=oldtrain, old32_train_legacy_non_DL3DV=[s for s in old.get("train", []) if not s.startswith("dl3dv_")],
        old32_intersection_new_train=sorted(set(oldtrain) & set(train)), old32_intersection_new_test=sorted(set(oldtrain) & set(test)),
        prior_four_dev_full_capture_ids=dev, prior_four_dev_intersection_new_train=sorted(set(dev) & set(train)),
        prior_four_dev_intersection_new_test=sorted(set(dev) & set(test)),
        historical_models_allowed_as_initialization=False, fresh_same_official_base_and_LoRA_required=True,
        main_camera_split_conditions=len([k for k in splits if k.startswith('dl3dv_')])*3,
        reconstruction_tasks_main=MAIN_CASES, reconstruction_tasks_ood=OOD_CASES,
        historical_test_exposure="Fixed28 list preserved; previous final28 work/plans must be disclosed independently of current training isolation",
        geometry_disclosure="Publisher full-capture SfM poses; point/filter/recolor admission must restrict photo evidence to selected3/6/9 inputs",
        sparse_rule="Explicit3/6/9 nearest-even acquisition-order split; differs from old8 continuous-subsegment selection; same split allmethods; admission pending",
        image_pixels="Prior completed dataset receipt retained; not newly decoded/hashed during this metadata-only pass",
        ood_camera_metadata_ready=[k for k in ood_ids if splits[k].get('metadata_status')=='CAMERA_SPLIT_METADATA_READY'],
        blockers=issues+[{"issue":"OOD_SCENE_CAMERA_ADMISSION_PENDING","scenes":ood_ids}],
        scientific_admission="PENDING canonical undistortion/crop, geometry filtering, path eligibility and GPU gates",
        official140_source=str(official_path), official140_sha256=hashlib.sha256(official_path.read_bytes()).hexdigest(),
        frozen28_source=str(test_path), frozen28_sha256=hashlib.sha256(test_path.read_bytes()).hexdigest(),
        nerfbusters_expected_scene_source=NERFBUSTERS_SOURCE)
    for name, ids in (("train_scene_ids.txt", train), ("test_scene_ids.txt", test), ("ood_scene_ids.txt", ood_ids)):
        (dest/name).write_text("\n".join(ids)+"\n",encoding="utf-8")
    save(dest/"camera_splits.json",dict(schema_version=1,scenes=splits,protocol="prepare-only metadata; incomplete OOD explicitly blocked"))
    save(dest/"split_audit.json",audit)
    save(dest/"data_inventory.json",dict(schema_version=1,accounts={a:dict(index=d["index"],complete_raw_scenes=len(d["scenes"]),raw_frames=sum(x["frame_count"] for x in d["scenes"].values()),ood=d["ood"],errors=d["errors"],snapshot_file="metadata_"+a+".json") for a,d in data.items()},split_audit=audit))
    return audit


def repair_training_paths(dest, maximum_shift=32):
    """Pose-only frozen admission; never read an image or an evaluation score.

    Keep uniform inputs whenever admissible. For a blocked training condition,
    try exactly one reference shifted at most32 acquisition slots, ordered by
    displacement then resulting index tuple. Only if none works, try two with
    each bounded32; only then try full-range one-reference displacement. Numeric
    path/crop/geometry gates are never relaxed. Test and
    OOD inputs remain unchanged; failed conditions remain in the manifest.
    """
    import itertools
    import numpy as np
    from camera_math import opengl_to_cv,camera_distances
    from scale399_preparation import eligible_paths
    if maximum_shift!=32:raise ValueError('Predeclared conservative32-slot bound is fixed')
    dest=Path(dest);document=load(dest/'camera_splits.json');started=time.monotonic()
    source=load(dest/'source_snapshots/preparation_external_sources.json')['scripts/consistency_gs_scale_20261025/contracts.py']
    if hashlib.sha256(source['source'].encode()).hexdigest()!=source['sha256']:raise ValueError('Native mode source changed')
    tree=ast.parse(source['source']);fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='modes')
    context={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'pinned_native_modes','exec'),context)
    mode_indices=context['modes'];records=[];adjustments=[]
    algorithm='Uniform first; one-reference shift within32 ordered(L1,index tuple); ifnone two-reference shifts each<=32; ifstillnone full-range one-reference ordered(L1,index tuple); trainingonly/noGT/rgb/score; unchanged geometry thresholds'
    unchanged_nontrain=digest({s:r['views'] for s,r in document['scenes'].items() if r['role']!='train'})
    for scene,record in document['scenes'].items():
        if record['role']!='train':continue
        rows=[dict(camera_id=f['camera_id'],w2c=opengl_to_cv(f['transform_matrix']).tolist()) for f in record['frames']]
        distances=camera_distances(rows);n=len(rows)
        for view in VIEWS:
            split=record['views'][str(view)];original=uniform_indices(n,view);selected=None;attempts=0
            def probe(indices):
                nonlocal attempts
                attempts+=1
                try:return eligible_paths(rows,indices,mode_indices,distance_angle=distances)
                except ValueError as exc:
                    if not str(exc).startswith('No admissible real49-frame path'):raise
                    return None
            result=probe(original)
            if result: selected=original
            tier='uniform'
            if selected is None:
                for moved in (1,2):
                    for displacement in range(1,moved*maximum_shift+1):
                        options=set()
                        for positions in itertools.combinations(range(view),moved):
                            amounts=[(displacement,)] if moved==1 else [(a,displacement-a) for a in range(1,displacement) if a<=maximum_shift and displacement-a<=maximum_shift]
                            for amount in amounts:
                                if any(x>maximum_shift for x in amount):continue
                                for signs in itertools.product((-1,1),repeat=moved):
                                    candidate=original[:]
                                    for position,delta,sign in zip(positions,amount,signs):candidate[position]+=sign*delta
                                    if candidate!=sorted(set(candidate)) or candidate[0]<0 or candidate[-1]>=n:continue
                                    options.add(tuple(candidate))
                        for candidate in sorted(options):
                            result=probe(list(candidate))
                            if result:
                                selected=list(candidate);tier='bounded_'+str(moved)+'_reference';break
                        if selected is not None:break
                    if selected is not None:break
            if selected is None:
                for displacement in range(maximum_shift+1,n):
                    options=set()
                    for position in range(view):
                        for sign in (-1,1):
                            candidate=original[:];candidate[position]+=sign*displacement
                            if candidate==sorted(set(candidate)) and candidate[0]>=0 and candidate[-1]<n:options.add(tuple(candidate))
                    for candidate in sorted(options):
                        result=probe(list(candidate))
                        if result:
                            selected=list(candidate);tier='full_range_one_reference';break
                    if selected is not None:break
            if selected is None:
                records.append(dict(scene=scene,view=view,status='NO_ELIGIBLE_PATH',attempts=attempts,original_indices=original));continue
            if selected!=original:
                change=dict(scene=scene,capture=record['capture'],view=view,original_indices=original,final_indices=selected,
                    original_reference_ids=[rows[i]['camera_id'] for i in original],final_reference_ids=[rows[i]['camera_id'] for i in selected],
                    moved_references=sum(a!=b for a,b in zip(original,selected)),L1_index_displacement=sum(abs(a-b) for a,b in zip(original,selected)),
                    maximum_shift_fraction_of_capture=max(abs(a-b) for a,b in zip(original,selected))/(n-1),fallback_tier=tier,
                    reason='Uniform inputs had no eligible49-real-frame training path',algorithm=algorithm,attempts=attempts)
                adjustments.append(change);split['reference_admission_adjustment']=change
            split['input_indices']=selected
            split['input_camera_ids']=[rows[i]['camera_id'] for i in selected]
            split['reference_camera_ids']=split['input_camera_ids'][:]
            split['evaluation_camera_ids']=[r['camera_id'] for i,r in enumerate(rows) if i not in selected]
            split['supervision_only_camera_ids']=split['evaluation_camera_ids'][:]
            split['geometry_path_admission']='POSE_ONLY_PATH_PASS; pixels/points/GPU gates pending'
            split['training_path_count']=result['actual_paths']
            split['training_path_source_indices']=[p['indices'] for p in result['paths']]
            records.append(dict(scene=scene,capture=record['capture'],view=view,status='PASS_GEOMETRIC_PATH',actual_paths=result['actual_paths'],available_paths=result['available_paths'],
                                endpoint_indices=[x['endpoints'] for x in result['paths']],attempts=attempts))
    if digest({s:r['views'] for s,r in document['scenes'].items() if r['role']!='train'})!=unchanged_nontrain:
        raise ValueError('Evaluation camera split was changed')
    save(dest/'camera_splits.json',document)
    result=dict(status='POSE_METADATA_PASS' if all(x['status']=='PASS_GEOMETRIC_PATH' for x in records) and len(records)==336 else 'BLOCKED_PATHS',
        records=records,adjustments=adjustments,algorithm=algorithm,maximum_index_shift=32,seconds=time.monotonic()-started,
        gpu_used=False,pixel_decode=False,numerical_gates_unchanged=True,test_and_ood_references_unchanged=True,
        actual_path_count=sum(x.get('actual_paths',0) for x in records),actual_training_pairs=sum(x.get('actual_paths',0) for x in records)*3,
        canonicalization_point_geometry_gpu_gates='NOT_EXECUTED',camera_splits_sha256=hashlib.sha256((dest/'camera_splits.json').read_bytes()).hexdigest())
    save(dest/'training_path_metadata_audit.json',result)
    audit=load(dest/'split_audit.json');audit.update(training_path_metadata_audit=result,training_reference_rule=algorithm)
    save(dest/'split_audit.json',audit)
    inventory=load(dest/'data_inventory.json');inventory['split_audit']=audit;save(dest/'data_inventory.json',inventory)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("collect","build","path-audit"))
    parser.add_argument("--workspace",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output",type=Path)
    parser.add_argument("--helper",type=Path,default=Path("/workspace/client/.codex/skills/device/scripts/hpc_exec.py"))
    args=parser.parse_args();dest=args.output or args.workspace/"results/qss_scale399_prepare_20261108";dest.mkdir(parents=True,exist_ok=True)
    if args.action=="collect":
        with ThreadPoolExecutor(max_workers=2) as pool:
            values=list(pool.map(lambda a:collect(a,args.helper,dest),ACCOUNTS))
        print(json.dumps({v["account"]:{"scenes":len(v["scenes"]),"errors":v["errors"]} for v in values}))
    elif args.action=='build':
        result=build(args.workspace,dest);print(json.dumps({k:result[k] for k in ("status","train_count","test_count","ood_count","old32_intersection_new_test","prior_four_dev_intersection_new_test")}))
    else:
        result=repair_training_paths(dest);print(json.dumps({k:result[k] for k in ('status','actual_path_count','actual_training_pairs','adjustments','seconds')}))


if __name__=="__main__":main()
