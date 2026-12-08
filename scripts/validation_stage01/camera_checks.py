"""Independent camera checks; inputs and trained models are strictly read-only.

CPU: known Hamilton quaternions, hand-derived R(X-C), crop/resize/pad,
Brown-Conrady sampling checked using OpenCV's independent projectPoints.
GPU: pristine stock COLMAP reader -> loadCam -> Camera -> render versus the
project full-K camera, on one predetermined TRAIN image from each of nine runs.
Stock's centered-principal-point limitation is measured, never treated as a
failure of a correct off-center camera. No training/evaluation RGB tuning occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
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

COMMIT = "54c035f7834b564019656c3e3fcc3646292f727d"
VALIDATION = ROOT / "runs/validation_stage01_20261007"
CPU_OUTPUT = VALIDATION / "stage1_camera_cpu"
GPU_OUTPUT = VALIDATION / "stage1_camera_gpu"
SCENES = ["Waymo-405841", "DL3DV-2", "Re10k-1"]
METHODS = ["colmap", "vggt", "vggt_omega"]


def criteria():
    """Fixed before reading scores or rendering; never adapt to observed errors."""
    return {
        "schema_version": 1,
        "selection": "lexicographically middle registered TRAIN image; 3 scenes x 3 initializers; iteration 30000",
        "cpu_float64_max_abs": 1e-10,
        "cpu_projection_pixels_max_abs": 1e-9,
        "undistort_uint8_max_abs": 1,
        "stock_centered_max_offset_pixels": 1e-7,
        "gpu_matrix_scaled_max_abs": float(64 * np.finfo(np.float32).eps),
        "gpu_projection_pixels_max_abs": 1e-3,
        "gpu_canonical_rgb_max_abs": 1e-6,
        "gpu_canonical_rgb_rmse": 1e-7,
        "gpu_source_rgb_max_abs": 2 / 255,
        "gpu_source_rgb_rmse": .1 / 255,
        "justification": {
            "cpu": "Known moderate-scale fixtures: float64 roundoff allowance; integer RGB sampling allows one rounding level.",
            "matrix": "64 float32 eps after normalization by max(1, reference magnitude), covering quaternion/loading/inversion/multiplication roundoff.",
            "projection": "Subpixel absolute accuracy (0.001 pixel) on predefined positive-depth 3D probes; no image-score-based threshold.",
            "canonical_rgb": "Same official float32 pose and centered K: direct arithmetic-path parity, no image shift permitted.",
            "source_rgb": "Independent float64 COLMAP pose reconstruction can perturb float32 edge rasterization: at most 2 uint8 levels at isolated pixels and 0.1 level RMS.",
        },
        "offcenter_policy": "Stock ignores cx/cy. Actual off-center stock RGB difference is descriptive, not pass/fail. Analytic full-K projection and centered counterfactual controls remain required.",
        "scope_limits": ["No test or validation RGB", "No GT/reference poses", "No optimization or parameter updates",
                         "No claim that centered counterfactual is the original training camera",
                         "Does not validate upstream neural pixel-center conventions or camera estimation accuracy",
                         "Undistortion check covers the implemented Brown-Conrady sampler on synthetic fixtures, not correctness of dataset calibration metadata"],
    }


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # All destinations are inside this run's freshly created evidence directory.
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def fresh_output(path, expected):
    path = path.resolve()
    if path != expected.resolve():
        raise ValueError(f"This validation stage may write only to {expected}")
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("Existing validation evidence is retained; this script never overwrites a prior run")
    path.mkdir(parents=True, exist_ok=True)
    return path


def difference(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    delta = left - right
    return {"max_abs": float(np.max(np.abs(delta))), "rmse": float(np.sqrt(np.mean(delta * delta))),
            "scaled_max_abs": float(np.max(np.abs(delta)) / max(1., np.max(np.abs(right)))),
            "exact_equal": bool(np.array_equal(left, right))}


def hamilton(a, b):
    """Independent reference: quaternion product, not the project's matrix formula."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw], dtype=np.float64)


def reference_rotation(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / math.sqrt(float(q @ q))
    conjugate = q * [1, -1, -1, -1]
    return np.column_stack([hamilton(hamilton(q, np.r_[0., basis]), conjugate)[1:]
                            for basis in np.eye(3)])


def reference_camera(q, t):
    rotation = reference_rotation(q)
    center = -rotation.T @ np.asarray(t, dtype=np.float64)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, t
    return rotation, center, pose


def reference_pixels(world, rotation, center, k):
    # Explicit dot products are an independent implementation of R(X-C).
    camera = np.array([[float(row @ (point-center)) for row in rotation] for point in world])
    return np.column_stack([k[0, 0]*camera[:, 0]/camera[:, 2]+k[0, 2],
                            k[1, 1]*camera[:, 1]/camera[:, 2]+k[1, 2]])


def raster_pixels(world, pose, projection, width, height):
    homogeneous = np.column_stack([world, np.ones(len(world))])
    clip = (projection @ pose @ homogeneous.T).T
    ndc = clip[:, :2] / clip[:, 3:4]
    return ((ndc + 1) * [width, height] - 1) / 2


def reference_colmap(path):
    """Small independent text parser: no project geometry or binary fallback."""
    path = Path(path)
    cameras, images = {}, {}
    for line in (path / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = line.split(); cid, kind, width, height = int(row[0]), row[1], int(row[2]), int(row[3])
        values = list(map(float, row[4:]))
        if kind == "PINHOLE" and len(values) == 4:
            fx, fy, cx, cy = values
        elif kind == "SIMPLE_PINHOLE" and len(values) == 3:
            fx, cx, cy = values; fy = fx
        else:
            raise ValueError("Independent parser requires an explicit undistorted pinhole model")
        cameras[cid] = {"width": width, "height": height, "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])}
    lines = iter((path / "images.txt").read_text().splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = line.split(maxsplit=9)
        if len(row) != 10:
            raise ValueError("Malformed COLMAP pose record")
        observation = next(lines, None)
        if observation is None or len(observation.split()) % 3:
            raise ValueError("Missing/malformed COLMAP observations")
        name = row[9]
        if name in images or Path(name).name != name:
            raise ValueError("Camera names must be unique and flat")
        images[name] = {"id": int(row[0]), "camera_id": int(row[8]),
                        "q": np.array(list(map(float, row[1:5]))), "t": np.array(list(map(float, row[5:8])))}
    return cameras, images


def cpu_checks(output):
    from p4 import geometry as project
    from p4.data import resize_affine, undistort_rgb
    import cv2
    output = fresh_output(output, CPU_OUTPUT)
    frozen = criteria()
    write_json(output / "criteria.json", frozen)  # Before evaluating any fixture.
    report = {"status": "running", "criteria_sha256": digest_file(output / "criteria.json"),
              "script_sha256": digest_file(__file__), "cases": [], "input_scope": "synthetic_only",
              "reference_implementation": "Hamilton sandwich + hand-derived R(X-C); OpenCV projectPoints + independent scalar bilinear sampler"}
    def check(name, actual, expected, tolerance=None, **details):
        stats = difference(actual, expected)
        tolerance = frozen["cpu_float64_max_abs"] if tolerance is None else tolerance
        report["cases"].append({"name": name, "passed": stats["max_abs"] <= tolerance,
                                "difference": stats, "max_abs_limit": tolerance, **details})
    root_half = math.sqrt(.5)
    cases = [("identity", [1, 0, 0, 0], np.eye(3)),
             ("z90", [root_half, 0, 0, root_half], np.array([[0,-1,0],[1,0,0],[0,0,1]])),
             ("y90", [root_half,0,root_half,0], np.array([[0,0,1],[0,1,0],[-1,0,0]])),
             ("x180", [0,1,0,0], np.diag([1,-1,-1]))]
    center = np.array([1.25, -2.5, .75])
    k = np.array([[431.7, 0, 319.2], [0, 407.3, 238.4], [0, 0, 1.]])
    local = np.array([[-.5,-.3,2.], [.2,.4,3.], [1.1,-.4,5.], [0,0,1.]])
    fixture = output / "fixtures/colmap"
    fixture.mkdir(parents=True)
    (fixture / "cameras.txt").write_text("1 PINHOLE 640 480 431.7 407.3 319.2 238.4\n")
    text = []
    for index, (name, q, known_r) in enumerate(cases, 1):
        t = -known_r @ center
        rotation, recovered_center, pose = reference_camera(q, t)
        check(name + "_reference_rotation_vs_known", rotation, known_r)
        check(name + "_project_quaternion", project.qvec_to_rotmat(q), known_r)
        check(name + "_quaternion_sign", project.qvec_to_rotmat(-np.array(q)), known_r)
        check(name + "_center_from_translation", project.camera_centers(pose), center)
        check(name + "_reference_center", recovered_center, center)
        world = local @ known_r + center
        manual = reference_pixels(world, known_r, center, k)
        projected, _ = project.project_points(world, pose, k)
        check(name + "_project_pixels", projected, manual, frozen["cpu_projection_pixels_max_abs"])
        raster = raster_pixels(world, pose, project.projection_matrix_from_k(k, 640, 480), 640, 480)
        check(name + "_ndc_halfpixel", raster, manual - .5, frozen["cpu_projection_pixels_max_abs"])
        values = " ".join(format(float(v), ".17g") for v in [*q, *t])
        text.extend([f"{index} {values} 1 {name}.png", ""])
    (fixture / "images.txt").write_text("\n".join(text) + "\n")
    (fixture / "points3D.txt").write_text("# empty synthetic camera-only fixture\n")
    ref_cameras, ref_images = reference_colmap(fixture)
    parsed = project.read_colmap_text(fixture)
    for image in parsed.images.values():
        ref = ref_images[image.name]
        check("colmap_text_" + image.name, image.w2c, reference_camera(ref["q"], ref["t"])[2])
    check("colmap_text_K", parsed.cameras[1].K, ref_cameras[1]["K"])
    scale, crop, pad = np.array([.6,.75]), np.array([13.,7.]), np.array([4.,11.])
    direct_k = k.copy()
    direct_k[0,0] *= scale[0]; direct_k[1,1] *= scale[1]
    direct_k[:2,2] = (k[:2,2]-crop)*scale+pad
    affine = project.image_affine(scale, crop, pad)
    check("crop_resize_pad_intrinsics", project.intrinsics_after_affine(k, affine), direct_k)
    check("crop_resize_pad_inverse", project.intrinsics_before_affine(direct_k, affine), k)
    pixel = np.array([91.4, 83.2, 1.])
    check("crop_resize_pad_points", (affine @ pixel)[:2], (pixel[:2]-crop)*scale+pad)
    resized = resize_affine((640,480), (384,360))
    hand_integer = np.array([[(.6),0,(.6-1)/2],[0,.75,(.75-1)/2],[0,0,1.]])
    check("Pillow_integer_resize_halfpixel", resized, hand_integer)
    integer_k = k.copy(); integer_k[:2,2] -= .5
    boundary_resized = np.diag([.6,.75,1.]) @ k
    integer_resized = resized @ integer_k; integer_resized[:2,2] += .5
    check("integer_and_boundary_resize_agree", integer_resized, boundary_resized)
    height, width = 48, 64
    y,x = np.indices((height,width))
    pixels = np.stack([2*x+y, x+3*y, 3*x+y//2], -1).astype(np.uint8)
    uk = np.array([[58.,0,30.2],[0,55.,22.7],[0,0,1.]])
    distortion = np.array([.035,-.013,.002,-.003,.005])
    rays = np.column_stack([(x.ravel()-uk[0,2])/uk[0,0], (y.ravel()-uk[1,2])/uk[1,1], np.ones(width*height)])
    uv = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), uk, distortion)[0].reshape(height,width,2)
    reference = np.zeros_like(pixels)
    for row in range(height):
        for col in range(width):
            u,v = uv[row,col]; ix,iy = math.floor(u),math.floor(v); sample=np.zeros(3)
            for sx in (ix,ix+1):
                for sy in (iy,iy+1):
                    if 0 <= sx < width and 0 <= sy < height:
                        sample += pixels[sy,sx] * (1-abs(u-sx)) * (1-abs(v-sy))
            reference[row,col] = np.clip(np.rint(sample),0,255)
    actual = np.asarray(undistort_rgb(Image.fromarray(pixels), uk, distortion.tolist()))
    check("Brown_Conrady_vs_OpenCV_ray_projection", actual, reference, frozen["undistort_uint8_max_abs"],
          distortion_order="k1,k2,p1,p2,k3", maximum_opencv_distortion_pixels=float(np.abs(uv-np.stack([x,y],-1)).max()))
    check("zero_distortion_identity", np.asarray(undistort_rgb(Image.fromarray(pixels),uk,[0]*5)), pixels, 0)
    # Negative controls establish that the chosen probes detect common mistakes.
    r = cases[1][2]; world=local@r+center; correct=reference_pixels(world,r,center,k)
    wrong=reference_pixels(world,r.T,center,k)
    sensitivity=float(np.max(np.abs(wrong-correct)))
    report["negative_controls"]={"transpose_error_pixels":sensitivity,
                                  "half_pixel_omission_error_pixels":.5,
                                  "required_detectable_pixels":.1}
    report["all_passed"] = all(item["passed"] for item in report["cases"]) and sensitivity > .1
    report["status"] = "complete" if report["all_passed"] else "failed"
    write_json(output / "summary.json", report)
    return report


def stock_backend(vendor):
    """Official reference path: no project loader, adapter, or geometry helper."""
    vendor = vendor.resolve()
    commit = subprocess.check_output(["git","-C",str(vendor),"rev-parse","HEAD"],text=True).strip()
    changed = subprocess.check_output(["git","-C",str(vendor),"diff","--name-only","HEAD"],text=True).strip()
    if commit != COMMIT or changed:
        raise ValueError("Reference vendor must be the pristine pinned commit")
    for name in ("scene","utils","arguments","gaussian_renderer"):
        if name in sys.modules:
            raise RuntimeError("GPU validation must run in a fresh Python process")
    sys.path.insert(0,str(vendor))
    torch=importlib.import_module("torch")
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU validation requires an allocated HPC GPU job")
    scene=importlib.import_module("scene")
    return SimpleNamespace(torch=torch, GaussianModel=scene.GaussianModel,
        render=importlib.import_module("gaussian_renderer").render,
        readers=importlib.import_module("scene.dataset_readers"),
        colmap=importlib.import_module("scene.colmap_loader"),
        loadCam=importlib.import_module("utils.camera_utils").loadCam, commit=commit,
        vendor_sources={name:digest_file(vendor/name) for name in ["scene/cameras.py","scene/colmap_loader.py",
            "scene/dataset_readers.py","utils/camera_utils.py","utils/graphics_utils.py","gaussian_renderer/__init__.py"]})


def gpu_checks(args):
    frozen=read_json(args.criteria)
    if frozen != criteria():
        raise ValueError("Criteria must exactly match the predeclared CPU criteria; do not tune to results")
    cpu=read_json(args.criteria.parent/"summary.json")
    if not cpu.get("all_passed") or cpu.get("criteria_sha256") != digest_file(args.criteria):
        raise ValueError("The independent CPU camera checks must pass before GPU comparison")
    if cpu.get("script_sha256") != digest_file(__file__):
        raise ValueError("Script changed after CPU validation; retain prior evidence and review before rerunning")
    output=fresh_output(args.output or GPU_OUTPUT,GPU_OUTPUT)
    write_json(output/"criteria.json",frozen)
    report={"schema_version":1,"status":"running","cases":[],"model_updated":False,
        "held_out_rgb_accessed":False,"reference_poses_accessed":False,
        "started_utc":datetime.now(timezone.utc).isoformat(),"criteria_sha256":digest_file(args.criteria),
        "script_sha256":digest_file(__file__),"reference_uses_project_geometry":False,
        "reference_uses_full_k_adapter":False,
        "project_sources":{name:digest_file(ROOT/name) for name in ["p4/geometry.py","p4/train.py","p4/data.py"]}}
    write_json(output/"summary.json",report)
    start=time.perf_counter()
    try:
        backend=stock_backend(args.vendor)
        # Project imports happen only after unpatched official reference imports.
        from p4 import geometry as project
        from p4.train import build_render_camera
        torch=backend.torch
        report.update(vendor_commit=backend.commit,vendor_sources=backend.vendor_sources,
                      torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0))
        pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
        for scene_name in SCENES:
            for method in METHODS:
                base=args.runs_root/scene_name/method; dataset=base/"dataset"; model=base/"gs"
                manifest=read_json(dataset/"manifest.json");config=read_json(model/"run_config.json")
                if manifest.get("split")!="train" or manifest.get("diagnostic") or config.get("diagnostic"):
                    raise ValueError("Only the original formal train-only Part 1 snapshots are allowed")
                if any(config.get(k) for k in ["exposure","depth_supervision","antialiasing"]):
                    raise ValueError("Unsupported original renderer flags")
                cameras,images=reference_colmap(dataset/"sparse/0")
                names=sorted(images);name=names[len(names)//2]; item=images[name]; calibration=cameras[item["camera_id"]]
                frame={f['name']:f for f in manifest['frames']}[name]
                image_path=dataset/"images"/name
                if name not in config['training_images'] or name in manifest.get('test_names',[]) or digest_file(image_path)!=frame['sha256']:
                    raise ValueError("Selected image is not the exact recorded training RGB")
                width,height=calibration['width'],calibration['height']; k=calibration['K']
                if Image.open(image_path).size!=(width,height):
                    raise ValueError("Camera dimensions and training image differ")
                metadata_path=model/"point_cloud/iteration_30000/metadata.json"
                metadata=read_json(metadata_path);ply=metadata_path.parent/"point_cloud.ply"
                if metadata['iteration']!=30000 or digest_file(ply)!=metadata['ply_sha256']:
                    raise ValueError("Original snapshot bytes or iteration changed")
                native_ext=backend.colmap.read_extrinsics_text(str(dataset/"sparse/0/images.txt"))
                native_int=backend.colmap.read_intrinsics_text(str(dataset/"sparse/0/cameras.txt"))
                native_ext={key:ext for key,ext in native_ext.items() if ext.name==name}
                infos=backend.readers.readColmapCameras(native_ext,native_int,None,str(dataset/"images"),"",[])
                stock=backend.loadCam(SimpleNamespace(resolution=1,data_device='cpu',train_test_exp=False),0,infos[0],1.,False,False)
                r,c,reference_pose=reference_camera(item['q'],item['t'])
                project_pose=np.eye(4); project_pose[:3,:3]=project.qvec_to_rotmat(item['q']);project_pose[:3,3]=item['t']
                actual=build_render_camera(project_pose,k,width,height,torch)
                centered_k=k.copy();centered_k[0,2]=width/2;centered_k[1,2]=height/2
                centered=build_render_camera(project_pose,centered_k,width,height,torch)
                native_pose=stock.world_view_transform.T.detach().cpu().numpy()
                canonical=build_render_camera(native_pose,centered_k,width,height,torch)
                to_np=lambda tensor:tensor.detach().cpu().numpy()
                offset=k[:2,2]-[width/2,height/2]
                is_centered=bool(np.max(np.abs(offset))<=frozen['stock_centered_max_offset_pixels'])
                camera_points=np.array([[-.5,-.3,2.],[.2,.4,3.],[1.1,-.4,5.],[0,0,1.],[-1,.5,7.]])
                world=camera_points@r+c;reference=reference_pixels(world,r,c,k)-.5
                def gpu_pixels(camera):
                    points=torch.as_tensor(np.column_stack([world,np.ones(len(world))]),dtype=torch.float32,device='cuda')
                    clip=points@camera.full_proj_transform
                    ndc=clip[:,:2]/clip[:,3:4]
                    return to_np(((ndc+1)*torch.tensor([width,height],device='cuda')-1)/2)
                actual_pixels=gpu_pixels(actual);stock_pixels=gpu_pixels(stock)
                projections={'project_vs_manual':difference(actual_pixels,reference),
                    'stock_vs_centered_manual':difference(stock_pixels,reference-offset),
                    'actual_minus_stock_vs_expected_offset':difference(actual_pixels-stock_pixels,np.broadcast_to(offset,actual_pixels.shape))}
                matrices={'project_pose_vs_reference':difference(project_pose,reference_pose),
                    'stock_pose_vs_reference':difference(native_pose,reference_pose),
                    'stock_center_vs_manual':difference(to_np(stock.camera_center),c),
                    'project_center_vs_manual':difference(to_np(actual.camera_center),c),
                    'stock_vs_centered_world_view':difference(to_np(stock.world_view_transform),to_np(centered.world_view_transform)),
                    'stock_vs_centered_projection':difference(to_np(stock.projection_matrix),to_np(centered.projection_matrix)),
                    'stock_vs_centered_full_projection':difference(to_np(stock.full_proj_transform),to_np(centered.full_proj_transform))}
                gaussians=backend.GaussianModel(3);gaussians.load_ply(str(ply),use_train_test_exp=False)
                gaussians.active_sh_degree=metadata['active_sh_degree']
                background=torch.full((3,),float(bool(config.get('white_background'))),device='cuda')
                with torch.no_grad():
                    rgb=[backend.render(cam,gaussians,pipe,background,use_trained_exp=False)['render']
                         for cam in [stock,actual,centered,canonical]]
                    if not all(torch.isfinite(value).all().item() for value in rgb):
                        raise ValueError("Nonfinite render")
                    arrays=[to_np(value) for value in rgb]
                rgb_stats={'stock_vs_actual':difference(arrays[0],arrays[1]),
                    'stock_vs_centered_counterfactual':difference(arrays[0],arrays[2]),
                    'stock_vs_canonical_centered':difference(arrays[0],arrays[3])}
                source_pass=lambda stats:stats['max_abs']<=frozen['gpu_source_rgb_max_abs'] and stats['rmse']<=frozen['gpu_source_rgb_rmse']
                gates={'matrix_precision':all(v['scaled_max_abs']<=frozen['gpu_matrix_scaled_max_abs'] for v in matrices.values()),
                       'analytic_projection':all(v['max_abs']<=frozen['gpu_projection_pixels_max_abs'] for v in projections.values()),
                       'centered_counterfactual_rgb':source_pass(rgb_stats['stock_vs_centered_counterfactual']),
                       'canonical_centered_rgb':rgb_stats['stock_vs_canonical_centered']['max_abs']<=frozen['gpu_canonical_rgb_max_abs'] and rgb_stats['stock_vs_canonical_centered']['rmse']<=frozen['gpu_canonical_rgb_rmse'],
                       'actual_centered_rgb':source_pass(rgb_stats['stock_vs_actual']) if is_centered else None}
                case={'scene':scene_name,'method':method,'image_name':name,'image_sha256':frame['sha256'],
                    'ply_sha256':metadata['ply_sha256'],'iteration':30000,'active_sh_degree':metadata['active_sh_degree'],
                    'width':width,'height':height,'K':k.tolist(),'quaternion_wxyz':item['q'].tolist(),'t':item['t'].tolist(),
                    'manual_camera_center':c.tolist(),'independent_w2c':reference_pose.tolist(),
                    'stock_world_view':to_np(stock.world_view_transform).tolist(),'project_world_view':to_np(actual.world_view_transform).tolist(),
                    'stock_projection':to_np(stock.projection_matrix).tolist(),'project_projection':to_np(actual.projection_matrix).tolist(),
                    'probe_world_points':world.tolist(),'manual_array_pixels':reference.tolist(),'project_array_pixels':actual_pixels.tolist(),
                    'stock_array_pixels':stock_pixels.tolist(),'principal_point_offset_pixels':offset.tolist(),'stock_actual_K_supported':is_centered,
                    'matrix_differences':matrices,'projection_differences':projections,'rgb_differences':rgb_stats,'gates':gates,
                    'passed':all(v for v in gates.values() if v is not None),
                    'offcenter_result':'not_applicable' if is_centered else 'EXPECTED_STOCK_LIMITATION; actual RGB difference is descriptive only'}
                folder=output/scene_name/method;folder.mkdir(parents=True)
                for tag,array in zip(['stock','project_full_K','project_centered_counterfactual','project_canonical_centered'],arrays):
                    Image.fromarray(np.rint(np.clip(array.transpose(1,2,0),0,1)*255).astype(np.uint8)).save(folder/(tag+'.png'))
                write_json(folder/'summary.json',case);report['cases'].append(case);write_json(output/'summary.json',report)
                print(scene_name,method,'passed=',case['passed'],'centered=',is_centered,'gates=',gates,flush=True)
                del gaussians,stock,actual,centered,canonical,rgb,arrays
                gc.collect();torch.cuda.empty_cache()
        report.update(status='complete',all_passed=all(case['passed'] for case in report['cases']),wall_seconds=time.perf_counter()-start)
        write_json(output/'summary.json',report)
        return report
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error),wall_seconds=time.perf_counter()-start)
        write_json(output/'summary.json',report)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['cpu','gpu'],default='cpu')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--criteria',type=Path,default=CPU_OUTPUT/'criteria.json')
    parser.add_argument('--runs-root',type=Path,default=ROOT/'runs/part1')
    parser.add_argument('--vendor',type=Path,default=ROOT/'vendor/gaussian-splatting')
    args=parser.parse_args()
    result=cpu_checks(args.output or CPU_OUTPUT) if args.mode=='cpu' else gpu_checks(args)
    print(json.dumps({'status':result['status'],'all_passed':result['all_passed'],'cases':len(result['cases'])},indent=2))
    return 0 if result['all_passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
