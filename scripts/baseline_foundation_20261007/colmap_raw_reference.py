"""Independent Re10k course ZIP -> raw -> prepared metadata chain audit.

Read PNG headers and file hashes only; no heldout RGB decoding/metric fitting.
Does not assert that the course conversion is sensor ground truth.
"""
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/baseline_foundation_20261007/colmap/raw_reference"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def png_size(path):
    with path.open("rb") as stream:
        header=stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError("Expected PNG IHDR")
    return list(struct.unpack(">II",header[16:24]))


def multiply(a,b):
    w,x,y,z=a;v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])


def pose_from_hamilton(row):
    x,y,z,w=row["cam_quat"]
    q=np.array([w,x,y,z],dtype=float);q/=np.linalg.norm(q)
    conjugate=q*np.array([1,-1,-1,-1])
    pose=np.eye(4)
    pose[:3,:3]=np.column_stack([multiply(multiply(q,np.r_[0.,v]),conjugate)[1:] for v in np.eye(3)])
    pose[:3,3]=row["cam_trans"]
    return pose


def run():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("Preserve existing raw-chain evidence")
    criteria={"declared_before_measurement":True,"script_sha256":sha(__file__),
              "float64_max_abs_tolerance":2048*np.finfo(np.float64).eps,
              "exact_checks":"file names, IDs, byte hashes, metadata row copies, splits, PNG dimensions",
              "quaternion_reference":"independent Hamilton sandwich, XYZW->WXYZ, normalized",
              "intrinsic_reference":"raw normalized fx*W, fy*H, cx*W, cy*H; then independent half-pixel resize affine",
              "no_heldout_rgb_decoding":True,"no_scores_or_pose_fitting":True,
              "scope":"course ZIP and raw files to prepared representation; upstream course conversion and pixel-origin semantics remain unverified"}
    save(OUT/"criteria.json",criteria)
    raw=ROOT/"data/raw/Re10k-1";prepared=ROOT/"data/prepared/Re10k-1"
    cameras=read(raw/"cameras.json");intrinsics=read(raw/"intrinsics.json")
    manifest=read(prepared/"manifest.json");reference=read(prepared/"eval_reference.json")
    extraction=read(ROOT/"data/raw/extraction.json")
    receipt=read(prepared/"reference_verification.json")
    by_name={r["image_name"]:r for r in cameras}
    refs={r["image_name"]:r for r in reference["frames"]}
    files=sorted((raw/"images").glob("*.png"))
    names=[p.name for p in files]
    if len(by_name)!=len(cameras) or set(names)!=set(by_name) or names != [r["image_name"] for r in manifest["frames"]] or set(names)!=set(refs):
        raise ValueError("Raw/manifest/reference image names are not one-to-one")
    extracted={r["path"]:r for r in extraction["files"]}
    source_metadata={r["path"]:r["sha256"] for r in manifest["source_metadata"]}
    archive=ROOT/"data/downloads/Project4.zip"
    archive_sha=sha(archive)
    if archive_sha != extraction["archive_sha256"]:
        raise ValueError("Course archive differs from extraction receipt")
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for name in ("cameras.json","intrinsics.json"):
            key="Re10k-1/"+name
            h=sha(raw/name)
            if h!=hashlib.sha256(z.read(key)).hexdigest() or h!=extracted[key]["sha256"] or h!=source_metadata[key]:
                raise ValueError("Raw metadata is not the exact course ZIP member")
        for index,path in enumerate(files):
            row=by_name[path.name];frame=manifest["frames"][index];ref=refs[path.name]
            key="Re10k-1/images/"+path.name
            target=prepared/frame["processed_path"]
            size,newsize=png_size(path),png_size(target)
            source_hash,target_hash=sha(path),sha(target)
            archive_hash=hashlib.sha256(z.read(key)).hexdigest()
            width,height=size;newwidth,newheight=newsize
            sx,sy=newwidth/width,newheight/height
            affine=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
            k=np.array([[row["fx"]*width,0,row["cx"]*width],[0,row["fy"]*height,row["cy"]*height],[0,0,1.]])
            processed=np.array([[k[0,0]*sx,0,(k[0,2]+.5)*sx-.5],[0,k[1,1]*sy,(k[1,2]+.5)*sy-.5],[0,0,1.]])
            pose=pose_from_hamilton(row)
            split="test" if index%8==0 else "validation" if index%8==4 else "train"
            delta=max(float(np.max(np.abs(k-np.asarray(ref["K_original"])))),float(np.max(np.abs(processed-np.asarray(ref["K_processed"])))),
                      float(np.max(np.abs(pose-np.asarray(ref["candidate_c2w_unverified"])))),float(np.max(np.abs(affine-np.asarray(frame["original_to_processed_resize_affine"])))))
            exact=(source_hash==frame["source_sha256"]==extracted[key]["sha256"]==archive_hash
                   and target_hash==frame["processed_sha256"] and frame["source_path"]==key and size==frame["original_size"]
                   and newsize==frame["processed_size"] and frame["original_index"]==ref["original_index"]==row["cam_id"]==index
                   and frame["split"]==ref["split"]==split and ref["processed_path"]==frame["processed_path"]==f"{split}/images/{path.name}"
                   and ref["raw_camera"]==row and ref["source_sha256"]==sha(raw/"cameras.json") and ref["source"]=="cameras.json"
                   and all(row[key]==intrinsics[key] for key in ("fx","fy","cx","cy")) and not any(ref["distortion_original"]+ref["distortion_processed"]))
            rows.append({"name":path.name,"original_index":index,"split":split,"timestamp":row["timestamp"],"status":"PASS" if exact and delta<=criteria["float64_max_abs_tolerance"] else "FAIL",
                         "source_sha256":source_hash,"processed_sha256":target_hash,"raw_and_prepared_bytes_identical":source_hash==target_hash,
                         "size":size,"processed_size":newsize,"max_numeric_abs_delta":delta,"normalized_fx_fy_ratio":row["fx"]/row["fy"]})
    save(OUT/"per_frame.json",rows)
    counts={split:sum(r["split"]==split for r in rows) for split in ("train","validation","test")}
    train_names={r["name"] for r in rows if r["split"]=="train"}
    verification_bound=(receipt["verified"] and receipt["train_rgb_only"] and receipt["reference_sha256"]==sha(prepared/"eval_reference.json")
                        and all(set(p["names"]).issubset(train_names) for p in receipt["evidence"]))
    summary={"status":"PASS_COURSE_RAW_TO_PREPARED" if all(r["status"]=="PASS" for r in rows) and verification_bound else "FAIL",
             "frames":len(rows),"counts":counts,"all_raw_prepared_bytes_identical":all(r["raw_and_prepared_bytes_identical"] for r in rows),
             "max_numeric_abs_delta":max(r["max_numeric_abs_delta"] for r in rows),"normalized_intrinsics":intrinsics,
             "raw_fx_fy_ratio":intrinsics["fx"]/intrinsics["fy"],"all_intrinsics_constant":True,
             "timestamp_strictly_increasing":all(a["timestamp"]<b["timestamp"] for a,b in zip(rows,rows[1:])),
             "existing_pose_convention_receipt_bound":verification_bound,"existing_selected_convention":receipt["selected_convention"],
             "pose_reference_kind":"SLAM/bundle-adjusted dataset reference, not sensor ground truth; exact upstream course conversion unverified",
             "dataset_primary_sources":[{"url":"https://google.github.io/realestate10k/","claim":"RealEstate10K trajectories derived by SLAM and bundle adjustment"},
                                        {"url":"https://google.github.io/realestate10k/download.html","claim":"Original text trajectories have video URL, timestamps, normalized K and row-major world-to-camera 3x4 P; K scaled by width/height"}],
             "unverified":["Course cameras.json lacks original video URL/clip trajectory identifier/conversion script, so exact course-to-upstream mapping cannot be independently confirmed",
                           "Raw normalized pixel origin (corner versus integer center) is not independently proved by this numeric-copy audit; evaluation +0.5 adapter is a declared project convention",
                           "Large COLMAP/reference rotation discrepancy cause remains unverified; no focal or alignment change based on test scores"],
             "sources":{str(p.relative_to(ROOT)):sha(p) for p in (raw/"cameras.json",raw/"intrinsics.json",prepared/"manifest.json",prepared/"eval_reference.json",prepared/"reference_verification.json",ROOT/"data/raw/extraction.json")},
             "archive_sha256":archive_sha,"criteria_sha256":sha(OUT/"criteria.json"),"per_frame_sha256":sha(OUT/"per_frame.json")}
    save(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    run()
