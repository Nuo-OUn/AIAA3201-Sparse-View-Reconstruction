"""Fetch public source dependencies at exact revisions; never download weights."""
from pathlib import Path
import argparse,subprocess
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--dinov2',action='store_true');a=p.parse_args()
    if not a.dinov2:p.error('Specify --dinov2')
    target=ROOT/'external/dinov2';rev='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
    if target.exists():
        actual=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
        dirty=subprocess.check_output(['git','-C',str(target),'status','--porcelain'],text=True).strip()
        if actual!=rev or dirty:raise RuntimeError('Existing dependency differs; preserve it and choose a fresh folder')
    else:
        target.parent.mkdir(exist_ok=True)
        subprocess.run(['git','clone','--filter=blob:none','--no-checkout','https://github.com/facebookresearch/dinov2.git',str(target)],check=True)
        subprocess.run(['git','-C',str(target),'checkout','--detach',rev],check=True)
    print('Pinned DINOv2 source ready; set WEAVER_DINO_CODE and WEAVER_DINO_WEIGHTS for feature extraction.')
if __name__=='__main__':main()
