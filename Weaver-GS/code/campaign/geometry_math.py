"""Publisher-world alignment from camera poses only, never image appearance."""
import numpy as np

def align_publisher_world(source_w2c,target_w2c):
    source=np.asarray(source_w2c,dtype=np.float64);target=np.asarray(target_w2c,dtype=np.float64)
    assert source.shape==target.shape and source.shape[1:]==(4,4) and len(source)>=3
    assert np.isfinite(source).all() and np.isfinite(target).all()
    a=np.linalg.inv(source);b=np.linalg.inv(target)
    # Orientations also constrain a nearly straight capture trajectory.
    rotations=b[:,:3,:3]@a[:,:3,:3].transpose(0,2,1)
    u,_,vt=np.linalg.svd(rotations.mean(0));sign=np.ones(3);sign[-1]=np.sign(np.linalg.det(u@vt));R=(u*sign)@vt
    x=a[:,:3,3];y=b[:,:3,3];xm=x.mean(0);ym=y.mean(0)
    xc=(x-xm)@R.T;yc=y-ym;den=float((xc*xc).sum());assert den>1e-12
    scale=float((xc*yc).sum()/den);assert np.isfinite(scale) and scale>0
    t=ym-scale*(R@xm)
    return scale,R,t

def transformed_w2c(source,scale,R,t):
    source=np.asarray(source);out=source.copy();out[...,:3,:3]=source[...,:3,:3]@R.T
    out[...,:3,3]=scale*source[...,:3,3]-np.einsum('...ij,j->...i',out[...,:3,:3],t)
    return out

def check_pose_alignment(source,target,transform):
    actual=transformed_w2c(source,*transform);target=np.asarray(target)
    centers=np.linalg.inv(target)[...,:3,3];spread=max(float(np.linalg.norm(centers-centers.mean(0),axis=1).max()),1e-8)
    position=float(np.linalg.norm(np.linalg.inv(actual)[...,:3,3]-centers,axis=1).max()/spread)
    rotation=float(np.max(np.abs(actual[...,:3,:3]-target[...,:3,:3])))
    assert position<1e-5 and rotation<2e-5,('Publisher camera identity/coordinate mismatch',position,rotation)
    return dict(max_center_error_relative=position,max_rotation_matrix_abs=rotation,checked_cameras=len(target))
