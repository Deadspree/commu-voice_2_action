"""Raw-state diagnostics; no output clamping or hidden geometric correction."""
import numpy as np
from scipy.spatial.transform import Rotation
from .state import JOINTS

def metrics(prediction,target,previous,limits):
    p,t,b=map(np.asarray,(prediction,target,previous));d=p-t
    out={}
    for i,name in enumerate(JOINTS):out['angle_mae_deg/'+name]=float(np.degrees(np.abs(d[:,i])).mean())
    out['angle_mae_deg/mean']=float(np.degrees(np.abs(d[:,:9])).mean())
    for name,a,z in [('torso_position',9,12),('torso_linear_velocity',16,19),('torso_angular_velocity',19,22)]:
        out[name+'_error']=float(np.linalg.norm(d[:,a:z],axis=1).mean())
    for i,name in enumerate(('left_hand','right_hand','head')):
        for prefix,start in [('position',22),('velocity',31)]:
            a=start+3*i;out[name+'_'+prefix+'_error']=float(np.linalg.norm(d[:,a:a+3],axis=1).mean())
    n=np.linalg.norm(p[:,12:16],axis=1);good=np.isfinite(n)&(n>1e-8)
    out['invalid_quaternion_ratio']=float(1-good.mean())
    out['quaternion_norm_mae']=float(np.abs(n-1).mean())
    out['invalid_state_frame_ratio']=float((~np.isfinite(p).all(1)).mean())
    if good.any():
        dp=Rotation.from_quat(p[good,12:16]);dt=Rotation.from_quat(t[good,12:16])
        out['torso_orientation_error_deg']=float(np.degrees((dp*dt.inv()).magnitude()).mean())
    rad=np.radians(np.asarray(limits))
    out['joint_limit_violation_frame_ratio']=float(((p[:,:9]<rad[:,0])|(p[:,:9]>rad[:,1])).any(1).mean())
    out['state_error']=float(np.linalg.norm(d,axis=1).mean())
    out['persistence_state_error']=float(np.linalg.norm(b-t,axis=1).mean())
    moving=np.linalg.norm(t[:,:9]-b[:,:9],axis=1)>1e-4
    out['moving_frame_count']=int(moving.sum())
    if moving.any():
        out['moving_angle_mae_deg']=float(np.degrees(np.abs(d[moving,:9])).mean())
        out['moving_persistence_angle_mae_deg']=float(np.degrees(np.abs(b[moving,:9]-t[moving,:9])).mean())
    return out
