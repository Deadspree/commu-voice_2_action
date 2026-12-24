"""Versioned 40D state and Unity-to-canonical frame conversion."""
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ('body_yaw','body_pitch','right_arm_pitch','right_arm_roll','left_arm_pitch','left_arm_roll','head_pitch','head_yaw','head_roll')
ENDPOINTS = ('left_hand','right_hand','head')
C = np.array([[0.,0.,1.],[-1.,0.,0.],[0.,1.,0.]])
SLICES = {'joint_angles':(0,9),'torso_position':(9,12),'torso_orientation':(12,16),
          'torso_linear_velocity':(16,19),'torso_angular_velocity':(19,22),
          'endpoint_positions':(22,31),'endpoint_velocities':(31,40)}
MARKERS = [('base','Base_C',[0,1.08004,0]),('torso','Body_C',[0,2.55,0]),('head','Face_C',[0,2.15,-.14]),
           ('left_hand','Arm_L_C',[1.53253,-4.38327,.04293]),('right_hand','Arm_R_C',[-1.53253,-4.38327,.04293])]
SCHEMA = dict(version=1,dimension=40,joints=list(JOINTS),endpoints=list(ENDPOINTS),
              slices=SLICES,canonical_axes='X forward, Y left, Z up; right handed',
              unity_to_canonical=C.tolist(),quaternion_order='xyzw',angle_units='radians',
              source_length_units='Unity model units, not calibrated metres',
              spatial_scaling='divide positions and linear velocities by neutral base-to-head length',
              endpoint_velocity_definition='time derivative of torso-local coordinates',
              markers=[dict(name=n,parent=p,local_position=v,local_orientation_xyzw=[0,0,0,1]) for n,p,v in MARKERS],
              controller_mapping=['Body_C.euler.x','Body_C.euler.y','Arm_R_C.euler.x','Arm_R_C.euler.z',
                                  'Arm_L_C.euler.x','Arm_L_C.euler.z','Face_C.euler.x','Face_C.euler.y','Face_C.euler.z'])

SCHEMA['channels'] = [dict(name=name,start=SLICES[name][0],stop=SLICES[name][1],frame=frame,units=units,scaling=scaling)
    for name,frame,units,scaling in [('joint_angles', 'actuator coordinates', 'radians', 'none'), ('torso_position', 'base', 'reference lengths', 'divide by reference_length'), ('torso_orientation', 'base', 'unit quaternion xyzw', 'none'), ('torso_linear_velocity', 'base', 'reference lengths / second', 'divide by reference_length'), ('torso_angular_velocity', 'base', 'radians / second', 'none'), ('endpoint_positions', 'rotating torso', 'reference lengths', 'divide by reference_length'), ('endpoint_velocities', 'rotating torso coordinate derivatives', 'reference lengths / second', 'divide by reference_length')]]

def schema_digest(schema):
    return hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def continuous_quaternions(q):
    q=np.asarray(q,dtype=float).copy()
    norms=np.linalg.norm(q,axis=-1)
    if not np.isfinite(q).all() or np.any(norms<1e-8): raise ValueError('Invalid quaternion')
    q/=norms[:,None]
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0: q[i]*=-1
    return q

def derivative(values,t):
    if len(t)<3 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Need >=3 strictly increasing finite timestamps')
    return np.gradient(values,t,axis=0,edge_order=1)

def angular_velocity(q,t):
    r=Rotation.from_quat(continuous_quaternions(q))
    out=np.empty((len(q),3))
    for i in range(len(q)):
        a,b=max(0,i-1),min(len(q)-1,i+1)
        out[i]=(r[b]*r[a].inv()).as_rotvec()/(t[b]-t[a])
    return out

def _columns(raw,prefix,n):
    return np.column_stack([raw[f'{prefix}_{i}'] for i in range(n)])

def build_states(raw,meta):
    """Validate recorded redundant transforms, then create canonical scaled state."""
    if meta.get('schema_version')!=1: raise ValueError('Unsupported raw schema')
    if meta.get('joint_names')!=list(JOINTS): raise ValueError('Joint order mismatch')
    t=np.asarray(raw['timestamp'],dtype=float)
    if len(t)<3: raise ValueError('Trajectory too short')
    if meta.get('frames')!=len(t): raise ValueError('Recorded frame count mismatch')
    if not np.array_equal(raw['frame'],np.arange(len(t))): raise ValueError('Nonconsecutive frame indices')
    if not np.all(raw['trajectory_id']==meta['trajectory_id']): raise ValueError('Trajectory ID mismatch')
    if np.any(np.diff(t)<=0) or not np.isfinite(t).all(): raise ValueError('Invalid timestamps')
    if not np.allclose(np.diff(t),meta['fixed_timestep'],atol=1e-6,rtol=1e-5): raise ValueError('Nonuniform sampling')
    q=_columns(raw,'q',9)
    limits=np.array([[x['min'],x['max']] for x in meta['joint_limits_degrees']])
    if limits.shape!=(9,2) or np.any(q<limits[:,0]-1e-4) or np.any(q>limits[:,1]+1e-4): raise ValueError('Joint limit violation')
    bp=np.asarray(meta['base_world_position'],dtype=float)
    br=Rotation.from_quat(meta['base_world_orientation_xyzw']).as_matrix()
    wp=_columns(raw,'torso_world_position',3)
    wr=Rotation.from_quat(continuous_quaternions(_columns(raw,'torso_world_orientation',4))).as_matrix()
    relp=(wp-bp)@br
    relr=np.einsum('ij,njk->nik',br.T,wr)
    saved_p=_columns(raw,'torso_base_position',3)
    saved_r=Rotation.from_quat(continuous_quaternions(_columns(raw,'torso_base_orientation',4))).as_matrix()
    if not np.allclose(relp,saved_p,atol=2e-4) or not np.allclose(relr,saved_r,atol=2e-4): raise ValueError('Recorded torso frames inconsistent')
    ep=[]
    for name in ENDPOINTS:
        world=_columns(raw,name+'_world',3)
        local=np.einsum('nji,nj->ni',wr,world-wp)
        if not np.allclose(local,_columns(raw,name+'_local',3),atol=2e-4): raise ValueError('Recorded endpoint frames inconsistent')
        ep.append(local@C.T)
    p=relp@C.T
    rc=C@relr@C.T
    quat=continuous_quaternions(Rotation.from_matrix(rc).as_quat())
    ep=np.concatenate(ep,axis=1)
    length=float(meta['reference_length'])
    if not np.isfinite(length) or length<=0: raise ValueError('Invalid reference length')
    x=np.concatenate([np.radians(q),p/length,quat,derivative(p,t)/length,
                      angular_velocity(quat,t),ep/length,derivative(ep,t)/length],axis=1)
    if not np.isfinite(x).all() or x.shape!=(len(t),40): raise ValueError('Invalid state')
    return x.astype(np.float32),t
