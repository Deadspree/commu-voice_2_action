"""Independent checks for the direct retargeting experiment."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ace_retargeting.direct_ik import C, LIMITS, SPEEDS, GridIK, features, reference, fk, human_targets

ROOT=Path(__file__).resolve().parents[2]

def test_approved_reference_and_neutral_targets():
    folder=ROOT/'outputs/ace_retargeting/reference_pose_commu_20261207'
    source=json.loads((folder/'human_original_rest.json').read_text())
    approved=json.loads((folder/'neutral_pose_fit.json').read_text())
    rest=np.array(source['joints']);parents=np.array(approved['parents'])
    local=reference(rest)
    np.testing.assert_allclose(C@local@C.T,approved['local_rotation_matrices_canonical'],atol=1e-6)
    p,r=fk(local[None],rest,parents)
    for j in range(1,22):
        np.testing.assert_allclose(np.linalg.norm(p[0,j]-p[0,parents[j]]),np.linalg.norm(rest[j]-rest[parents[j]]),atol=1e-12)
    poses=np.tile(Rotation.from_matrix(local).as_rotvec().reshape(1,66),(3,1))
    target,_,_=human_targets(poses,rest,parents,1.)
    for group in ('left','right','head'):
        np.testing.assert_allclose(target[group],np.tile(features(np.zeros((1,len({'left':[4,5],'right':[2,3],'head':[6,7,8]}[group]))),group),(3,1)),atol=1e-12)

def test_reachable_motion_and_speed_bounds():
    solver=GridIK();n=61;t=np.linspace(0,2,n)
    q=np.zeros((n,9));q[:,2]=20*np.sin(t);q[:,4]=-15*np.sin(t);q[:,6]=3*np.sin(t)
    groups={'left':[4,5],'right':[2,3],'head':[6,7,8],'torso':[0,1]}
    target={name:features(q[:,ids],name) for name,ids in groups.items()}
    result,_=solver.solve(target)
    for name,ids in groups.items():
        assert np.linalg.norm(features(result[:,ids],name)-target[name],axis=-1).max()<.008
    assert np.all(np.abs(np.diff(result,axis=0))*30<=SPEEDS+1e-7)
    assert np.all(result>=LIMITS[:,0]) and np.all(result<=LIMITS[:,1])

def test_impossible_direction_still_finite_and_bounded():
    solver=GridIK();target={name:features(np.zeros((10,len(ids))),name) for name,ids in {'left':[4,5],'right':[2,3],'head':[6,7,8],'torso':[0,1]}.items()}
    target['left'][5:]=[0,1,0]  # inward, beyond left arm's allowed roll range
    result,report=solver.solve(target)
    assert np.isfinite(result).all()
    assert report['groups']['left']['coarse_unrestricted_error_mean']>.1
    assert np.all(np.abs(np.diff(result,axis=0))*30<=SPEEDS+1e-7)

def test_rebasing_preserves_recorded_xyz_motion():
    folder=ROOT/'outputs/ace_retargeting/reference_pose_commu_20261207'
    source=json.loads((folder/'human_original_rest.json').read_text())
    approved=json.loads((folder/'neutral_pose_fit.json').read_text())
    rest=np.array(source['joints']);parents=np.array(approved['parents'])
    poses=np.random.default_rng(42).normal(0,.15,(5,66))
    raw=Rotation.from_rotvec(poses.reshape(-1,3)).as_matrix().reshape(5,22,3,3)
    expected,rot=fk(raw,rest,parents)
    neutral,_=fk(reference(rest)[None],rest,parents)
    scale=np.linalg.norm([0,10.55,-.14])/np.linalg.norm(neutral[0,15]-neutral[0,0])
    expected=np.einsum('ij,nkj,nlk->nli',C,rot[:,0],expected-expected[:,0,None])*scale
    _,actual,_=human_targets(poses,rest,parents,1.)
    np.testing.assert_allclose(actual,expected,atol=1e-12)

def test_arms_only_freezes_other_channels_without_changing_arm_solution():
    solver=GridIK();q=np.zeros((31,9));q[:,0]=10;q[:,6]=8
    q[:,2]=np.linspace(0,25,31);q[:,4]=np.linspace(0,-20,31)
    groups={'left':[4,5],'right':[2,3],'head':[6,7,8],'torso':[0,1]}
    targets={name:features(q[:,ids],name) for name,ids in groups.items()}
    full,_=solver.solve(targets)
    arms,report=solver.solve(targets,arms_only=True)
    np.testing.assert_array_equal(arms[:,[0,1,6,7,8]],0)
    np.testing.assert_array_equal(arms[:,2:6],full[:,2:6])
    assert set(report['groups'])=={'left','right'}
    assert np.max(np.abs(arms[:,2:6]))>0
