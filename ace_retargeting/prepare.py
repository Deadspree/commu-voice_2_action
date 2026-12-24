"""BEAT2 body FK and the agreed pelvis -> Spine3 -> endpoint hierarchy."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

C=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,1.,0.]])
SCHEMA=dict(version=1,dimension=97,common_offset=66,rate=30,
    joints='SMPL-X first 22 body joints, original order',root='pelvis full rigid frame',
    torso='Spine3 (index 9)',endpoints=['left_wrist (20)','right_wrist (21)','head (15)'],
    positions='first 66: body joints in pelvis frame / neutral pelvis-to-head length',
    common='torso position3, quaternion xyzw4, linear3, angular3, endpoints9, endpoint velocities9',
    quaternion='continuous xyzw; C R C^T; canonical Xforward Yleft Zup',
    ground_root=False,unity_to_canonical=C.tolist(),
    torso_orientation='pelvis^-1 * Spine3 rotation, neutral axes aligned',
    endpoint_frame='full rotating Spine3; no world translation/rotation')

def hierarchy(positions,rotations,length,dt=1/30):
    """Inputs are world SMPL coordinates, not mesh-surface landmarks."""
    root=positions[:,0];pelvis=rotations[:,0];chest=positions[:,9];chest_r=rotations[:,9]
    joint=np.einsum('nji,nkj->nki',pelvis,positions-root[:,None])@C.T/length
    torso=np.einsum('nji,nj->ni',pelvis,chest-root)@C.T/length
    rel=np.einsum('nji,njk->nik',pelvis,chest_r)
    qr=Rotation.from_matrix(C@rel@C.T).as_quat()
    for i in range(1,len(qr)):
        if np.dot(qr[i-1],qr[i])<0:qr[i]*=-1
    ends=np.einsum('nji,nkj->nki',chest_r,positions[:,[20,21,15]]-chest[:,None])@C.T/length
    linear=np.gradient(torso,dt,axis=0,edge_order=2)
    endpoint_v=np.gradient(ends,dt,axis=0,edge_order=2)
    rot=Rotation.from_quat(qr);angular=np.empty((len(qr),3))
    angular[1:-1]=(rot[2:]*rot[:-2].inv()).as_rotvec()/(2*dt)
    angular[0]=(rot[1]*rot[0].inv()).as_rotvec()/dt
    angular[-1]=(rot[-1]*rot[-2].inv()).as_rotvec()/dt
    return np.concatenate([joint.reshape(-1,66),torso,qr,linear,angular,ends.reshape(-1,9),endpoint_v.reshape(-1,9)],1).astype(np.float32)

def fk(poses,rest,parents,translation):
    n=len(poses);r=Rotation.from_rotvec(poses[:,:66].reshape(-1,3)).as_matrix().reshape(n,22,3,3)
    world=np.empty_like(r);p=np.empty((n,22,3));world[:,0]=r[:,0];p[:,0]=rest[0]+translation
    for j in range(1,22):
        k=int(parents[j]);world[:,j]=world[:,k]@r[:,j]
        p[:,j]=p[:,k]+np.einsum('nij,j->ni',world[:,k],rest[j]-rest[k])
    return p,world

def prepare(raw,model_path,output,limit=None):
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new processed output directory')
    raw=Path(raw);base=raw/'beat_english_v2.0.0'
    rows=list(csv.DictReader((base/'train_test_split.csv').open()))
    with np.load(model_path,allow_pickle=False) as model:
        reg=model['J_regressor'][:22];template=model['v_template'];parents=model['kintree_table'][0,:22]
        neutral=reg@template;shape=np.einsum('jv,vck->jck',reg,model['shapedirs'][:,:,:300])
    splits={'train':[],'validation':[],'test':[]};source=[];output.mkdir(parents=True)
    counts={s:0 for s in splits}
    for row in rows:
        split={'train':'train','val':'validation','test':'test'}.get(row['type'])
        if split is None or (limit and counts[split]>=limit):continue
        name=row['id'];path=base/'smplxflame_30'/f'{name}.npz'
        if not path.is_file():raise FileNotFoundError(path)
        with np.load(path,allow_pickle=False) as d:
            poses=d['poses'];betas=d['betas'].reshape(-1)[:300];trans=d['trans']
            fps=float(d['mocap_frame_rate'])
        if abs(fps-30)>1e-4:raise ValueError(f'{name}: expected 30Hz, got {fps}')
        if len(poses)<10 or not np.isfinite(poses).all() or not np.isfinite(trans).all():raise ValueError(f'Invalid motion {name}')
        rest=neutral+np.einsum('jck,k->jc',shape[:,:,:len(betas)],betas)
        length=float(np.linalg.norm(rest[15]-rest[0]))
        p,r=fk(poses,rest,parents,trans)
        states=hierarchy(p,r,length)
        if states.shape!=(len(poses),97) or not np.isfinite(states).all():raise ValueError(f'Invalid prepared state {name}')
        filename=name+'.npz';np.savez_compressed(output/filename,states=states,timestamps=np.arange(len(states))/30)
        splits[split].append(filename);counts[split]+=1
        source.append(dict(file=filename,split=split,frames=len(states),reference_length=length,
                           raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(name,split,len(states),flush=True)
    if any(not v for v in splits.values()):raise ValueError('All official splits must have data')
    total=0;summed=np.zeros(97);squares=np.zeros(97)
    for name in splits['train']:
        with np.load(output/name) as d:x=d['states'].astype(np.float64)
        total+=len(x);summed+=x.sum(0);squares+=(x*x).sum(0)
    mean=summed/total;std=np.sqrt(np.maximum(0,squares/total-mean*mean)).clip(1e-6)
    manifest=dict(schema=SCHEMA,splits=splits,sources=source,normalization=dict(mean=mean.tolist(),std=std.tolist()),
                  model_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
                  prepared_sha256={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for s in splits.values() for name in s},
                  partial=limit is not None,normalization_split='train',face_and_fingers_excluded=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit-per-split',type=int)
    a=p.parse_args();prepare(a.raw,a.model,a.output,a.limit_per_split)
if __name__=='__main__':main()
