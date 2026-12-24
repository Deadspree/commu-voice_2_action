"""Time-stretch source SMPL-X poses, recompute human states, then rerun both GANs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
from .compare import matched,sha
from .prepare import fk,hierarchy
from .core import ACE
from robot_motion_prior.checkpoint import load

def stretch_pose(poses,translation,speed,rest,parents):
    if speed<=0 or speed>1 or len(poses)<3:raise ValueError('Require at least three frames and speed in (0,1]')
    steps=round((len(poses)-1)/speed)
    times=np.linspace(0,len(poses)-1,steps+1)
    original=np.arange(len(poses));slow=np.zeros((steps+1,165))
    for joint in range(22):
        rotations=Rotation.from_rotvec(poses[:,joint*3:joint*3+3])
        slow[:,joint*3:joint*3+3]=Slerp(original,rotations)(times).as_rotvec()
    trans=np.stack([np.interp(times,original,translation[:,i]) for i in range(3)],-1)
    p,r=fk(slow,rest,parents,trans);length=np.linalg.norm(rest[15]-rest[0])
    return hierarchy(p,r,length),dict(requestedSpeed=speed,effectiveSpeed=(len(poses)-1)/steps,
                                    sourceFrames=len(poses),outputFrames=steps+1,outputSeconds=steps/30)

def export(run,source,human_root,raw_root,model_path,output,device='cuda'):
    run=Path(run);source=Path(source);human_root=Path(human_root);raw_root=Path(raw_root);output=Path(output)
    if output.exists():raise FileExistsError('Choose a fresh output folder')
    suite=json.loads((source/'comparison_suite.json').read_text());manifest=json.loads((human_root/'manifest.json').read_text())
    if sha(human_root/'manifest.json')!=suite['humanManifestSha'] or sha(model_path)!=manifest['model_sha256']:raise ValueError('Human data/model identity mismatch')
    ck=[torch.load(run/'checkpoints'/name,map_location='cpu',weights_only=False) for name in ('best.pt','last.pt')]
    if sha(run/'checkpoints/best.pt')!=suite['bestSha'] or sha(run/'checkpoints/last.pt')!=suite['lastSha']:raise ValueError('GAN checkpoints changed')
    prior_path=Path(ck[0]['config']['prior_checkpoint'])
    if sha(prior_path)!=suite['priorSha'] or ck[0]['identity']!=ck[1]['identity']:raise ValueError('Prior/experiment mismatch')
    prior,n,_=load(prior_path,device);torch.set_num_threads(2);models=[]
    for c in ck:
        model=ACE(prior.prior,97).to(device);model.generator.load_state_dict(c['generator']);model.eval();model.requires_grad_(False);models.append(model)
    if ck[0]['human_normalization']!=ck[1]['human_normalization']:raise ValueError('Different normalizers')
    mean=np.array(ck[0]['human_normalization']['mean'],np.float32);std=np.array(ck[0]['human_normalization']['std'],np.float32)
    initial=np.asarray(suite['initialRobotState'],np.float32)
    with np.load(model_path,allow_pickle=False) as model:
        reg=model['J_regressor'][:22];neutral=reg@model['v_template'];shapes=np.einsum('jv,vck->jck',reg,model['shapedirs'][:,:,:300]);parents=model['kintree_table'][0,:22]
    output.mkdir(parents=True);reports=[]
    for speed,label in [(.5,'half'),(.25,'quarter')]:
        folder=output/label;folder.mkdir();descriptors=[]
        for i,desc in enumerate(suite['clips']):
            raw=raw_root/'beat_english_v2.0.0/smplxflame_30'/desc['trajectory']
            expected=next(x['raw_sha256'] for x in manifest['sources'] if x['file']==desc['trajectory'])
            if sha(raw)!=expected:raise ValueError('Raw motion hash mismatch')
            original=json.loads((source/desc['file']).read_text())['frames'];original_h=np.array([x['human'] for x in original],np.float32)
            start=desc['startFrame'];count=len(original_h)
            with np.load(raw,allow_pickle=False) as d:
                poses=d['poses'][start:start+count].copy();translation=d['trans'][start:start+count].copy();betas=d['betas'].reshape(-1)[:300]
                if abs(float(d['mocap_frame_rate'])-30)>1e-4:raise ValueError('Expected 30Hz source')
            rest=neutral+np.einsum('jck,k->jc',shapes[:,:,:len(betas)],betas)
            human,info=stretch_pose(poses,translation,speed,rest,parents)
            if np.dot(human[0,69:73],original_h[0,69:73])<0:human[:,69:73]*=-1
            stride=round(1/speed);indices=np.r_[0:69,79:88]
            error=float(np.abs(human[::stride,indices]-original_h[:,indices]).max())
            if error>1e-5:raise ValueError(f'Resampled pose no longer matches source: {error}')
            frames,reason=matched(*models,n,human,initial,mean,std,device)
            if len(frames)<2:raise ValueError('No finite output')
            record=dict(desc);record.update(frames=len(frames),sourceEndSeconds=desc['sourceStartSeconds']+frames[-1]['timestamp']*info['effectiveSpeed'],terminationReason=reason)
            descriptors.append(record);(folder/record['file']).write_text(json.dumps(dict(version=1,frames=frames),allow_nan=False))
            report=dict(clip=desc['label'],**info,completedFrames=len(frames),poseErrorAtOriginalFrames=error,
                        endpointVelocityRmsRatio=float(np.sqrt(np.mean(human[:,88:97].astype(float)**2))/max(1e-8,np.sqrt(np.mean(original_h[:,88:97].astype(float)**2)))))
            reports.append(report);print(report,flush=True)
        bundle=dict(suite);bundle.update(title=f'Human input {speed:g}x / GAN best / GAN last',humanSpeed=speed,clips=descriptors,
               retiming='SLERP each local SMPL-X body rotation; interpolate translation; rerun subject-specific FK and all velocity features at 30Hz. GAN outputs regenerated with raw feedback.',
               sourceComparisonSha=sha(source/'comparison_suite.json'))
        (folder/'comparison_suite.json').write_text(json.dumps(bundle,indent=2,allow_nan=False))
    (output/'slowdown_report.json').write_text(json.dumps(dict(clips=reports,checkpointsUnchanged=sha(run/'checkpoints/best.pt')==suite['bestSha'] and sha(run/'checkpoints/last.pt')==suite['lastSha'] and sha(prior_path)==suite['priorSha']),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['run','source','human','raw','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda');a=p.parse_args();export(a.run,a.source,a.human,a.raw,a.model,a.output,a.device)
if __name__=='__main__':main()
