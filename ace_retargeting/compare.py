"""Matched held-out BEAT2 / GAN best / GAN last comparisons, without future robot states."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from robot_motion_prior.checkpoint import load,data_identity
from robot_motion_prior.dataset import MotionDataset
from .core import ACE

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def select_windows(root,manifest,seconds):
    steps=round(seconds*30);candidates=[]
    for name in manifest['splits']['test']:
        if sha(root/name)!=manifest['prepared_sha256'][name]:raise ValueError('Human file hash mismatch')
        with np.load(root/name) as d:x=d['states']
        for start in range(0,len(x)-steps,150):
            w=x[start:start+steps+1].astype(np.float64)
            energy=float((w[:,88:97]**2).mean()+.1*(w[:,76:79]**2).mean())
            candidates.append(dict(name=name,start=start,energy=energy))
    if len(candidates)<3:raise ValueError('Not enough held-out windows')
    candidates.sort(key=lambda c:(c['energy'],c['name'],c['start']))
    chosen=[]
    for label,q in [('Quiet',.25),('Typical',.5),('Active',.9)]:
        c=dict(candidates[round(q*(len(candidates)-1))]);c['label']=label;chosen.append(c)
    return chosen

@torch.inference_mode()
def matched(model_a,model_b,normalizer,human,initial,mean,std,device='cpu'):
    a=torch.from_numpy(normalizer.encode(initial)[None]).to(device);b=a.clone();frames=[];reason='completed'
    for i,h in enumerate(human):
        if i:
            hn=torch.from_numpy(((h-mean)/std)[None]).to(device);a,_=model_a.generate(hn,a);b,_=model_b.generate(hn,b)
        x=normalizer.decode(a.cpu().numpy())[0];y=normalizer.decode(b.cpu().numpy())[0]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            reason=f'Nonfinite {"best" if not np.isfinite(x).all() else "last"} prediction at frame {i}; both clips stop at the last shared finite frame';break
        frames.append(dict(timestamp=i/30,human=h.tolist(),bestState=x.tolist(),lastState=y.tolist(),
                           bestAngles=np.r_[np.degrees(x[:9]),np.zeros(5)].tolist(),lastAngles=np.r_[np.degrees(y[:9]),np.zeros(5)].tolist()))
    return frames,reason

def export(run,human_root,robot_root,output,seconds=10):
    run=Path(run);human_root=Path(human_root);output=Path(output)
    if output.exists():raise FileExistsError('Choose a fresh output folder')
    best=torch.load(run/'checkpoints/best.pt',map_location='cpu',weights_only=False)
    last=torch.load(run/'checkpoints/last.pt',map_location='cpu',weights_only=False)
    if best['identity']!=last['identity'] or best['config']!=last['config']:raise ValueError('Checkpoints do not belong to the same experiment')
    config=best['config'];prior_path=Path(config['prior_checkpoint'])
    if sha(prior_path)!=best['identity']['prior_sha'] or data_identity(robot_root)!=best['identity']['robot_identity']:raise ValueError('Prior or robot identity mismatch')
    if sha(human_root/'manifest.json')!=best['identity']['human_manifest_sha']:raise ValueError('Wrong human dataset')
    m=json.loads((human_root/'manifest.json').read_text())
    if m['partial']:raise ValueError('Use the full prepared dataset, not smoke data')
    prior,n,pc=load(prior_path);torch.set_num_threads(2)
    models=[]
    for c in [best,last]:
        model=ACE(prior.prior,97);model.generator.load_state_dict(c['generator']);model.eval();models.append(model)
    if best['human_normalization']!=last['human_normalization']:raise ValueError('Human normalizers differ')
    mean=np.array(best['human_normalization']['mean'],np.float32);std=np.array(best['human_normalization']['std'],np.float32)
    robot=MotionDataset(robot_root,'validation');tr=robot.trajectories[0];initial=tr['states'][0].copy()
    windows=select_windows(human_root,m,seconds);output.mkdir(parents=True)
    descriptors=[]
    for i,c in enumerate(windows):
        with np.load(human_root/c['name']) as d:h=d['states'][c['start']:c['start']+round(seconds*30)+1]
        frames,reason=matched(*models,n,h,initial,mean,std)
        if len(frames)<2:raise ValueError('No finite comparison segment')
        item=dict(file=f'clip_{i}.json',label=c['label'],trajectory=c['name'],startFrame=c['start'],
                  sourceStartSeconds=c['start']/30,sourceEndSeconds=(c['start']+len(frames)-1)/30,
                  energy=c['energy'],frames=len(frames),terminationReason=reason)
        (output/item['file']).write_text(json.dumps(dict(version=1,frames=frames),allow_nan=False))
        descriptors.append(item);print(item,flush=True)
    bundle=dict(version=1,dt=1/30,referenceLength=tr['metadata']['reference_length'],rigMetadata=tr['metadata'],
                bestUpdate=best['update'],lastUpdate=last['update'],bestSha=sha(run/'checkpoints/best.pt'),lastSha=sha(run/'checkpoints/last.pt'),
                priorSha=sha(prior_path),humanManifestSha=best['identity']['human_manifest_sha'],
                initialRobotTrajectory=tr['name'],initialRobotFrame=0,initialRobotState=initial.tolist(),
                humanParents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19],
                selection='25th/50th/90th percentiles of human-only endpoint/torso velocity energy over ten-second test windows, stride five seconds; checkpoints not used for selection',
                display='Pelvis-anchored human skeleton, canonical coordinates; equal reference lengths in metrics; cosmetic human drawing scale independent of measurements',clips=descriptors)
    (output/'comparison_suite.json').write_text(json.dumps(bundle,indent=2,allow_nan=False));return bundle

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--human',type=Path,required=True);p.add_argument('--robot',type=Path,default=Path('dataset/robot_motion_prior/processed/pilot'));p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=10)
    a=p.parse_args()
    if a.seconds<1:p.error('Duration must be at least one second')
    export(a.run,a.human,a.robot,a.output,a.seconds)
if __name__=='__main__':main()
