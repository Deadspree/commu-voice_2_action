"""Export a held-out human-driven robot clip alongside the zero-code baseline."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from robot_motion_prior.checkpoint import load,data_identity
from robot_motion_prior.dataset import MotionDataset
from .core import ACE

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--human',type=Path,required=True);p.add_argument('--robot',type=Path,default=Path('dataset/robot_motion_prior/processed/pilot'));p.add_argument('--output',type=Path,required=True);p.add_argument('--trajectory',type=int,default=0);p.add_argument('--seconds',type=float,default=10)
    a=p.parse_args();ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);config=ck['config'];prior,n,pc=load(config['prior_checkpoint']);torch.set_num_threads(2)
    if hashlib.sha256(Path(config['prior_checkpoint']).read_bytes()).hexdigest()!=ck['identity']['prior_sha'] or data_identity(a.robot)!=ck['identity']['robot_identity']:raise ValueError('Source identity mismatch')
    m=json.loads((a.human/'manifest.json').read_text())
    if hashlib.sha256((a.human/'manifest.json').read_bytes()).hexdigest()!=ck['identity']['human_manifest_sha']:raise ValueError('Human identity mismatch')
    name=m['splits']['test'][a.trajectory]
    if hashlib.sha256((a.human/name).read_bytes()).hexdigest()!=m['prepared_sha256'][name]:raise ValueError('Human trajectory hash mismatch')
    with np.load(a.human/name) as d:human=d['states'][:round(a.seconds*30)+1]
    if len(human)<2:raise ValueError('Clip too short')
    robot=MotionDataset(a.robot,'validation');tr=robot.trajectories[0];initial=tr['states'][0]
    model=ACE(prior.prior,97);model.generator.load_state_dict(ck['generator']);model.eval()
    hm=np.asarray(ck['human_normalization']['mean'],np.float32);hs=np.asarray(ck['human_normalization']['std'],np.float32)
    current=torch.from_numpy(n.encode(initial)[None]);zero=current.clone();frames=[]
    with torch.inference_mode():
        for i in range(len(human)):
            if i:
                current,_=model.generate(torch.from_numpy(((human[i]-hm)/hs)[None]),current)
                zero,_=model.prior(zero,torch.zeros(1,32))
            x=n.decode(current.numpy())[0];b=n.decode(zero.numpy())[0]
            if not np.isfinite(x).all() or not np.isfinite(b).all():raise FloatingPointError('Nonfinite rollout; no sanitized export')
            frames.append(dict(timestamp=i/30,recordedAngles=np.r_[np.degrees(b[:9]),np.zeros(5)].tolist(),predictedAngles=np.r_[np.degrees(x[:9]),np.zeros(5)].tolist(),recordedState=b.tolist(),predictedState=x.tolist()))
    a.output.mkdir(parents=True,exist_ok=False)
    bundle=dict(version=1,referenceLength=tr['metadata']['reference_length'],trajectory=name,
                mode='Decoder-only human-driven inference',leftLabel='Zero-code baseline',rightLabel='ACE human-driven',schemaHash=pc['schema_hash'] if 'schema_hash' in pc else pc['data_identity'],rigMetadata=tr['metadata'],frames=frames,
                humanStates=human.tolist(),gan_checkpoint=str(a.checkpoint.resolve()),initial_robot_trajectory=tr['name'])
    (a.output/'comparison.json').write_text(json.dumps(bundle,allow_nan=False))
    print(a.output/'comparison.json')
if __name__=='__main__':main()
