"""Export synchronized full-state references and 14-angle Unity playback CSVs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .checkpoint import load,data_identity
from .dataset import MotionDataset
from .evaluation import rollout
from .state import schema_digest

def export(checkpoint_path,data,output,split='test',trajectory=0,mode='reconstruction'):
    model,n,ck=load(checkpoint_path);data=data or ck['config']['data'];d=MotionDataset(data,split)
    if data_identity(data)!=ck['data_identity']:raise ValueError('Dataset identity mismatch')
    tr=d.trajectories[trajectory];actual=tr['states'];t=tr['timestamps']
    if mode in ('rollout','feedback_rollout'):
        pred,actual,t,_=rollout(model,tr,n,'cpu',seconds=float(t[-1]-t[0]),
                              latent_conditioning='feedback' if mode=='feedback_rollout' else 'recorded')
    else:
        with torch.no_grad():
            z=torch.from_numpy(n.encode(actual));p=model(z[:-1],z[1:],sample=False)['prediction'].numpy()
        pred=np.concatenate([actual[:1],n.decode(p)])
    if not np.isfinite(pred).all():raise ValueError('Nonfinite predictions cannot be exported')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frames=[]
    for i,(truth,prediction) in enumerate(zip(actual,pred)):
        ra=np.r_[np.degrees(truth[:9]),np.zeros(5)];pa=np.r_[np.degrees(prediction[:9]),np.zeros(5)]
        frames.append(dict(timestamp=float(t[i]-t[0]),recordedAngles=ra.tolist(),predictedAngles=pa.tolist(),recordedState=truth.tolist(),predictedState=prediction.tolist()))
    for field,name in [('recordedAngles','recorded.csv'),('predictedAngles','reconstructed.csv')]:
        with (output/name).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['id','timestamp']+[f'joint_{i}' for i in range(14)])
            for i,frame in enumerate(frames):writer.writerow([i,frame['timestamp']]+frame[field])
    bundle=dict(version=1,referenceLength=float(tr['metadata']['reference_length']),trajectory=tr['name'],mode=mode,
                checkpointVersion=ck.get('version',1),
                latentConditioning=('feedback' if mode=='feedback_rollout' else 'recorded'),
                schemaHash=schema_digest(ck['schema']),rigMetadata=tr['metadata'],frames=frames)
    (output/'comparison.json').write_text(json.dumps(bundle,allow_nan=False))
    (output/'state_schema.json').write_text(json.dumps(ck['schema'],indent=2))
    print(output/'comparison.json');return bundle

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['train','validation','test'],default='test');p.add_argument('--trajectory',type=int,default=0)
    p.add_argument('--mode',choices=['reconstruction','rollout','feedback_rollout'],default='reconstruction');a=p.parse_args()
    export(a.checkpoint,a.data,a.output,a.split,a.trajectory,a.mode)
if __name__=='__main__':main()
