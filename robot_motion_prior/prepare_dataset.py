"""Validate Unity recordings and split whole trajectories into train/val/test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .state import SCHEMA, build_states, schema_digest
from .normalization import Normalizer

def read_raw(path):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError('Empty recording')
    return {k:np.array([float(r[k]) for r in rows]) for k in rows[0]}

def prepare(raw_dir,output,seed=42):
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise ValueError('Output must be empty; refusing to overwrite a prepared dataset')
    files=sorted(Path(raw_dir).glob('**/trajectory_*.csv'))
    if len(files)<3: raise ValueError('Need at least three trajectories for disjoint train/val/test')
    records=[]; signature=None;seen=set()
    for path in files:
        meta=json.loads(path.with_suffix('.json').read_text())
        if not meta.get('complete',False): raise ValueError(f'Incomplete trajectory: {path}')
        x,t=build_states(read_raw(path),meta)
        fingerprint=hashlib.sha256(x[:,:9].tobytes()+t.tobytes()).hexdigest()
        if fingerprint in seen:raise ValueError(f'Duplicate motion trajectory: {path}; do not combine repeated-seed sessions')
        seen.add(fingerprint)
        sig={k:meta[k] for k in ('joint_names','joint_limits_degrees','markers','fixed_timestep','reference_length','controller_mapping')}
        if signature is None: signature=sig
        elif sig!=signature: raise ValueError(f'Incompatible rig/config: {path}')
        records.append((path,meta,x,t))
    rng=np.random.default_rng(seed); order=rng.permutation(len(records))
    nv=max(1,int(len(records)*.1)); nt=max(1,int(len(records)*.1))
    groups={'validation':order[:nv], 'test':order[nv:nv+nt], 'train':order[nv+nt:]}
    normalizer=Normalizer.fit([records[i][2] for i in groups['train']])
    schema=dict(SCHEMA,rig=signature)
    manifest=dict(version=1,seed=seed,schema_hash=schema_digest(schema),splits={},source_files=[],prepared_sha256={})
    output.mkdir(parents=True,exist_ok=True)
    for split,indices in groups.items():
        manifest['splits'][split]=[]
        for i in indices:
            path,meta,x,t=records[i]; name=f'{int(i):05d}_{path.stem}.npz'
            np.savez_compressed(output/name,states=x,timestamps=t,metadata=json.dumps(meta))
            manifest['splits'][split].append(name)
            manifest['prepared_sha256'][name]=hashlib.sha256((output/name).read_bytes()).hexdigest()
    for path,meta,x,t in records:
        manifest['source_files'].append(dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()+path.with_suffix('.json').read_bytes()).hexdigest(),frames=len(x)))
    (output/'state_schema.json').write_text(json.dumps(schema,indent=2))
    (output/'normalization.json').write_text(json.dumps(normalizer.to_dict(),indent=2))
    (output/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:len(v) for k,v in manifest['splits'].items()},indent=2))
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('dataset/robot_motion_prior/processed'))
    p.add_argument('--seed',type=int,default=42);a=p.parse_args();prepare(a.raw,a.output,a.seed)
if __name__=='__main__':main()
