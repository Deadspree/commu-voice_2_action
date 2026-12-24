"""Select additional, non-overlapping BEAT2 sections for the local direct-IK player."""
import argparse
import json
from pathlib import Path
import numpy as np
from .direct_ik import CLIPS, export, human_targets, sha

KINDS = [
    ('Left-arm motion','left', 'More left-arm activity; compare the cyan hand targets.'),
    ('Right-arm motion','right', 'More right-arm activity; compare the purple hand targets.'),
    ('Both arms','both', 'A section with substantial movement in both arms.'),
    ('Direction changes','changes', 'A section selected for wrist direction changes and acceleration.'),
    ('Head movement','head', 'A section with more neck-to-head vector movement.'),
    ('Torso movement','torso', 'A section with more Spine1 rotation relative to the pelvis.'),
]

def window_scores(targets,start,count=301):
    section={k:v[start:start+count] for k,v in targets.items()}
    # 0.2s sampling suppresses single-frame numerical noise in activity ranking.
    v={k:np.diff(section[k][::6],axis=0)/.2 for k in ('left','right')}
    activity={k:float(np.linalg.norm(x,axis=-1).mean()) for k,x in v.items()}
    left,right=activity['left'],activity['right']
    changes=[]
    for x in v.values():
        speed=np.linalg.norm(x,axis=-1)
        cosine=np.einsum('ij,ij->i',x[1:],x[:-1])/np.maximum(speed[1:]*speed[:-1],1e-9)
        reversals=np.maximum(-cosine,0)*np.minimum(speed[1:],speed[:-1])
        changes.append(float(reversals.mean()+.05*np.percentile(np.linalg.norm(np.diff(x,axis=0)/.2,axis=-1),90)))
    return dict(left=left-.75*right,right=right-.75*left,both=min(left,right),changes=sum(changes),
                head=float(np.linalg.norm(np.std(section['head'],axis=0))),
                torso=float(np.linalg.norm(np.std(section['torso'],axis=0))),
                leftActivity=left,rightActivity=right)

def select_windows(candidates,excluded):
    """Deterministic greedy selection of six disjoint ten-second sections."""
    occupied=list(excluded);selected=[]
    for label,metric,description in KINDS:
        available=[c for c in candidates if not any(c['source']==name and c['startSeconds']<end and c['startSeconds']+10>start for name,start,end in occupied)]
        if not available:raise ValueError('Not enough disjoint source windows')
        chosen=max(available,key=lambda c:c['scores'][metric]);chosen=dict(chosen,label=label,description=description,selectionMetric=metric)
        selected.append(chosen);occupied.append((chosen['source'],chosen['startSeconds'],chosen['startSeconds']+10))
    return selected

def build(raw,comparison,reference):
    raw=Path(raw);comparison=Path(comparison);extra=comparison/'extra_motions_20261207'
    if extra.exists() or (comparison/'catalog.json').exists():raise FileExistsError('Extra library already exists; choose a new comparison folder')
    baseline=json.loads((comparison/'manifest.json').read_text())
    hashes={str(p.resolve()):sha(p) for p in comparison.iterdir() if p.is_file()}
    if baseline['modelSha256']!=sha(raw/'SMPLX_NEUTRAL_2020.npz'):raise ValueError('Model identity differs')
    if baseline['referenceSha256']!=sha(reference):raise ValueError('Reference identity differs')
    with np.load(raw/'SMPLX_NEUTRAL_2020.npz',allow_pickle=False) as m:
        reg=m['J_regressor'][:22];neutral=reg@m['v_template'];shapes=np.einsum('jv,vck->jck',reg,m['shapedirs'][:,:,:300]);parents=m['kintree_table'][0,:22].astype(np.int64);parents[0]=-1
    candidates=[]
    for _,name,_ in CLIPS:
        with np.load(raw/(name+'.npz'),allow_pickle=False) as d:
            if abs(float(d['mocap_frame_rate'])-30)>1e-5:raise ValueError('Expected 30Hz')
            poses=d['poses'][:,:66].copy();betas=d['betas'].reshape(-1)[:300]
        rest=neutral+np.einsum('jck,k->jc',shapes[:,:,:len(betas)],betas)
        targets,_,_=human_targets(poses,rest,parents,1.)
        for start in range(0,(len(poses)-301)//30+1,5):
            candidates.append(dict(source=name,startSeconds=start,scores=window_scores(targets,start*30)))
    excluded=[(c['source'],c['startSeconds'],c['startSeconds']+c['sourceSeconds']) for c in baseline['clips']]
    selected=select_windows(candidates,excluded)
    specs=[(c['label'],c['source'],c['startSeconds']) for c in selected]
    export(raw,extra,reference,speed=baseline['humanSpeed'],clip_specs=specs)
    generated=json.loads((extra/'manifest.json').read_text())
    entries=[dict(label=c['label'],file=c['file'],description='Original '+c['label'].lower()+' comparison clip.',source=c['source'],startSeconds=c['startSeconds'],sourceSeconds=c['sourceSeconds']) for c in baseline['clips']]
    for c,g in zip(selected,generated['clips']):
        entries.append(dict(label=c['label'],file='extra_motions_20261207/'+g['file'],description=c['description'],source=c['source'],startSeconds=c['startSeconds'],sourceSeconds=10))
    (extra/'selection.json').write_text(json.dumps(dict(method='Greedy ranked windows, 10s duration, 5s candidate spacing; no temporal overlap with original or other selected windows. Scores are relative to the local candidate pool, not action/emotion labels.',candidates=len(candidates),selected=selected),indent=2))
    if not all(sha(p)==h for p,h in hashes.items()):raise AssertionError('Original file changed')
    (extra/'preservation_check.json').write_text(json.dumps(dict(allOriginalFilesUnchanged=True,originalHashes=hashes),indent=2))
    # Publish the selector only after all files and preservation checks succeed.
    (comparison/'catalog.json').write_text(json.dumps(dict(version=1,clips=entries),indent=2))
    print(json.dumps(entries,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--comparison',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    a=p.parse_args();build(a.raw,a.comparison,a.reference)
if __name__=='__main__':main()
