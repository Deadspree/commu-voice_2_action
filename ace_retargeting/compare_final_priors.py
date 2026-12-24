"""Compare two final GANs with independent frozen priors on identical human inputs."""
import json,copy,argparse
from pathlib import Path
import numpy as np
import torch
from .compare import sha,matched
from .core import ACE
from robot_motion_prior.checkpoint import load

def export(suite,output,updates=20000,human_root=None):
 suite=Path(suite);output=Path(output);assert not output.exists()
 models=[];checkpoints=[];normalizers=[];prior_hashes=[]
 for label in ['20_20_140','30_20_140']:
  path=suite/label/'checkpoints/last.pt';c=torch.load(path,map_location='cpu',weights_only=False);assert c['update']==updates
  priorpath=Path(c['config']['prior_checkpoint']);assert sha(priorpath)==c['identity']['prior_sha']
  prior,n,pc=load(priorpath,'cuda');model=ACE(prior.prior,97).cuda();model.generator.load_state_dict(c['generator']);model.eval();models.append(model);normalizers.append(n);checkpoints.append(c);prior_hashes.append(sha(priorpath))
 assert normalizers[0].to_dict()==normalizers[1].to_dict()
 assert checkpoints[0]['human_normalization']==checkpoints[1]['human_normalization']
 assert checkpoints[0]['identity']['robot_identity']==checkpoints[1]['identity']['robot_identity']
 torch.set_num_threads(2);hn=checkpoints[0]['human_normalization'];mean=np.array(hn['mean'],np.float32);std=np.array(hn['std'],np.float32)
 old=Path('outputs/ace_retargeting/gan_20261123T061338Z')
 revised=None
 if human_root is not None:
  human_root=Path(human_root);revised=json.loads((human_root/'manifest.json').read_text())
  original_root=human_root.parent/'beat2_v1';original=json.loads((original_root/'manifest.json').read_text())
  assert revised['splits']['train']==original['splits']['train'] and revised['normalization']==original['normalization']
  assert revised['prepared_sha256']==original['prepared_sha256']
  assert revised['split_revision']['parent_manifest_sha256']==sha(original_root/'manifest.json')
  assert sha(human_root/'manifest.json')==checkpoints[0]['identity']['human_manifest_sha']==checkpoints[1]['identity']['human_manifest_sha']
 output.mkdir(parents=True)
 for label,source in [('original',old/'human_comparison_v1'),('half',old/'human_speed_v1/half'),('quarter',old/'human_speed_v1/quarter')]:
  folder=output/label;folder.mkdir();bundle=json.loads((source/'comparison_suite.json').read_text());source_manifest_sha=bundle['humanManifestSha']
  if revised is None:
   assert source_manifest_sha==checkpoints[0]['identity']['human_manifest_sha']==checkpoints[1]['identity']['human_manifest_sha']
  else:
   assert source_manifest_sha==revised['split_revision']['parent_manifest_sha256']
   for d in bundle['clips']:
    assert d['trajectory'] in revised['splits']['validation']
    assert sha(human_root/d['trajectory'])==revised['prepared_sha256'][d['trajectory']]
   bundle.update(sourceHumanManifestSha=source_manifest_sha,humanManifestSha=sha(human_root/'manifest.json'),evaluationSplit='validation under revised held-out partition')
  initial=np.array(bundle['initialRobotState'],np.float32);descriptors=[]
  for desc in bundle['clips']:
   original=json.loads((source/desc['file']).read_text())['frames'];human=np.array([f['human'] for f in original],np.float32)
   frames,reason=matched(*models,normalizers[0],human,initial,mean,std,'cuda');assert len(frames)==len(human) and reason=='completed'
   d=dict(desc);d.update(frames=len(frames),terminationReason=reason);descriptors.append(d);(folder/d['file']).write_text(json.dumps(dict(version=1,frames=frames),allow_nan=False));print(label,d['label'],len(frames),flush=True)
  bundle.update(clips=descriptors,title=f'Human / two final GANs ({updates:,} batches)' ,middleLabel='last.pt | prior 20/20/140',rightLabel='last.pt | prior 30/20/140',bestUpdate=updates,lastUpdate=updates,bestSha=sha(suite/'20_20_140/checkpoints/last.pt'),lastSha=sha(suite/'30_20_140/checkpoints/last.pt'),priorSha=prior_hashes[0],middlePriorSha=prior_hashes[0],rightPriorSha=prior_hashes[1])
  (folder/'comparison_suite.json').write_text(json.dumps(bundle,indent=2,allow_nan=False))
 (output/'provenance.json').write_text(json.dumps(dict(ganSuite=str(suite),checkpoint='last.pt only',updates=updates,priorHashes=prior_hashes,inputSpeeds=[1,.5,.25],feedback='raw predicted full robot state; no clamping or future robot inputs'),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--output',required=True);p.add_argument('--updates',type=int,default=20000);p.add_argument('--human');a=p.parse_args();export(a.suite,a.output,a.updates,a.human)
