"""Unpaired ACE training: ordered human windows, generated robot feedback."""
import argparse,copy,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from robot_motion_prior.checkpoint import load,data_identity
from robot_motion_prior.dataset import MotionDataset
from .fk import UnityFK,validate as validate_fk
from .core import ACE,discriminator_loss,generator_loss,feature_loss,endpoint_velocity_loss,endpoint_velocity_errors

class HumanData:
    def __init__(self,root,split,steps):
        root=Path(root);self.manifest=json.loads((root/'manifest.json').read_text());m=self.manifest
        if m['schema']['root']!='pelvis full rigid frame' or m['schema']['dimension']!=97:raise ValueError('Human schema mismatch')
        self.mean=np.array(m['normalization']['mean'],np.float32);self.std=np.array(m['normalization']['std'],np.float32)
        self.trajectories=[]
        for name in m['splits'][split]:
            if Path(name).name!=name or hashlib.sha256((root/name).read_bytes()).hexdigest()!=m['prepared_sha256'][name]:raise ValueError('Human data hash mismatch')
            with np.load(root/name) as d:x=d['states'].copy()
            if x.shape[1]!=97 or not np.isfinite(x).all():raise ValueError('Invalid states')
            if len(x)>=steps:self.trajectories.append(x)
        self.offsets=np.cumsum([0]+[len(x)-steps+1 for x in self.trajectories]);self.steps=steps
        if self.offsets[-1]==0:raise ValueError('No complete human windows')
    def sample(self,rng,batch):
        result=[]
        for idx in rng.integers(self.offsets[-1],size=batch):
            i=int(np.searchsorted(self.offsets,idx,side='right')-1);start=int(idx-self.offsets[i])
            result.append(self.trajectories[i][start:start+self.steps])
        return np.stack(result)

def train(config_path,human_root,robot_root,run,updates=100000,device='cuda',resume=None,smoke=False):
    config=json.loads(Path(config_path).read_text());cfg=config['proposed_unreported_settings'];run=Path(run)
    velocity_weight=float(cfg.get('endpoint_velocity_weight',0.))
    if not np.isfinite(velocity_weight) or velocity_weight<0:raise ValueError('Invalid endpoint velocity weight')
    selection='feature_norm' if velocity_weight==0 else 'feature_plus_endpoint_velocity'
    if velocity_weight and cfg['feature_weight']<=0:raise ValueError('Positive feature weight required')
    if config['human_pelvis_frame']!='full_rotation':raise ValueError('Pelvis convention unresolved')
    checkpoint=Path(config['prior_checkpoint'])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=config['prior_sha256']:raise ValueError('Wrong prior checkpoint')
    if run.exists() and resume is None:raise FileExistsError('Choose a new run directory')
    run.mkdir(parents=True,exist_ok=True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4);rng=np.random.default_rng(42)
    prior,n,ck=load(checkpoint,device);torch.set_num_threads(4)
    if data_identity(robot_root)!=ck['data_identity']:raise ValueError('Robot dataset identity mismatch')
    robot=MotionDataset(robot_root,'train');steps=cfg['sequence_steps'];batch=cfg['batch_size']
    human=HumanData(human_root,'train',steps);val=HumanData(human_root,'validation',steps)
    if human.manifest['partial'] and not smoke:raise ValueError('Partial human data only permitted with --smoke')
    geometry=None
    if config.get('geometry_audit'):
        geometry_cfg=config['geometry_audit'];calibration_path=Path(geometry_cfg['calibration_path'])
        if hashlib.sha256(calibration_path.read_bytes()).hexdigest()!=geometry_cfg['sha256']:raise ValueError('Wrong geometry calibration')
        calibration=json.loads(calibration_path.read_text())
        limits=np.radians([[j['min'],j['max']] for j in ck['schema']['rig']['joint_limits_degrees']])
        validate_fk(calibration,limits);geometry=UnityFK(calibration,limits).to(device)
    model=ACE(prior.prior,97).to(device)
    gopt=torch.optim.Adam(model.generator.parameters(),lr=cfg['learning_rate'],betas=cfg['adam_betas'])
    dopt=torch.optim.Adam(model.discriminator.parameters(),lr=cfg['learning_rate'],betas=cfg['adam_betas'])
    mean=torch.as_tensor(n.mean,device=device);std=torch.as_tensor(n.std,device=device)
    rp=robot.previous.to(device);rn=robot.next.to(device)
    hmean=torch.as_tensor(human.mean,device=device);hstd=torch.as_tensor(human.std,device=device)
    identity=dict(prior_sha=config['prior_sha256'],robot_identity=ck['data_identity'],human_manifest_sha=hashlib.sha256((Path(human_root)/'manifest.json').read_bytes()).hexdigest())
    start=0;best=float('inf')
    if resume:
        saved=torch.load(resume,map_location=device,weights_only=False)
        if saved['identity']!=identity or saved['config']!=config:raise ValueError('Resume identity/config mismatch')
        model.generator.load_state_dict(saved['generator']);model.discriminator.load_state_dict(saved['discriminator']);gopt.load_state_dict(saved['gopt']);dopt.load_state_dict(saved['dopt'])
        start=saved['update'];best=saved['best'];rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu())
        if device.startswith('cuda') and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
    baseline=copy.deepcopy(model.prior.state_dict());generator_before=copy.deepcopy(model.generator.state_dict())
    writer=SummaryWriter(str(run/'tensorboard'),purge_step=start+1 if resume else None)
    (run/'config.json').write_text(json.dumps(config,indent=2));(run/'provenance.json').write_text(json.dumps(dict(**identity,smoke=smoke,device=device,human_root=str(Path(human_root).resolve()),robot_root=str(Path(robot_root).resolve()),torch_version=torch.__version__),indent=2))
    vrng=np.random.default_rng(31415);vh=torch.from_numpy(val.sample(vrng,min(64,batch))).to(device);vp=rp[torch.as_tensor(vrng.integers(len(rp),size=len(vh)),device=device)].clone()
    checkpoints=run/'checkpoints';checkpoints.mkdir(exist_ok=True)
    def save(update,name):
        value=dict(version=1,update=update,best=best,selection_metric=selection,config=config,identity=identity,human_normalization=dict(mean=human.mean.tolist(),std=human.std.tolist()),
                   generator=model.generator.state_dict(),discriminator=model.discriminator.state_dict(),gopt=gopt.state_dict(),dopt=dopt.state_dict(),
                   numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.startswith('cuda') else None)
        temporary=checkpoints/(name+'.tmp');torch.save(value,temporary);temporary.replace(checkpoints/name)
    last=start;timer=time.monotonic()
    try:
        for update in range(start+1,updates+1):
            h=torch.from_numpy(human.sample(rng,batch)).to(device);idx=torch.as_tensor(rng.integers(len(rp),size=batch),device=device);previous=rp[idx].clone()
            for t in range(steps):
                hn=(h[:,t]-hmean)/hstd
                model.discriminator.requires_grad_(True);dopt.zero_grad(set_to_none=True)
                with torch.no_grad():fake,_=model.generate(hn,previous)
                idx=torch.as_tensor(rng.integers(len(rp),size=batch),device=device)
                dl,dr=discriminator_loss(model,rp[idx],rn[idx],previous,fake,config['paper']['gradient_penalty_weight'])
                if not torch.isfinite(dl):raise FloatingPointError('Nonfinite discriminator loss')
                dl.backward();dopt.step()
                model.discriminator.requires_grad_(False);gopt.zero_grad(set_to_none=True)
                gl,gr,predicted=generator_loss(model,hn,previous,h[:,t],mean,std,66,cfg['adversarial_weight'],cfg['feature_weight'],velocity_weight)
                if not torch.isfinite(gl):raise FloatingPointError('Nonfinite generator loss')
                gl.backward();gopt.step();previous=predicted.detach()
            last=update
            if update%10==0 or smoke:
                for k,v in {**dr,**gr,'generator_total':gl,'discriminator_total':dl}.items():writer.add_scalar('train/'+k,float(v.detach()),update)
            if update%1000==0 or update==updates:
                with torch.no_grad():
                    p=vp.clone();errors=[];velocities=[];per_endpoints=[];violations=[];geometry_states=[vp*std+mean]
                    limits=torch.as_tensor([[j['min'],j['max']] for j in ck['schema']['rig']['joint_limits_degrees']],device=device)*torch.pi/180
                    for t in range(steps):
                        p,_=model.generate((vh[:,t]-hmean)/hstd,p);physical=p*std+mean;geometry_states.append(physical)
                        errors.append(feature_loss(vh[:,t],physical,66));velocities.append(endpoint_velocity_loss(vh[:,t],physical));per_endpoints.append(endpoint_velocity_errors(vh[:,t],physical).mean(0));violations.append(((physical[:,:9]<limits[:,0])|(physical[:,:9]>limits[:,1])).any(-1).float().mean())
                    metric=float(torch.stack(errors).mean());violation=float(torch.stack(violations).mean())
                velocity_metric=float(torch.stack(velocities).mean());per_endpoint=torch.stack(per_endpoints).mean(0)
                objective=metric+(velocity_weight/cfg['feature_weight']*velocity_metric if velocity_weight else 0)
                writer.add_scalar('validation/endpoint_velocity_norm',velocity_metric,update)
                writer.add_scalar('validation/selection_objective',objective,update)
                for i,name in enumerate(['left_hand','right_hand','head']):writer.add_scalar('validation/'+name+'_velocity_error',float(per_endpoint[i]),update)
                if geometry is not None:
                    sequence=torch.stack(geometry_states,dim=1)
                    with torch.no_grad():
                        for clamp,label in [(False,'unclamped'),(True,'unity_clamped')]:
                            ep,tp=geometry(sequence[...,:9],clamp=clamp)
                            error=torch.linalg.vector_norm(ep-sequence[...,22:31].reshape(*sequence.shape[:2],3,3),dim=-1).mean((0,1))
                            derivative=(ep[:,2:]-ep[:,:-2])*15
                            velocity_error=torch.linalg.vector_norm(derivative-sequence[:,1:-1,31:40].reshape(sequence.shape[0],-1,3,3),dim=-1).mean((0,1))
                            writer.add_scalar('validation/geometry/'+label+'_torso_position_error',float(torch.linalg.vector_norm(tp-sequence[...,9:12],dim=-1).mean()),update)
                            for i,name in enumerate(['left_hand','right_hand','head']):
                                writer.add_scalar('validation/geometry/'+label+'_'+name+'_position_error',float(error[i]),update)
                                writer.add_scalar('validation/geometry/'+label+'_'+name+'_velocity_error',float(velocity_error[i]),update)
                writer.add_scalar('validation/feedback_feature_norm',metric,update);writer.add_scalar('validation/raw_limit_frame_fraction',violation,update)
                if not np.isfinite(metric) or not np.isfinite(velocity_metric):raise FloatingPointError('Nonfinite validation')
                if objective<best:best=objective;save(update,'best.pt')
                save(update,'last.pt');writer.flush()
                print(f'Update {update}: G={float(gl.detach()):.5f} D={float(dl.detach()):.5f} validation feature={metric:.5f} velocity={velocity_metric:.5f} objective={objective:.5f} limits={violation:.3f} elapsed={time.monotonic()-timer:.1f}s',flush=True)
        unchanged=all(torch.equal(baseline[k],v) for k,v in model.prior.state_dict().items())
        if not unchanged:raise AssertionError('Prior changed during training')
        changed=any(not torch.equal(generator_before[k],v) for k,v in model.generator.state_dict().items())
        if updates>start and not changed:raise AssertionError('Generator failed to update')
        report=dict(updates=last,prior_unchanged=unchanged,generator_changed=changed,selection_metric=selection,best_validation_objective=best,
                    best_validation_feature_norm=best if velocity_weight==0 else None,endpoint_velocity_weight=velocity_weight,smoke=smoke)
        (run/'report.json').write_text(json.dumps(report,indent=2));return report
    except KeyboardInterrupt:
        save(last,'interrupted.pt');raise
    finally:writer.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'));p.add_argument('--human',type=Path,required=True);p.add_argument('--robot',type=Path,default=Path('dataset/robot_motion_prior/processed/pilot'));p.add_argument('--run',type=Path,required=True);p.add_argument('--updates',type=int,default=100000);p.add_argument('--device',default='cuda');p.add_argument('--resume',type=Path);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();train(a.config,a.human,a.robot,a.run,a.updates,a.device,a.resume,a.smoke)
if __name__=='__main__':main()
