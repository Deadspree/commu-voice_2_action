"""Offline frozen-prior capacity probe on hand reversals; not GAN retraining."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from .core import ACE
from .fk import UnityFK,validate
from robot_motion_prior.checkpoint import load

def detect_events(human,gan_states,fk,limits,caps=None,acc_caps=None):
    hp=human[:,79:85].reshape(-1,2,3).astype(float)
    with torch.no_grad():rp=fk(torch.from_numpy(gan_states[:,:9]).to(fk.positions.device))[0][:,:2].cpu().numpy()
    result=[]
    for hand in range(2):
        candidates=[]
        for t in range(16,len(human)-37):
            pre=(hp[t-1,hand]-hp[t-6,hand])*6;post=(hp[t+6,hand]-hp[t+1,hand])*6
            sp,sq=np.linalg.norm(pre),np.linalg.norm(post)
            if min(sp,sq)<.1:continue
            cosine=float(pre@post/(sp*sq))
            if cosine>-.2:continue
            if ((gan_states[t-1,:9]<limits[:,0]-1e-6)|(gan_states[t-1,:9]>limits[:,1]+1e-6)).any():continue
            joint_v=(gan_states[t-1,:9]-gan_states[t-2,:9])*30
            if caps is not None and (np.abs(joint_v)>caps+np.radians(.05)).any():continue
            if acc_caps is not None:
                stop=gan_states[t-1,:9]+np.sign(joint_v)*(joint_v**2/(2*acc_caps)+np.abs(joint_v)/30)
                if ((stop<limits[:,0])|(stop>limits[:,1])).any():continue
            rv=(rp[t-1,hand]-rp[t-6,hand])*6;rs=np.linalg.norm(rv)
            alignment=float(rv@pre/(rs*sp+1e-12))
            candidates.append(dict(frame=t,hand=hand,score=(1-cosine)*min(sp,sq),turnDegrees=float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),
                                   humanPreSpeed=float(sp),humanPostSpeed=float(sq),robotPreSpeed=float(rs),preAlignment=alignment,initiallyAligned=bool(rs>.03 and alignment>.25)))
        if not candidates:raise ValueError(f'No nontrivial human reversal with valid robot initialization for hand {hand}')
        eligible=[c for c in candidates if c['initiallyAligned']]
        result.append(max(eligible or candidates,key=lambda c:c['score']))
    return result

def task_cost(endpoints,q,raw_states,z,target,initial_q,caps,limits,hand,constraint_scale=1.,initial_velocity=None,acc_caps=None):
    """Batch costs. Endpoint geometry is evaluated after Unity-equivalent clamp only.
    Raw states remain unmodified in feedback; raw angle/speed violations penalized.
    """
    selected=endpoints[:,:,hand]
    error=(selected-target[:,None]).square().sum(-1).mean(0)
    dv=(selected[1:]-selected[:-1])*30-(target[1:]-target[:-1])[:,None]*30
    velocity=dv.square().sum(-1).mean(0)
    desired=target[min(6,len(target)-1)]-target[0];has_direction=desired.norm()>1e-6;desired=desired/desired.norm().clamp_min(1e-8)
    threshold=max(.02,float(((target[1:min(7,len(target))]-target[:min(6,len(target)-1)])*30).mean(0).norm())*.1)
    projected=((selected[1:]-selected[:-1])*30*desired).sum(-1)
    direction_penalty=torch.relu(threshold-projected[min(2,len(projected)-1):min(10,len(projected))]).square().mean(0)
    aligned=projected[:min(10,len(projected))]>threshold
    prompt=torch.stack([aligned[j:j+3].all(0) for j in range(max(1,len(aligned)-2))]).any(0)|~has_direction
    direction_penalty=direction_penalty*has_direction
    lo,hi=limits[:,0],limits[:,1];span=hi-lo
    excess=torch.relu(lo-q)+torch.relu(q-hi)
    speed=(q[1:]-q[:-1])*30;over=torch.relu(speed.abs()-caps)
    cost=error+.05*velocity+constraint_scale*(1000*(excess/span).square().mean((0,2))+30*(over/caps).square().mean((0,2)))
    cost=cost+.5*direction_penalty
    cost=cost+.002*((q-initial_q)/span).square().mean((0,2))
    if z is not None:cost=cost+1e-6*z.square().mean((0,2))
    if raw_states is not None:
        consistency=raw_states[:,:,22:31].reshape(*raw_states.shape[:2],3,3)-endpoints
        cost=cost+.05*consistency.square().mean((0,2,3))
    valid=((excess.max(0).values.max(-1).values<=np.radians(.0001)) & (over.max(0).values.max(-1).values<=np.radians(.05)))
    if acc_caps is not None:
        initial=initial_velocity.expand(1,q.shape[1],9)
        acceleration=torch.diff(torch.cat([initial,speed],0),dim=0)*30
        aover=torch.relu(acceleration.abs()-acc_caps)
        cost=cost+constraint_scale*30*(aover/acc_caps).square().mean((0,2))
        valid=valid & (aover.max(0).values.max(-1).values<=np.radians(1.))
    score=error+.05*velocity+(~prompt).float()
    return cost,valid,score

def rollout(prior,initial,z,mean,std):
    current=initial.expand(z.shape[1],-1);states=[current*std+mean]
    for codes in z:
        current,_=prior(current,codes);states.append(current*std+mean)
    return torch.stack(states)

def latent_search(model,n,fk,initial,targets,hand,gan_z,caps,limits,iterations=160,restarts=6,seed=23,initial_velocity=None,acc_caps=None):
    device=fk.positions.device;torch.manual_seed(seed)
    mean=torch.as_tensor(n.mean,device=device);std=torch.as_tensor(n.std,device=device)
    x=torch.as_tensor(n.encode(initial)[None],device=device);T=len(targets)-1
    base=torch.as_tensor(gan_z,device=device);bound=max(8.,float(base.abs().max())+2)
    z=torch.randn(T,restarts,32,device=device);z[:,0]=base;z[:,1]=0
    if restarts>3:z[:,3]=base+.5*z[:,3]
    if restarts>4:z[:,4]=base+2*z[:,4]
    if restarts>5:z[:,5]*=3
    z.requires_grad_(True);opt=torch.optim.Adam([z],lr=.08)
    target=torch.as_tensor(targets,device=device);iq=torch.as_tensor(initial[:9],device=device)
    winners={True:None,False:None};timer=time.monotonic()
    refinement=False
    for iteration in range(iterations+201):
        if iteration==iterations and winners[True] is not None:break
        if iteration==iterations and winners[True] is None:
            refinement=True
            if winners[False] is not None:
                with torch.no_grad():z[:,0]=torch.as_tensor(winners[False]['latents'],device=device)
            winners[False]=None;opt=torch.optim.Adam([z],lr=.025)
        states=rollout(model.prior,x,z,mean,std);q=states[:,:,:9];endpoints=fk(q)[0]
        costs,valid,scores=task_cost(endpoints,q,states,z,target,iq,caps,limits,hand,1000. if refinement else 1.,initial_velocity,acc_caps)
        with torch.no_grad():
            for is_valid in (True,False):
                mask=(valid if is_valid else ~valid)&torch.isfinite(costs)
                if mask.any():
                    values=(scores if is_valid else costs).masked_fill(~mask,float('inf'));k=int(values.argmin());value=float(values[k])
                    if winners[is_valid] is None or value<winners[is_valid]['score']:
                        winners[is_valid]=dict(score=value,states=states[:,k].detach().cpu().numpy(),latents=z[:,k].detach().cpu().numpy().copy(),iteration=iteration,restart=k)
        if iteration==iterations+200:break
        opt.zero_grad();loss=torch.nan_to_num(costs,nan=1e8,posinf=1e8).mean();loss.backward();torch.nn.utils.clip_grad_norm_([z],10);opt.step()
        with torch.no_grad():z.clamp_(-bound,bound)
        if iteration%40==0:print('search',hand,iteration,'best feasible',None if winners[True] is None else winners[True]['score'],'seconds',round(time.monotonic()-timer,1),flush=True)
    winner=winners[True] or winners[False]
    if winner is None:raise FloatingPointError('No finite search candidate')
    winner.update(feasible=winners[True] is not None,latentBound=bound,restarts=restarts,iterations=iteration,feasibilityRefinement=refinement)
    return winner

def joint_oracle(fk,initial,targets,hand,caps,limits,iterations=300,initial_velocity=None,acc_caps=None):
    device=fk.positions.device;T=len(targets)-1;target=torch.as_tensor(targets,device=device)
    iq=torch.as_tensor(initial[:9],device=device);u=torch.zeros(T,3,9,device=device);u[:,1:]=torch.randn_like(u[:,1:])*.3;u.requires_grad_(True)
    if acc_caps is not None:
        with torch.no_grad():
            velocity=initial_velocity.clone()
            for t in range(T):
                normalized=(-velocity*30/acc_caps).clamp(-.999,.999);u[t,0]=normalized.atanh();velocity=velocity+normalized*acc_caps/30
    opt=torch.optim.Adam([u],lr=.08);best=None
    for step in range(iterations):
        current=iq.expand(3,-1);qs=[current];velocity=None if initial_velocity is None else initial_velocity.expand(3,-1)
        for delta in u:
            if acc_caps is None:current=torch.maximum(limits[:,0],torch.minimum(limits[:,1],current+delta.tanh()*caps/30))
            else:
                velocity=(velocity+delta.tanh()*acc_caps/30).clamp(-caps,caps);current=current+velocity/30
            qs.append(current)
        q=torch.stack(qs);ep=fk(q)[0];cost,valid,score=task_cost(ep,q,None,None,target,iq,caps,limits,hand,1.,initial_velocity,acc_caps)
        with torch.no_grad():
            values=score.masked_fill(~valid,float('inf')) if valid.any() else cost;k=int(values.argmin());value=float(values[k]);feasible=bool(valid[k])
            if best is None or (feasible and not best['feasible']) or (feasible==best['feasible'] and value<best['score']):best=dict(score=value,angles=q[:,k].detach().cpu().numpy(),feasible=feasible)
        opt.zero_grad();cost.mean().backward();opt.step()
    return best

def measure(states,targets,fk,limits,caps,hand,consistency=True,initial_velocity=None,acc_caps=None):
    q=torch.as_tensor(states[:,:9],device=fk.positions.device)
    with torch.no_grad():ep=fk(q)[0].cpu().numpy()
    p=ep[:,hand];v=np.diff(p,axis=0)*30;tv=np.diff(targets,axis=0)*30
    excess=np.maximum(limits[:,0]-states[:,:9],np.maximum(states[:,:9]-limits[:,1],0));speed=np.abs(np.diff(states[:,:9],axis=0)*30)
    desired=(targets[min(6,len(targets)-1)]-targets[0]);desired/=max(np.linalg.norm(desired),1e-8)
    projection=v@desired;threshold=max(.02,float(np.linalg.norm(tv[:6].mean(0)))*.1)
    sustained=np.convolve((projection>threshold).astype(int),np.ones(3,int),'valid');hits=np.flatnonzero(sustained>=3)
    acceleration=None if initial_velocity is None else np.diff(np.r_[initial_velocity[None],np.diff(states[:,:9],axis=0)*30],axis=0)*30
    return dict(handPositionError=float(np.linalg.norm(p[1:]-targets[1:],axis=-1).mean()),
                handVelocityError=float(np.linalg.norm(v-tv,axis=-1).mean()),
                reversalDelaySeconds=float(hits[0]/30) if len(hits) else -1.,
                rawLimitFrames=int((excess>np.radians(.0001)).any(-1).sum()),
                speedViolationTransitions=int((speed>caps+np.radians(.05)).any(-1).sum()),
                maxSpeedExcessDegreesPerSecond=float(np.degrees(np.maximum(speed-caps,0).max())),
                accelerationViolationTransitions=None if acc_caps is None else int((np.abs(acceleration)>acc_caps+np.radians(1.)).any(-1).sum()),
                maxAccelerationDegreesPerSecond2=None if acceleration is None else float(np.degrees(np.abs(acceleration).max())),
                maxOvershootDegrees=float(np.degrees(excess.max())),
                endpointConsistencyError=float(np.linalg.norm(states[:,22:31].reshape(-1,3,3)-ep,axis=-1).mean()) if consistency else None)

def run(run_dir,active_dir,calibration_path,output,device='cuda',iterations=160,acceleration_check=False):
    run_dir=Path(run_dir);active_dir=Path(active_dir);output=Path(output)
    if output.exists():raise FileExistsError('Choose a new output directory')
    suite=json.loads((active_dir/'comparison_suite.json').read_text());source=json.loads((active_dir/'clip_2.json').read_text())['frames']
    ck=torch.load(run_dir/'checkpoints/last.pt',map_location=device,weights_only=False)
    if hashlib.sha256((run_dir/'checkpoints/last.pt').read_bytes()).hexdigest()!=suite['lastSha']:raise ValueError('Source GAN checkpoint changed')
    prior_path=Path(ck['config']['prior_checkpoint'])
    if hashlib.sha256(prior_path.read_bytes()).hexdigest()!=suite['priorSha']:raise ValueError('Prior checksum mismatch')
    model,n,pc=load(prior_path,device);torch.set_num_threads(2);ace=ACE(model.prior,97).to(device);ace.generator.load_state_dict(ck['generator']);ace.eval();ace.requires_grad_(False)
    meta=suite['rigMetadata'];limits=np.radians(np.array([[l['min'],l['max']] for l in meta['joint_limits_degrees']],np.float32))
    cfg=meta['collection_config'];caps=np.radians(np.array([cfg['torsoSpeedDegrees']]*2+[cfg['armSpeedDegrees']]*4+[cfg['headSpeedDegrees']]*3,np.float32))
    calibration=json.loads(Path(calibration_path).read_text());calibration_check=validate(calibration,limits)
    fk=UnityFK(calibration,limits).to(device);tl=torch.as_tensor(limits,device=device);tc=torch.as_tensor(caps,device=device)
    human=np.array([f['human'] for f in source],np.float32);baseline=np.array([f['lastState'] for f in source],np.float32)
    acc_caps=3.5*caps/cfg['minimumDuration'] if acceleration_check else None
    ta=None if acc_caps is None else torch.as_tensor(acc_caps,device=device)
    selection_acc=3.5*caps/cfg['minimumDuration']
    events=detect_events(human,baseline,fk,limits,caps,selection_acc);output.mkdir(parents=True);descriptors=[];results=[]
    hm=torch.as_tensor(ck['human_normalization']['mean'],device=device);hs=torch.as_tensor(ck['human_normalization']['std'],device=device)
    for event in events:
        pivot=event['frame']-1;start=pivot-9;end=event['frame']+35;h=human[start:end+1];gan=baseline[start:end+1];initial=baseline[pivot].copy();hand=event['hand']
        with torch.no_grad():
            old=torch.as_tensor(n.encode(baseline[pivot:end]),device=device);hn=(torch.as_tensor(human[pivot+1:end+1],device=device)-hm)/hs
            gan_z=ace.generator(torch.cat([hn,old],-1)).cpu().numpy()
            anchor=fk(torch.as_tensor(initial[:9][None],device=device))[0][0,hand].cpu().numpy()
        for mode in ('motion','absolute'):
            iv=(baseline[pivot,:9]-baseline[pivot-1,:9])*30;tiv=torch.as_tensor(iv,device=device)
            goal=human[pivot:end+1,79+3*hand:82+3*hand].copy()
            if mode=='motion':goal+=anchor-goal[0]
            print('EVENT',event,'mode',mode,flush=True)
            found=latent_search(ace,n,fk,initial,goal,hand,gan_z,tc,tl,iterations,seed=23+hand,initial_velocity=tiv,acc_caps=ta)
            direct=joint_oracle(fk,initial,goal,hand,tc,tl,initial_velocity=tiv,acc_caps=ta)
            ik_states=np.tile(initial,(len(goal),1));ik_states[:,:9]=direct['angles']
            reports=dict(gan=measure(baseline[pivot:end+1],goal,fk,limits,caps,hand,initial_velocity=iv,acc_caps=acc_caps),search=measure(found['states'],goal,fk,limits,caps,hand,initial_velocity=iv,acc_caps=acc_caps),jointOracle=measure(ik_states,goal,fk,limits,caps,hand,False,iv,acc_caps))
            search=np.concatenate([baseline[start:pivot],found['states']]);targets=h[:,79+3*hand:82+3*hand].copy()
            if mode=='motion':targets+=anchor-human[pivot,79+3*hand:82+3*hand]
            frames=[]
            for i,(hu,a,b,target) in enumerate(zip(h,gan,search,targets)):
                frames.append(dict(timestamp=i/30,human=hu.tolist(),bestState=a.tolist(),lastState=b.tolist(),bestAngles=np.r_[np.degrees(a[:9]),np.zeros(5)].tolist(),lastAngles=np.r_[np.degrees(b[:9]),np.zeros(5)].tolist(),target=target.tolist()))
            index=len(descriptors);name='Left' if hand==0 else 'Right'
            source_start=suite['clips'][2]['sourceStartSeconds'];source_frame=suite['clips'][2]['startFrame']
            descriptor=dict(file=f'clip_{index}.json',label=f'{name} / {mode}',trajectory=suite['clips'][2]['trajectory'],startFrame=source_frame+start,
                            frames=len(frames),sourceStartSeconds=source_start+start/30,sourceEndSeconds=source_start+end/30,
                            initialRobotState=gan[0].tolist(),switchTime=(event['frame']-start)/30,targetHand=hand,
                            activeSwitchSeconds=event['frame']/30,turnDegrees=event['turnDegrees'],oraclePositionError=reports['jointOracle']['handPositionError'],
                            hasAccelerationCheck=acceleration_check,accelerationCapsDegrees=None if acc_caps is None else np.degrees(acc_caps).tolist(),
                            searchFeasible=found['feasible'],
                            hasResponseMetric=True,ganResponseDelay=reports['gan']['reversalDelaySeconds'],searchResponseDelay=reports['search']['reversalDelaySeconds'],jointResponseDelay=reports['jointOracle']['reversalDelaySeconds'],
                            terminationReason='search feasible under configured checks' if found['feasible'] else 'NO fully feasible search candidate found')
            descriptors.append(descriptor);(output/descriptor['file']).write_text(json.dumps(dict(version=1,frames=frames),allow_nan=False))
            record=dict(event=event,goalMode=mode,metrics=reports,search={k:v for k,v in found.items() if k not in ('states','latents')})
            results.append(record);print(json.dumps(record),flush=True)
            np.savez_compressed(output/f'search_{index}.npz',latents=found['latents'],jointOracleAngles=direct['angles'],targets=goal)
    plan_sha=hashlib.sha256(b''.join((output/f'search_{i}.npz').read_bytes() for i in range(len(descriptors)))).hexdigest()
    bundle=dict(suite);bundle.update(title='Active reversal: GAN vs latent search',middleLabel='GAN last.pt',rightLabel='Offline latent search',goalDescription='Green ring = selected hand target. Search has future target lookahead AFTER the switch; this tests prior capacity, not online policy quality.',bestUpdate=ck['update'],lastUpdate=0,bestSha=suite['lastSha'],lastSha=plan_sha,clips=descriptors,initialRobotState=descriptors[0]['initialRobotState'],selection='Strongest hand reversal per side with valid initialization and positive pre-turn robot/human velocity alignment',display='Shared GAN prefix, then separate raw-feedback GAN and optimized-latent branches')
    (output/'comparison_suite.json').write_text(json.dumps(bundle,indent=2,allow_nan=False))
    report=dict(calibration=calibration_check,sourceGAN=suite['lastSha'],priorSha=suite['priorSha'],events=events,results=results,
                protocol=dict(lookahead='offline full post-switch target; capacity oracle, not a fair online policy',prefix='GAN unchanged until switch',
                              feedback='all 40 raw model state values, no correction or clamp',speedCaps='collector 45/90/30 deg/s, not hardware certification',
                              searchIterations=iterations,jointOracle='direct joint deltas constrained to limits and speed caps; not generated by prior',
                              accelerationEnvelope=None if acc_caps is None else dict(degrees=np.degrees(acc_caps).tolist(),basis='3.5 * collector speed / minimumDuration; margin above minimum-jerk theoretical peak ratio 3.079; not a hardware specification'),
                              directionObjective='extra 0.5*positive-projection deficit squared from frames 3-10; feasible solutions with a sustained 3-frame response within 10 frames rank ahead by score penalty 1 for no prompt turn',
                              caveat='Search failure does not prove unreachable prior motion; no collision/torque validation'))
    (output/'search_results.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--active',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--iterations',type=int,default=160);p.add_argument('--collector-acceleration',action='store_true');a=p.parse_args();run(a.run,a.active,a.calibration,a.output,a.device,a.iterations,a.collector_acceleration)
if __name__=='__main__':main()
