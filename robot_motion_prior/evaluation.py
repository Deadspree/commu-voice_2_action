import numpy as np
import torch
from .metrics import metrics

def predict(model,loader,device):
    model.eval();ps=[];ts=[];bs=[];means=[];vars=[];gates=[]
    with torch.no_grad():
        for a,b in loader:
            a,b=a.to(device),b.to(device);o=model(a,b,sample=False)
            ps.append(o['prediction'].cpu().numpy());ts.append(b.cpu().numpy());bs.append(a.cpu().numpy())
            means.append(o['mean'].cpu().numpy());vars.append(o['logvar'].exp().cpu().numpy());gates.append(o['gates'].cpu().numpy())
    return {k:np.concatenate(v) for k,v in dict(prediction=ps,target=ts,previous=bs,latent_mean=means,posterior_variance=vars,gates=gates).items()}

def reconstruction_report(result,dataset,kl_reduction="sum"):
    n=dataset.normalizer;p,t,b=[n.decode(result[k]) for k in ('prediction','target','previous')]
    limits=[[x['min'],x['max']] for x in dataset.schema['rig']['joint_limits_degrees']]
    m=metrics(p,t,b,limits)
    m['reconstruction_norm']=float(np.linalg.norm(result['prediction']-result['target'],axis=1).mean())
    m['persistence_reconstruction_norm']=float(np.linalg.norm(result['previous']-result['target'],axis=1).mean())
    m['reconstruction_mse']=float(np.mean((result['prediction']-result['target'])**2))
    m['persistence_reconstruction_mse']=float(np.mean((result['previous']-result['target'])**2))
    mu=result['latent_mean'];var=result['posterior_variance']
    m['kl_sum_latent']=float((-.5*(1+np.log(var)-mu**2-var).sum(1)).mean())
    m['kl_mean_latent']=m['kl_sum_latent']/mu.shape[1]
    if kl_reduction not in ('sum','mean'):raise ValueError('Unknown KL reduction')
    m['kl']=m['kl_mean_latent'] if kl_reduction=='mean' else m['kl_sum_latent']
    g=result['gates'];m['gate_entropy']=float((-(g*np.log(g.clip(1e-12))).sum(1)).mean())
    for i,x in enumerate(g.mean(0)):m[f'expert_usage/{i}']=float(x)
    return m

def rollout(model,trajectory,normalizer,device,seconds=5,latent_conditioning="recorded"):
    if latent_conditioning not in ("recorded","feedback"):raise ValueError("Unknown latent conditioning")
    x=trajectory['states'];t=trajectory['timestamps'];dt=float(np.median(np.diff(t)))
    length=min(len(x),max(2,int(seconds/dt)+1));actual=x[:length];z=normalizer.encode(actual)
    tensor=torch.as_tensor(z,device=device);pred=[actual[0].copy()];current=tensor[:1];sensitivity=[]
    model.eval()
    with torch.no_grad():
        for i in range(1,length):
            encoder_previous=current if latent_conditioning=="feedback" else tensor[i-1:i]
            mu,_=model.encoder(encoder_previous,tensor[i:i+1])
            next_state,_=model.prior(current,mu)
            perturbed,_=model.prior(current,mu+.1)
            sensitivity.append(float((perturbed-next_state).norm().cpu()))
            current=next_state
            pred.append(normalizer.decode(current.cpu().numpy())[0])
    pred=np.asarray(pred,dtype=np.float64)
    report=dict(latent_conditioning=latent_conditioning,encoder_uses_recorded_next_state=True,finite=bool(np.isfinite(pred).all()),duration_seconds=float(t[length-1]-t[0]),
                angle_mae_deg=float(np.degrees(np.abs(pred[:,:9]-actual[:,:9])).mean()),
                latent_sensitivity=float(np.mean(sensitivity)))
    for name,values in [('predicted',pred),('recorded',actual)]:
        vel=np.gradient(values[:,:9],dt,axis=0);acc=np.gradient(vel,dt,axis=0);jerk=np.gradient(acc,dt,axis=0)
        report[name+'_acceleration_rms']=float(np.sqrt(np.mean(acc**2)))
        report[name+'_jerk_rms']=float(np.sqrt(np.mean(jerk**2)))
    lim=np.radians([[x['min'],x['max']] for x in trajectory['metadata']['joint_limits_degrees']])
    report['joint_limit_violation_frame_ratio']=float(((pred[:,:9]<lim[:,0])|(pred[:,:9]>lim[:,1])).any(1).mean())
    report['invalid_state_frame_ratio']=float((~np.isfinite(pred).all(1)).mean())
    qnorm=np.linalg.norm(pred[:,12:16],axis=1)
    report['invalid_quaternion_ratio']=float(((qnorm<1e-8)|~np.isfinite(qnorm)).mean())
    report={key:(None if isinstance(value,float) and not np.isfinite(value) else value) for key,value in report.items()}
    return pred,actual,t[:length],report
