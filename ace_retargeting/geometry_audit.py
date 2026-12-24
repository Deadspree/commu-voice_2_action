"""Audit state positions/velocities against calibrated Unity FK; no training loss."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from .fk import UnityFK,validate

def consistency(states,fk,dt=1/30):
    x=torch.as_tensor(states,dtype=torch.float32,device=fk.positions.device)
    with torch.no_grad():
        reports={}
        for clamp,label in [(False,'unclamped'),(True,'unity_clamped')]:
            endpoints,torso=fk(x[:,:9],clamp=clamp)
            per=torch.linalg.vector_norm(endpoints-x[:,22:31].reshape(-1,3,3),dim=-1)
            velocity=(endpoints[2:]-endpoints[:-2])/(2*dt)
            vel=torch.linalg.vector_norm(velocity-x[1:-1,31:40].reshape(-1,3,3),dim=-1)
            reports[label]=dict(endpoint_position_mean=per.mean(0).tolist(),endpoint_position_max=per.max(0).values.tolist(),torso_position_mean=float(torch.linalg.vector_norm(torso-x[:,9:12],dim=-1).mean()),endpoint_velocity_mean=vel.mean(0).tolist())
        implied=(x[2:,22:31]-x[:-2,22:31])/(2*dt)
        reports['predicted_position_derivative_vs_velocity_mean']=torch.linalg.vector_norm((implied-x[1:-1,31:40]).reshape(-1,3,3),dim=-1).mean(0).tolist()
        return reports

def audit(exports,calibration_path,output):
    exports=Path(exports);cal=json.loads(Path(calibration_path).read_text());suite=json.loads((exports/'half/comparison_suite.json').read_text())
    assert abs(cal['referenceLength']-suite['referenceLength'])<1e-5
    limits=np.radians([[j['min'],j['max']] for j in suite['rigMetadata']['joint_limits_degrees']]);gold=validate(cal,limits);fk=UnityFK(cal,limits);torch.set_num_threads(2);rows=[]
    for speed in ['original','half','quarter']:
        bundle=json.loads((exports/speed/'comparison_suite.json').read_text())
        for desc in bundle['clips']:
            f=json.loads((exports/speed/desc['file']).read_text())['frames']
            for key,label in [('best',bundle['middleLabel']),('last',bundle['rightLabel'])]:
                states=np.array([x[key+'State'] for x in f],np.float32)
                rows.append(dict(speed=speed,clip=desc['label'],model=label,**consistency(states,fk,bundle['dt'])))
    report=dict(calibration_sha256=hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),calibration_validation=gold,endpoints=['left_hand','right_hand','head'],position_units='neutral base-to-head reference lengths',velocity_units='reference lengths per second in rotating torso coordinates',orientation_consistency='not evaluated; FK currently returns positions only',seed_frames_included_in_position_report=True,velocity_boundaries_excluded=True,rows=rows)
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--exports',required=True);p.add_argument('--calibration',default='ace_retargeting/configs/commu_fk.json');p.add_argument('--output',required=True);a=p.parse_args();audit(a.exports,a.calibration,a.output)
