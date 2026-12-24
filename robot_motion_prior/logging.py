import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from .state import JOINTS, ENDPOINTS

class RunLogger:
    def __init__(self,directory,resume_step=None):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.writer=SummaryWriter(str(self.directory/'tensorboard'),purge_step=resume_step,flush_secs=10)
    def scalars(self,prefix,values,step):
        for k,v in values.items():
            if isinstance(v,(int,float)) and np.isfinite(v):self.writer.add_scalar(prefix+'/'+k,v,step)
    def text(self,name,value):self.writer.add_text(name,json.dumps(value,indent=2,default=str),0)
    def diagnostics(self,result,rollout_values,step):
        for name in ['latent_mean','posterior_variance','gates']:
            self.writer.add_histogram('diagnostics/'+name,result[name],step)
        self.writer.add_histogram('diagnostics/latent_std',np.sqrt(result['posterior_variance']),step)
        self.writer.add_histogram('diagnostics/latent_mean_channel_std',result['latent_mean'].std(0),step)
        self.writer.add_histogram('diagnostics/average_expert_weights',result['gates'].mean(0),step)
        pred,actual,t,report=rollout_values
        self.scalars('rollout',report,step)
        for title,indices in [('joint_angles',range(9)),('keypoint_positions',range(22,31))]:
            fig,axes=plt.subplots(3,3,figsize=(11,7),sharex=True)
            for ax,i in zip(axes.flat,indices):
                ax.plot(t,actual[:,i],label='recorded');ax.plot(t,pred[:,i],label='reconstructed')
                name=JOINTS[i] if i<9 else ENDPOINTS[(i-22)//3]+'.'+'xyz'[(i-22)%3]
                ax.set_title(name);ax.set_ylabel('rad' if i<9 else 'reference lengths');ax.grid(alpha=.2)
            for ax in axes[-1]:ax.set_xlabel('seconds')
            axes.flat[0].legend();fig.tight_layout()
            folder=self.directory/'figures';folder.mkdir(exist_ok=True)
            fig.savefig(folder/f'{title}_{step:08d}.png')
            self.writer.add_figure('trajectories/'+title,fig,step,close=True)
    def close(self):
        try:self.writer.flush()
        finally:self.writer.close()
