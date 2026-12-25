"""Render the current CommU body-motion pipeline as slide-ready vector/raster art."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/commu-chart-matplotlib')
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(20,11.25),dpi=180)
fig.patch.set_facecolor('white');ax.set_facecolor('white')
ax.set(xlim=(0,20),ylim=(0,11.25));ax.axis('off')
fig.subplots_adjust(0,0,1,1)
ink='#152B41';muted='#526578';line='#8090A0';body='#2167AE';face='#087E80'

def label(x,y,text,size=15,color=ink,weight='normal',ha='center',va='center',**kw):
    return ax.text(x,y,text,fontsize=size,color=color,weight=weight,ha=ha,va=va,**kw)

def box(x,y,w,h,title,detail='',accent=ink,fill='white',size=18,detail_size=14):
    patch=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',linewidth=1.3,edgecolor=accent,facecolor=fill,zorder=4)
    ax.add_patch(patch)
    if detail:
        label(x,y+(.35 if '\n' in detail else .16),title,size,accent,'bold',zorder=5)
        label(x,y-(.28 if '\n' in detail else .19),detail,detail_size,muted,zorder=5,linespacing=1.35)
    else:label(x,y,title,size,accent,'bold',zorder=5)
    return patch

def path(points,color=line,width=1.6,dashed=False,arrow=True):
    xs,ys=zip(*points)
    ax.plot(xs,ys,color=color,lw=width,ls=(0,(4,3)) if dashed else '-',solid_capstyle='round',zorder=2)
    if arrow:
        start,end=points[-2:]
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=17,color=color,linewidth=width,zorder=3))

label(.8,10.7,'Speech-driven body motion for CommU',29,weight='bold',ha='left')
label(.8,10.25,'Current local pipeline  |  Human motion generation → robot retargeting → synchronized playback',16,muted,ha='left')

box(2.05,9.25,2.55,.95,'Input sentence',size=17)
box(5.6,9.25,3.3,.95,'Text-to-speech','macOS Samantha',size=17)
box(10,9.25,4.25,.95,'Prepared speech audio','Mono, 16 kHz · aligned duration',size=18)
box(17.35,9.25,3.15,.95,'WAV recording','Alternative audio input',size=17)
path([(3.325,9.25),(3.93,9.25)])
path([(7.25,9.25),(7.855,9.25)])
path([(15.775,9.25),(12.145,9.25)])

ax.add_patch(FancyBboxPatch((.8,4.2),18.4,3.7,boxstyle='round,pad=0.02,rounding_size=.17',edgecolor=body,facecolor='#F2F7FD',linewidth=1.2,zorder=0))
label(10,7.5,'BODY MOTION GENERATION AND RETARGETING',17,body,'bold')
path([(10,8.755),(10,8.3),(3.7,8.3),(3.7,6.94)],body,width=1.8)

box(3.7,6.1,5.25,1.6,'EMAGE','Speech → human motion\nSMPL-X joint rotations',accent=body,size=21,detail_size=15)
box(10,6.1,5.25,1.6,'Kinematic target mapping','Forward kinematics · local targets\nPart-wise length normalization',accent=body,size=19,detail_size=14)
box(16.3,6.1,5.25,1.6,'Direct inverse kinematics','Search allowed joint angles\nApply per-joint speed limits',accent=body,size=19,detail_size=14)
path([(6.345,6.1),(7.355,6.1)],body,width=1.8)
path([(12.645,6.1),(13.655,6.1)],body,width=1.8)
label(10,4.66,'9 body control channels: torso (2) + arms (4) + head (3)',16,body,'bold')
path([(16.3,5.28),(16.3,3.94),(10,3.94),(10,3.55)],body,width=1.8)

box(10,3.0,9,1.05,'Validate & prepare motion clip','Check timing, finite angles and joint limits · 30 Hz',size=20,detail_size=15)
path([(10,2.455),(10,1.79)],ink,width=1.8)
box(10,1.2,9,1.12,'Unity · CommU motion playback','Speech + 9 body channels · shared playback clock',accent=ink,fill='#F4F6F8',size=21,detail_size=15)

path([(11.65,8.755),(11.65,8.52),(19.5,8.52),(19.5,1.2),(14.53,1.2)],muted,width=1.35,dashed=True)
label(19.76,5.25,'Speech audio for playback',12,muted,rotation=270)
label(.8,.23,'Arms-only mode holds torso and head joints neutral.',12,muted,ha='left')
label(19.2,.23,'Generation completes before playback begins.',12,muted,ha='right')

fig.savefig(OUT/'commu_body_system_chart.png',dpi=200,facecolor='white')
fig.savefig(OUT/'commu_body_system_chart.svg',facecolor='white')
plt.close(fig)
print(OUT/'commu_body_system_chart.png')
