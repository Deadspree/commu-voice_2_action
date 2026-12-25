"""Render the current CommU inference pipeline as slide-ready vector/raster art."""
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
        label(x,y+.16,title,size,accent,'bold',zorder=5)
        label(x,y-.19,detail,detail_size,muted,zorder=5,linespacing=1.35)
    else:label(x,y,title,size,accent,'bold',zorder=5)
    return patch

def path(points,color=line,width=1.6,dashed=False,arrow=True):
    xs,ys=zip(*points)
    ax.plot(xs,ys,color=color,lw=width,ls=(0,(4,3)) if dashed else '-',solid_capstyle='round',zorder=2)
    if arrow:
        start,end=points[-2:]
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=17,color=color,linewidth=width,zorder=3))

label(.8,10.7,'Speech-driven motion generation for CommU',29,weight='bold',ha='left')
label(.8,10.25,'Current local prototype  |  Parallel body and facial processing  |  30 Hz playback',16,muted,ha='left')

box(2.05,9.35,2.55,.85,'Input sentence',size=17)
box(5.6,9.35,3.3,.85,'Text-to-speech','macOS Samantha',accent=ink,size=17)
box(10,9.35,4.25,.85,'Shared speech audio','Mono, 16 kHz · aligned duration',size=18)
box(17.35,9.35,3.15,.85,'WAV recording','Alternative audio input',size=17)
path([(3.325,9.35),(3.93,9.35)])
path([(7.25,9.35),(7.855,9.35)])
path([(15.775,9.35),(12.145,9.35)])

# The prepared audio fans out into independent process groups.
path([(10,8.9),(10,8.52),(5.3,8.52),(5.3,8.05)],body,width=1.8)
path([(10,8.9),(10,8.52),(14.7,8.52),(14.7,8.05)],face,width=1.8)

for x,w,col,fill,name,note in [
    (1.15,8.3,body,'#F2F7FD','WORKER 1 · BODY MOTION','Runs in parallel'),
    (10.55,8.3,face,'#EFF9F7','WORKER 2 · FACIAL MOTION','Optional · NVIDIA path')]:
    ax.add_patch(FancyBboxPatch((x,3.14),w,4.9,boxstyle='round,pad=0.02,rounding_size=.17',edgecolor=col,facecolor=fill,linewidth=1.2,zorder=0))
    label(x+.28,7.72,name,16,col,'bold',ha='left')
    label(x+w-.28,7.72,note,12,col,ha='right')

box(5.3,6.83,7.45,.92,'EMAGE','Speech-conditioned human body motion · SMPL-X',accent=body)
box(5.3,5.45,7.45,.92,'Human → CommU target mapping','Torso-frame targets · part-wise length normalization',accent=body)
box(5.3,4.07,7.45,.92,'Direct inverse kinematics','Joint-angle search · joint and speed limits',accent=body)
path([(5.3,6.35),(5.3,5.93)],body)
path([(5.3,4.97),(5.3,4.55)],body)
label(5.3,3.38,'9 body channels: torso (2) + arms (4) + head (3)',13,body,'bold')

box(14.7,6.83,7.45,.92,'NVIDIA Audio2Face','Speech-conditioned Mark facial animation',accent=face)
box(14.7,5.45,7.45,.92,'Facial rendering','Generated face video · 30 fps',accent=face)
box(14.7,4.07,7.45,.92,'MediaPipe + existing facial mapper','Face tracking → CommU facial joint angles',accent=face)
path([(14.7,6.35),(14.7,5.93)],face)
path([(14.7,4.97),(14.7,4.55)],face)
label(14.7,3.38,'5 face channels: eyes (3) + eyelid (1) + mouth (1)',13,face,'bold')

path([(5.3,3.12),(5.3,2.77),(8.6,2.77),(8.6,2.68)],body,width=1.8)
path([(14.7,3.12),(14.7,2.77),(11.4,2.77),(11.4,2.68)],face,width=1.8)
box(10,2.2,9.0,.92,'Join, validate and merge','Wait for enabled workers · check timestamps, frame counts and joint limits',size=19,detail_size=13.5)
path([(10,1.72),(10,1.35)],ink,width=1.8)
box(10,.85,9.0,.96,'Synchronized Unity playback · CommU','14 control channels + speech + facial video preview · shared clock',accent=ink,fill='#F4F6F8',size=19,detail_size=13.5)

# Speech itself bypasses motion generation and is replayed with the merged clip.
path([(11.65,8.9),(11.65,8.76),(19.45,8.76),(19.45,.85),(14.53,.85)],muted,width=1.35,dashed=True)
label(19.72,5.35,'Speech audio for playback',12,muted,rotation=270)
label(.8,.83,'PLAYBACK MODES',11,muted,'bold',ha='left')
label(.8,.47,'Arms only / Exclude head\nFacial motion on or off',11,muted,ha='left',linespacing=1.45)
label(19.2,.17,'Generation completes before playback begins.',11,muted,ha='right')

fig.savefig(OUT/'commu_system_chart.png',dpi=200,facecolor='white')
fig.savefig(OUT/'commu_system_chart.svg',facecolor='white')
plt.close(fig)
print(OUT/'commu_system_chart.png')
