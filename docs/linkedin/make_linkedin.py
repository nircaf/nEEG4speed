import matplotlib as mpl
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
for f in fm.findSystemFonts('/usr/share/fonts/opentype/inter'): fm.fontManager.addfont(f)
mpl.rcParams.update({'font.family':'Inter','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#d1d5db',
  'axes.labelcolor':'#4b5563','xtick.color':'#6b7280','ytick.color':'#6b7280','axes.linewidth':0.8,'xtick.major.size':0,'ytick.major.size':0})
INK,DIM,LIGHT='#111827','#6b7280','#e5e7eb'; BLUE='#2563eb'; PY='#b6bcc6'
fig=plt.figure(figsize=(12,15),dpi=200); fig.patch.set_facecolor('white')
T=lambda x,y,s,**k: fig.text(x,y,s,**k)
# header
T(.06,.955,'n',color=BLUE,fontsize=46,fontweight='black',va='top')
T(.06+.034,.955,'EEG4speed',color=INK,fontsize=46,fontweight='black',va='top')
T(.06,.905,'Native EEG analysis in one Rust binary. The same results as the Python stack, 8× faster.',color=DIM,fontsize=15.5,va='top')
# KPIs
for i,(v,l) in enumerate([('8.1×','faster'),('3.4×','less CPU time'),('2.0×','less memory'),('0.001 %','worst difference vs Python')]):
    x=.06+i*.225
    T(x,.855,v,color=BLUE if i<3 else INK,fontsize=34,fontweight='bold',va='top')
    T(x,.807,l,color=DIM,fontsize=12.5,va='top')
fig.add_artist(plt.Line2D([.06,.94],[.785,.785],color=LIGHT,lw=1))
for i,(hd,tx) in enumerate([('Cohorts in minutes','a whole night of PSG in about 15 seconds'),('Nothing to install','one binary: no Python, conda or pinning'),('Built for AI agents','tables and JSON that LLM tools can read')]):
    x=.06+i*.3
    T(x,.768,hd,color=INK,fontsize=12.5,fontweight='bold',va='top'); T(x,.748,tx,color=DIM,fontsize=10,va='top',wrap=True)
fig.add_artist(plt.Line2D([.06,.94],[.722,.722],color=LIGHT,lw=1))
# A: wall time per workload
ax=fig.add_axes([.24,.535,.70,.15])
w=['Light sleep, 2 h','Wake, 2 h','Wake, 2.5 h','Light sleep, 2 recs 3.7 h','Whole recording features']
py=[35.5,39.9,69.2,68.4,100.6]; rs=[5.5,6.3,9.5,14.3,3.2]; sp=[6.5,6.3,7.3,4.8,31.4]
y=range(len(w))[::-1]; h=.36
ax.barh([i+h/2 for i in y],py,height=h,color=PY,label='Python (MNE, YASA, PyPREP, AutoReject)')
ax.barh([i-h/2 for i in y],rs,height=h,color=BLUE,label='nEEG4speed')
for i,p,r,s in zip(y,py,rs,sp):
    ax.text(p+1.5,i+h/2,f'{p:.0f} s',va='center',fontsize=10,color=DIM)
    ax.text(r+1.5,i-h/2,f'{r:.1f} s   {s}× faster',va='center',fontsize=10,color=BLUE,fontweight='semibold')
ax.set_yticks(list(y)); ax.set_yticklabels(w,fontsize=11,color=INK); ax.set_xlim(0,118); ax.set_xlabel('wall time (s), lower is better',fontsize=10.5)
ax.spines['left'].set_visible(False); ax.grid(axis='x',color='#f3f4f6'); ax.set_axisbelow(True)
ax.legend(loc='lower right',bbox_to_anchor=(1.0,1.0),ncol=2,frameon=False,fontsize=10)
T(.06,.705,'Time to process the same recordings',color=INK,fontsize=16,fontweight='bold',va='top')
# B: throughput vs length
T(.06,.495,'Hours of EEG processed per minute',color=INK,fontsize=16,fontweight='bold',va='top')
ax=fig.add_axes([.08,.29,.38,.17])
L=[1,2,4,6]; ph=[1.3,2.1,3.3,3.6]; rh=[9.2,12.8,21.6,24.2]
ax.plot(L,ph,'-o',color=PY,lw=2.2,ms=7); ax.plot(L,rh,'-o',color=BLUE,lw=2.2,ms=7)
ax.text(6.15,rh[-1],'nEEG4speed',color=BLUE,fontsize=10.5,va='center',fontweight='semibold'); ax.text(6.15,ph[-1],'Python',color=DIM,fontsize=10.5,va='center')
ax.set_xticks(L); ax.set_xticklabels([f'{l} h' for l in L]); ax.set_xlim(.6,7.6); ax.set_ylim(0,27)
ax.set_xlabel('recording length, 19 channels at 512 Hz',fontsize=10.5); ax.grid(axis='y',color='#f3f4f6')
# C: memory
T(.54,.495,'Peak memory',color=INK,fontsize=16,fontweight='bold',va='top')
ax=fig.add_axes([.56,.29,.38,.17])
pm=[1.9,3.5,6.7,9.5]; rm=[0.7,1.2,2.3,4.0]; x=range(4); bw=.36
ax.bar([i-bw/2 for i in x],pm,bw,color=PY); ax.bar([i+bw/2 for i in x],rm,bw,color=BLUE)
for i,(a,b) in enumerate(zip(pm,rm)):
    ax.text(i-bw/2,a+.2,f'{a:g}',ha='center',fontsize=9.5,color=DIM); ax.text(i+bw/2,b+.2,f'{b:.1f}',ha='center',fontsize=9.5,color=BLUE,fontweight='semibold')
ax.set_xticks(list(x)); ax.set_xticklabels([f'{l} h' for l in L]); ax.set_ylabel('GiB',fontsize=10.5); ax.set_ylim(0,11); ax.grid(axis='y',color='#f3f4f6'); ax.set_axisbelow(True)
# D: what it does
fig.add_artist(plt.Line2D([.06,.94],[.245,.245],color=LIGHT,lw=1))
T(.06,.228,'What goes in, what comes out',color=INK,fontsize=16,fontweight='bold',va='top')
cols=[('In',['EDF / BDF','BrainVision','CSV / text','live streams (LSL, TCP)']),
      ('One command',['cleaning (PyPREP, AutoReject)','sleep staging (YASA)','heartbeat-evoked potentials','PSWE slow waves, ~500 features','group statistics for papers']),
      ('Out',['Parquet + CSV tables','figures + dashboard','JSON manifest for AI agents'])]
xs=[.06,.36,.70]; ws=[.26,.30,.24]
for (hd,items),x0,wd in zip(cols,xs,ws):
    fig.add_artist(FancyBboxPatch((x0,.062),wd,.142,boxstyle='round,pad=0,rounding_size=0.012',fc='#f8fafc' if hd!='One command' else '#eff6ff',ec='#e5e7eb' if hd!='One command' else '#bfdbfe',lw=1,transform=fig.transFigure))
    T(x0+.018,.19,hd,color=BLUE if hd=='One command' else DIM,fontsize=11.5,fontweight='bold',va='top')
    for k,it in enumerate(items):
        T(x0+.018,.163-k*.021,it,color=INK,fontsize=11,va='top')
for x in (.328,.668):
    T(x,.133,'→',color='#9ca3af',fontsize=20,ha='center',va='center')
T(.06,.032,'github.com/nircaf/nEEG4speed',color=BLUE,fontsize=13.5,fontweight='semibold',va='center')
T(.94,.032,'open source · MIT / Apache-2.0 · benchmarks on 4 CPU cores, median of 3 runs',color=DIM,fontsize=10,ha='right',va='center')
fig.savefig('neeg4speed-linkedin.png',facecolor='white')
