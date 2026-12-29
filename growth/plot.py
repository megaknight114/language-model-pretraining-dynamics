import numpy as np,csv
from pathlib import Path
from matplotlib.font_manager import FontProperties
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
font=Path('/System/Library/Fonts/STHeiti Light.ttc')
if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
ink='#142F45';muted='#48637A';blue='#22749D';orange='#D97631';teal='#007D72';lt='#EDF2F5';cols=[teal,orange,blue,'#755297']
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted})
seeds=(11,23,37,41,53,67)
def read(mode,s):return list(csv.DictReader(open(f'raw/{mode}-{s}.csv')))
allr=[read('grow',s) for s in seeds]
w=np.array([[[int(r['L'+str(j)]) for j in range(1,5)] for r in rows] for rows in allr])
A=np.array([[int(r['layer']) for r in rows[1:-1]] for rows in allr])
c=[(A==j).sum() for j in range(5)]
print('counts',c,'widths',w[:,-1].tolist(),'means',w[:,-1].mean(0),'growth events by check',(A!=0).sum(0))
print('max diff',max(float(r['max_logit_change']) for rows in allr for r in rows),max(abs(float(r['instant_loss_change'])) for rows in allr for r in rows))
fig=plt.figure(figsize=(11.6,6.2))
fig.text(.05,.922,'小型 Transformer 把新增容量集中在第一层',size=20)
fig.text(.05,.857,f'每 40 步检查一次    /    6 次独立训练共扩张 {90-c[0]} 次    /    每次给一层的前馈网络增加 16 个神经元',size=12,c=muted)
ax=fig.add_axes([.098,.535,.819,.242])
ax.set_xlim(-.5,14.5);ax.set_ylim(5.5,-.5)
ax.set_xticks(range(15),labels=[str(t) for t in range(40,640,40)])
ax.set_yticks(range(6),labels=[f'种子 {s}' for s in seeds])
ax.tick_params(length=0,pad=6,labelsize=10)
ax.spines[:].set_visible(False)
for (i,j),a in np.ndenumerate(A):
    ax.add_patch(FancyBboxPatch((j-.47,i-.445),.94,.89,boxstyle='round,pad=0,rounding_size=.08',color=cols[a-1] if a else lt,lw=0))
    ax.text(j,i,'L'+str(a) if a else '–',color='white' if a else '#8095A5',ha='center',va='center',fontsize=10)
for i in range(6):ax.text(14.72,i,f'{(A[i]>0).sum()} 次',ha='left',va='center',fontsize=10)
fig.text(.1,.432,'横轴为训练步数。L1、L2 表示本次加宽的层，灰格表示保持原状。',color=muted,fontsize=10)
fig.text(.05,.349,'每层前馈网络的平均宽度',size=14)
for j,name in enumerate(('L1','L2','L3','L4')):
    x=.05+.235*j
    ax=fig.add_axes([x,.095,.197,.185])
    a=w[:,:,j]
    t=np.arange(17)*40
    ax.fill_between(t,a.min(0),a.max(0),color=cols[j],alpha=.12,step='post',lw=0)
    ax.step(t,a.mean(0),where='post',lw=2.6,color=cols[j])
    ax.text(.0,.99,name,color=cols[j],transform=ax.transAxes,fontsize=12)
    ax.text(.99,.99,f'16 → {a[:,-1].mean():.1f}',ha='right',transform=ax.transAxes,size=12)
    ax.set_ylim(0,215);ax.set_xlim(0,640)
    ax.set_yticks([]);ax.set_xticks([0,320,640]);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=2,labelsize=9)
    ax.axhline(0,color='#CBD6DB',lw=1)
fig.text(.05,.017,'各图纵轴尺度相同。阴影为 6 次训练的最小至最大宽度。层数、注意力头数和模型隐藏维度保持不变。',size=10,color=muted)
fig.savefig('NTP-Growth.png',dpi=180)
