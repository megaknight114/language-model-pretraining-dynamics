from pretrain_score import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
f=Path('/System/Library/Fonts/STHeiti Light.ttc')
if f.exists():plt.rcParams['font.family']=FontProperties(fname=str(f)).get_name()
ink='#132F43';muted='#50677D';colors=['#B55228','#027A72']
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted})
fig,axes=plt.subplots(1,2,figsize=(11.5,4.9))
fig.subplots_adjust(left=.074,right=.957,top=.732,bottom=.2,wspace=.23)
fig.text(.047,.91,'训练前能否预测最低验证 loss？',size=20)
fig.text(.047,.83,'128 次独立初始化的评估训练    /    8 种架构    /    8 套未见语料组合    /    固定 AdamW，训练上限 320 步',size=11,color=muted)
with open('predictions.csv') as h:rows=list(csv.DictReader(h))
ax,ax2=axes
xx=np.concatenate([[float(r['best']),float(r['texts'])] for r in rows])
mn=xx.min()-.035;mx=xx.max()+.035
ax2.plot([mn,mx],[mn,mx],color='#73869B',lw=1.0,ls='--')
for j,n in enumerate((16,64)):
    subset=[r for r in rows if int(r['windows'])==n]
    curves=[]
    for r in subset:
        with np.load(f"jobs/{r['arch']}-{r['corpus']}-{r['replica']}.npz") as z:
            times=z['times'];y=z['curves'].mean(1);curves.append(y)
            assert abs(y.min()-float(r['best']))<1e-7
    y=np.array(curves)
    ax.plot(times,y.mean(0),color=colors[j],lw=2.4,label=f'{n*128:,} 个训练 token')
    ax.fill_between(times,*np.percentile(y,[25,75],axis=0),color=colors[j],alpha=.10,lw=0)
    ax2.scatter([float(r['best']) for r in subset],[float(r['texts']) for r in subset],s=22,c=colors[j],alpha=.7,edgecolors='none')
for p in axes:
    p.spines[:].set_visible(False);p.tick_params(length=0,pad=5)
    p.grid(axis='y',lw=.75,c='#e5ecee');p.set_axisbelow(True)
ax.set_xlim(0,320);ax.set_xticks([0,80,160,240,320]);ax.set_xlabel('训练步数');ax.set_title('验证 loss 先降后升',loc='left',size=13,pad=12);ax.legend(loc='upper left',frameon=False,fontsize=10)
ax2.set_xlim(mn,mx);ax2.set_ylim(mn,mx);ax2.set_xlabel('实际最低 loss');ax2.set_title('训练前的预测值与实际最低值',loc='left',size=13,pad=12)
ax2.set_ylabel('预测最低 loss')
fig.text(.047,.035,'左图为均值和四分位区间。右图每点为一次训练，使用架构和双侧语料统计，虚线为预测完全准确。',size=10,color=muted)
fig.savefig('NTP-Minimum.png',dpi=170)
