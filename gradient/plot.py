from summarize import *
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from matplotlib.ticker import FuncFormatter
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#122c42','axes.labelcolor':'#3B526B','xtick.color':'#53667b','ytick.color':'#53667b','axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.unicode_minus':False})
def font(w):
    p=Path('/System/Library/Fonts/STHeiti '+w+'.ttc')
    return FontProperties(fname=str(p)) if p.exists() else FontProperties(family=['Noto Sans CJK SC','DejaVu Sans'])
ft=font('Light');bold=font('Medium')
rows,A=summary()
navy='#122c42';teal='#007d77';red='#c64829';blue='#4369b0';gray='#586c81'
fig=plt.figure(figsize=(13,8.8),facecolor='white')
def tx(x,y,t,n=12,c=navy,b=False,ha='left'):
    fig.text(x,y,t,fontsize=n,color=c,fontproperties=bold if b else ft,ha=ha,va='center')
tx(.058,.942,'梯度仍可预测，早期的验证优势却消失了',24,b=True)
tx(.059,.89,'技术手册与 Python 源码    /    186 万参数    /    3 个随机种子    /    1,200 步    /    仅评估完整模型',12,gray)
ax=fig.add_axes([.081,.52,.39,.252]);bx=fig.add_axes([.575,.52,.38,.252])
def style(a):
    a.set_axisbelow(True);a.grid(axis='y',color='#e1e9ed',lw=1)
    a.tick_params(length=0,pad=6,labelsize=10)
    a.set_xticks([100,300,600,900,1200])
    a.set_xlim(75,1230)
    a.set_xlabel('训练步数',fontproperties=ft,fontsize=11,labelpad=7)
for a in (ax,bx):style(a)
tx(.058,.827,'01   联合训练减普通训练的验证损失',15,b=True)
tx(.55,.827,'02   大小模型梯度的相关系数平方',15,b=True)
x=np.arange(1,13)*100
dd=np.array([[r['val']-z['val'] for r,z in zip(train('keep',s)[1:],train('full',s)[1:])] for s in SD])
ax.axhline(0,color=navy,lw=1,zorder=2)
ax.fill_between(x,dd.min(axis=0),dd.max(axis=0),color=teal,alpha=.13,lw=0)
y=dd.mean(axis=0)
ax.plot(x,y,color=teal,lw=2.6,marker='o',ms=4.3)
ax.set_ylim(min(-.12,dd.min()-.024),max(.05,dd.max()+.021))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:+.2f}' if v else '0'))
for i,dy in [(2,-17),(11,10)]:
    ax.annotate(f'{y[i]:+.3f}',(x[i],y[i]),xytext=(-9 if i==11 else 0,dy),textcoords='offset points',ha='center',color=red if y[i]>0 else teal,fontweight='bold',fontsize=10)
tx(.081,.421,'负值代表联合训练更好，阴影为三个种子的范围。',10,gray)
gx=[100,300,600,900,1200]
for k,c,t in [('keep',teal,'联合训练'),('switch',blue,'300 步后切回普通训练'),('cv',red,'仅纠偏')]:
    z=[A[k]['rho2'+str(i)] for i in gx]
    bx.plot(gx,z,lw=2.5,marker='o',ms=4.5,color=c,label=t)
bx.set_ylim(0,1.03);bx.set_yticks([0,.25,.5,.75,1])
bx.legend(loc='upper center',ncol=3,prop=ft,frameon=False,handlelength=1.4,columnspacing=1.1,handletextpad=.45,borderpad=.1)
tx(.575,.421,'固定验证探针，每个检查点使用 16 对样本，取三次训练的均值。',10,gray)
tx(.058,.354,'03   最终测试损失相对普通训练的变化',15,b=True)
tx(.951,.354,'每个点代表一个配对种子，数字为均值',10,gray,ha='right')
a=fig.add_axes([.228,.112,.68,.206])
items=[('project','联合训练加投影 *'),('keep','联合训练'),('switch','300 步后切回普通训练'),('aligned','仅改初始化'),('aux','仅辅助训练'),('cv','仅纠偏')]
items.sort(key=lambda pair:A[pair[0]]['test_delta'])
a.set_yticks(range(len(items)),[t for k,t in items],fontproperties=ft,fontsize=11)
a.tick_params(length=0,pad=7)
a.axvline(0,color=navy,lw=1)
a.grid(axis='x',color='#e1e9ed',lw=1)
a.set_axisbelow(True)
for i,(k,t) in enumerate(items):
    z=np.array([r['test_delta'] for r in rows if r['mode']==k])
    c=teal if k=='keep' else blue if k=='switch' else gray
    a.barh(i,z.mean(),color=c,height=.51,alpha=.25)
    a.scatter(z,i+np.array([-.11,0,.11]),s=20,color=c,linewidth=0,zorder=3)
    a.text(z.max()+.009,i,f'{z.mean():+.3f}',va='center',fontsize=10,color=c,fontweight='bold')
a.set_ylim(len(items)-.45,-.55)
a.set_xlim(-.012,max(r['test_delta'] for r in rows)+.055)
a.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:+.2f}' if v else '0'))
tx(.058,.037,'损失单位为 nats / BPE token，两个领域等权。  * 投影多一次小模型反传，估算矩阵计算量增加 22%。',10,gray)
fig.savefig('NTP-Persistence.png',dpi=170)
