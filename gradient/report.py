import math
from summarize import *
A={z['mode']:z for z in readcsv('summary.csv')}
sp=readcsv('spaces.csv')
def metric(mode,it,k):
    return mean(z[k] for z in sp if z['mode']==mode and z['step']==it)
names=dict(full='普通训练',aligned='仅改初始化',aux='仅辅助损失',cv='仅纠偏',keep='联合训练',switch='第 300 步后切回普通训练',project='联合训练加投影')
def table(series,keys):
    return '\n'.join('|'+names[m]+'|'+''.join(format(A[m][k],'.4f' if k!='calibrated_s' else '.2f')+'|' for k in keys) for m in series)
def space(k,t):
    return '|'+names[k]+'|'+str(t)+'|'+''.join(format(metric(k,t,h),'.3f')+'|' for h in ['rho2','alpha_star','residual_fraction','keep_vs_aux','cv_vs_6'])
def dif(k='test',a='keep',b='full'):
    return A[a][k]-A[b][k]
def parts(k):
    return '、'.join(f"{z[k]:+.4f}" for z in readcsv('per_seed.csv') if z['mode']=='keep')
def goals():
    out=[]
    with open('targets.csv') as f:
        for z in csv.DictReader(f):
            if z['mode'] in ('full','keep'):
                out.append((float(z['target']),z['mode'],'|'+z['target']+'|'+names[z['mode']]+'|'+z['steps'].replace('|',' / ')+'|'+(format(float(z['TF']),'.2f') if z['TF'] else '—')+'|'+(format(float(z['sec']),'.2f') if z['sec'] else '—')+'|'))
    return '\n'.join(t[2] for t in sorted(out,key=lambda z:(-z[0],z[1])))
p=A['project']
text=f"""# Idea 3 在技术文本与源码预训练中的持续性

**这轮看到了持续的梯度相关性，也看到了早期验证优势，但到后段普通训练追上并反超。** 在这组预算和固定系数下，联合训练相对普通训练的测试损失差为 {dif():+.4f} nats/token，相当于等权困惑度变化 {(math.exp(dif())-1)*100:+.2f}%。三个种子逐一配对，差值为 {parts('test_delta')}。这是小模型试验，未验证大规模预训练的缩放规律。

![三组证据](NTP-Persistence.png)

## 1. 持续性和成本

运行 7 种方法，每种 3 个种子。每行是种子平均，所有损失都针对完整模型且越低越好。后段指第 1,000、1,100、1,200 步三次验证的平均值。普通、联合及切换的主矩阵工作量相同，最后一行多做一次小模型反传。时间按独占单进程交错微基准外推，训练原始时间另存。

|训练策略|验证 300|验证 600|验证 900|验证 1200|后段|测试|估计 TFLOP|校准秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table(M,['v3','v6','v9','v12','late','test','TF','calibrated_s'])}

分域测试与相对普通训练的配对差如下，最后一列是三个差值的样本标准差。验证与测试抽自不同文档，绝对难度有差异。

|训练策略|技术手册|Python|平均差|差值标准差|
|---|---:|---:|---:|---:|
{table(M,['manual','code','test_delta','sd_delta'])}

- 联合训练相对普通训练的验证差从第 300 步的 {dif('v3'):+.4f} 变为后段的 {dif('late'):+.4f}。切回普通训练的测试差为 {dif('test','switch'):+.4f}。切换时保留了已有的参数与 AdamW 状态。
- 只改变初始化会让最终测试损失变化 {dif('test','aligned'):+.4f}。从这个共同起点出发，联合训练相对同初始化的完整模型训练改善 {-dif('test','keep','aligned'):.4f}。这说明初始化是净效果中需要单独考虑的一部分。不能假定把联合训练直接搬到普通初始化也能得到相同改善。
- 将联合训练分别与仅辅助、仅纠偏相比，最终测试损失下降 {-dif('test','keep','aux'):.4f} 和 {-dif('test','keep','cv'):.4f}。这两个对照分别保留另一项与相同的数据分配。仅纠偏全程用固定系数，结果不能排除自适应系数的潜力。
- 投影版相对联合训练的测试差为 {dif('test','project','keep'):+.4f}，付出约 22.2% 额外矩阵工作量。投影组约 {100*p['conflict']:.1f}% 的训练步中，辅助项在投影前降低了当前纠偏梯度方向的线性下降量。双向投影在其余步骤也移除了沿该方向的额外分量。
 
下表用每 100 步观察一次的首次验证达标点计算成本。步数按种子 11、23、37 排列，缺失表示未达到，只有全部达到才计算均值。低于 100 步的优势无法可靠分辨。除了训练步本身，数据准备、验证和离线探针均未计入。

|目标损失|训练策略|首次观察步数|平均 TFLOP|校准秒|
|---:|---|---|---:|---:|
{goals()}

## 2. 相关性保持了，训练收益为何仍会消失

在每个已训练的参数点，取训练池中三个种子都未抽到的同一组 128 个窗口，依次做 64 对梯度差。下表各列为在每个种子上先算比值再平均。最优系数是事后估计，未用于训练。补空间占比衡量小模型无法直接影响的那部分完整梯度方差。

|参数来源|步数|ρ²|最优系数|补空间占比|加纠偏 / 仅辅助|仅纠偏 / 普通|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(space(k,t) for k,t in [('keep',300),('keep',1200),('cv',300),('cv',1200),('switch',1200),('full',1200)])}

最后两列是**在该行同一参数点上**，依理论公式估计的两种采样策略的原始梯度方差比，分别固定辅助权重 0.30 与 0。它们都没有把不同训练轨迹的 AdamW 更新混在一起。普通训练的参数从未训练对应的小模型，最后一行的极端值只反映在该点强行套用固定系数的风险。

联合训练末期，纠偏相对仅辅助的方差降幅仍约为 {(1-metric('keep',1200,'keep_vs_aux'))*100:.1f}%。仅纠偏轨迹上最优系数已经偏离固定值 0.83。与普通训练比，联合训练对辅助任务有持续的梯度偏差，且只能在共享方向降噪。在补空间里，四个完整样本的原始梯度方差是六样本的 1.5 倍。补空间占比随训练方案而改变，不能把这一统计量当成容量或因果效应的直接测量。

[数学推导](THEORY.md) 给出方差分解、按预算分配窗口、补空间下界、辅助偏差的稳态代价和投影的保证范围。[实验细节](PROTOCOL.md) 记录语料、结构、各组设置和时间口径。

## 3. 下一步最值得检验的假设

先分离初始化和持续辅助的影响。以不同强度的结构化初始化为一轴，以固定或随学习率减小的辅助权重为另一轴。用之前批次的梯度差估计最优纠偏系数和剩余方差，预测固定分配不划算时，直接把预算还给完整模型。另设只调初始化、只调系数的对照，把校准时间也计入成本。先看更大语料、多个训练长度和独立种子上的末段损失及达到同一损失的独占运行时间，再决定是否扩大规模。这是待检验方案，本轮没有运行自适应版本。

## 4. 查阅与复核

- per_seed.csv、summary.csv、targets.csv 分别给出各次结果、均值与达标成本。v3 代表 300 步验证，v12 代表 1,200 步验证。results 内有每次训练的完整曲线、固定验证探针和测试结果。spaces.csv 是额外的训练池探针。bench.csv 记录独占计时。
- 在解压目录内执行 python3 summarize.py 即可用附带记录重算主表，无需训练或 PyTorch。安装 matplotlib 及中文字体后运行 python3 plot.py 可重绘图表。report.py 重新生成这份报告的数字，文字解释仅针对本次原始实验。
- 从头复跑请在单独的副本中按 requirements.txt 准备 Python 3.12 环境，执行 sh reproduce.sh。所需原始语料来自 Mac 本机系统目录，脚本会覆盖副本中的同名结果。原文、训练数组、模型权重未打包。不同系统的手册、编译工具、Python 版本和分词器可能改变划分与结果，应核对原始 data.json 和 manifest.json。图中的中文在 macOS 使用华文黑体，其他系统需 Noto Sans CJK SC。
"""
Path('README.md').write_text(text)
