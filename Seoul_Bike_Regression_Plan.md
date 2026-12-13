# 首尔共享单车租赁需求：完整回归分析实施方案

> 基于 Jinhui Xu《Applied Regression Analysis and GLMs》第1—14章课程讲义（15份 PDF），结合 UCI Seoul Bike Sharing Demand 数据集。版本：2026-12-09。本文是研究设计与实验执行规范，不是已完成的实证报告。所有结果必须由实际代码生成。

## 0. 研究定位与总体原则

题目：**首尔共享单车租赁需求的回归建模、模型诊断与修正——基于逐小时气象与时间数据的实证研究**。

核心问题：天气与日历因素如何关联租赁需求？经典线性模型在哪些假设上不适用？如何依据诊断选择修正方法？修正后参数、精度和预测是否改善？本研究不是模型竞赛，也不将观察性关联解释为因果效应。

课程第1章 p.15 与第9章 pp.4–5、12–20 的建模策略是本项目主线：数据收集与准备 → 初步模型调查 → 候选变量缩减 → 模型精炼与选择 → 模型验证。诊断和修正是反复迭代的过程，不能先决定最终模型再寻找支持它的检验。

```mermaid
flowchart TD
 A[确定研究问题与时间划分] --> B[数据准备与探索]
 B --> C[一元回归与初步诊断]
 C --> D[多元候选模型与变量组检验]
 D --> E[函数形式与共线性及影响点诊断]
 E --> F[方差及时间相关结构诊断]
 F --> G[针对性修正]
 G --> H[白化残差与全套再诊断]
 H -->|仍有实质问题| E
 H -->|可接受| I[模型选择与独立验证]
 I --> J[最终推断与预测]
```

### 0.1 课件对应关系（页码均为 PDF 页码）

| 章节 | 课程内容 | 本项目落实 |
|---|---|---|
| Ch1（36页） | 一元模型、OLS、误差方差、正态模型与MLE | 气温等单因素回归、手算核验 |
| Ch2（63页） | t/F、一般线性检验、均值估计、个体预测、置信带、相关 | 系数与相关推断、ANOVA、预测区间 |
| Ch3（69页） | 残差、正态相关检验、Brown–Forsythe、BP、失拟F、变换 | 一元和多元基本诊断及Box–Cox |
| Ch4（28页） | 联合推断、同时均值/预测、过原点、测量误差、逆预测、X水平 | Bonferroni、Working–Hotelling；说明其余方法适用限制 |
| Ch5（19页） | 矩阵OLS、帽子矩阵、平方和、推断 | 手工矩阵实现与软件核对 |
| Ch6（52页） | 多元模型、估计、ANOVA、推断、诊断 | 分层加入天气和时间变量 |
| Ch7（48页） | 额外平方和、偏决定系数、标准化、共线性 | 变量组检验、边际贡献及稳定性 |
| Ch8（45页） | 多项式、交互、定性变量、回归函数比较 | 气温曲率、周末日内曲线差异 |
| Ch9（46页） | 建模流程、选择指标、搜索、验证 | 全子集、逐步、Cp、PRESS、时间验证 |
| Ch10（40页） | 附加变量图、删除残差、杠杆、DFFITS、Cook、DFBETAS、VIF | 完整精细诊断与影响点溯源 |
| Ch11（44页） | WLS、岭回归、Bootstrap | 方差/标准差函数、岭迹、反射区间 |
| Ch12（31页） | AR(1)、DW、Cochrane–Orcutt、Hildreth–Lu、差分、预测 | 时间相关修正和多步预测 |
| Ch13（58页） | 非线性最小二乘、诊断、参数推断、神经网络 | 非线性温度响应；NN可选 |
| Ch14 I（60页） | Logistic、MLE、参数检验、拟合优度 | 可选高需求预警分类 |
| Ch14 II（53页） | Logistic诊断、预测、多分类、有序分类、Poisson、GLM | 主线拓展计数回归；分类仅有实际问题时做 |

下文“课程”指讲义中的方法；“拓展”指结合数据特点提出的额外方法，如 HAC、White、BG、负二项、区块Bootstrap、Lasso、PCR、Prais–Winsten及联合FGLS。Ch11 明确标注稳健回归、LOWESS与回归树章节 omitted，因此不作为课程必做内容。

## 1. 数据、研究对象与预注册决策

来源：https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand 。文件 SeoulBikeData.csv；预期8760条、2017-12-01至2018-11-30，每小时一条。正式分析时核对文件而非假定数据无错误。

| 字段 | 名称 | 类型/单位 | 处理 |
|---|---|---|---|
| Date | Date | 日期 | 日/月/年解析 |
| Rented Bike Count | Y | 非负整数、辆次/小时 | 主响应 |
| Hour | Hour | 0–23 | 分类变量，0点基准 |
| Temperature | Temp | ℃ | 连续，必要时中心化 |
| Humidity | Hum | % | 连续 |
| Wind speed | Wind | m/s | 连续 |
| Visibility | Vis | 10m | 连续，可换算为km |
| Dew point temperature | Dew | ℃ | 重点检查与Temp、Hum的共线性 |
| Solar Radiation | Solar | MJ/m² | 连续，可能有大量零 |
| Rainfall | Rain | mm | 零值与正值分布分别检查 |
| Snowfall | Snow | cm | 同上 |
| Seasons | Season | 四季 | 冬季基准 |
| Holiday | Holiday | 节假日 | 非节假日基准 |
| Functioning Day | Func | 运营状态 | 用于界定分析对象 |

主要估计对象为正常运营条件下的每小时租赁量条件均值，不等于未受车辆库存或供给限制的潜在需求。停止运营的零值属于结构性零；预期正常运营8465条，实际核对。正常运营零值不能删除。若预测实际租赁量且已知运营状态，非运营直接预测0；未知运营状态需另行建模，不能用事后信息。

时间特征：Weekday、Weekend、Month、Trend（真实小时）、工作日早晚高峰可视化。避免同时加入完整月份与季节虚拟变量或完整星期与周末指标。单年数据无法验证跨年季节稳定性。

### 1.1 预先冻结分析设置

- 显著性水平0.05，双侧为默认；预先确定少数核心假设（Temp、Hum、Rain、小时组、周末×小时组），其余探索性检验记录多重比较。
- 解释分析：全样本正常运营数据；报告模型选择后的推断局限。预测分析：先冻结末段测试集，训练内完成全部选择、变换、权重、缩放及超参数调优。
- 主预测采用连续日历时间的扩展窗口，测试期例如2018-10-01至2018-11-30；训练期已有四季类别（具体以CSV为准）。验证期出现未见类别时不得偷看未来估计系数，改用日历周期编码或记录该折不适用。
- 天气实测值是条件预测输入，并非真实提前预测时必然可得；若用天气预报，另行评价预报误差。
- 所有模型比较注明样本范围、响应尺度、参数个数、是否使用历史真实Y及预测步长。禁止使用测试残差选择模型。

## 2. 环境与数据准备

```bash
uv add pandas numpy scipy statsmodels scikit-learn matplotlib seaborn patsy
```

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path

raw = pd.read_csv('data/raw/SeoulBikeData.csv', encoding='latin1')
assert raw.shape[1] == 14
print(raw.columns.tolist())  # 先人工核对列顺序，再重命名
raw.columns = ['Date','Y','Hour','Temp','Hum','Wind','Vis','Dew','Solar',
               'Rain','Snow','Season','Holiday','Func']
raw['Date'] = pd.to_datetime(raw.Date, format='%d/%m/%Y', errors='raise')
raw['Datetime'] = raw.Date + pd.to_timedelta(raw.Hour, unit='h')
raw = raw.sort_values('Datetime').reset_index(drop=True)
assert not raw.Datetime.duplicated().any()
assert raw.Hour.between(0,23).all()
assert raw.Y.ge(0).all() and (raw.Y % 1 == 0).all()
print(raw.isna().sum(), raw.describe(include='all'))
print(raw.groupby('Func').Y.agg(['size','min','max','mean']))
assert raw.Datetime.diff().dropna().eq(pd.Timedelta(hours=1)).all()
raw['Trend'] = (raw.Datetime - raw.Datetime.min()).dt.total_seconds()/3600
raw['Weekday'] = raw.Date.dt.dayofweek
raw['Weekend'] = (raw.Weekday >= 5).astype(int)
raw['Month'] = raw.Date.dt.month
raw['HolidayFlag'] = raw.Holiday.eq('Holiday').astype(int)
raw['RainFlag'] = raw.Rain.gt(0).astype(int)
raw['SnowFlag'] = raw.Snow.gt(0).astype(int)
# 对分类水平进行检查，不能把未知类别默认为0
assert set(raw.Holiday.unique()) == {'Holiday','No Holiday'}
assert set(raw.Func.unique()) == {'Yes','No'}
active = raw.loc[raw.Func.eq('Yes')].copy()
train = active.loc[active.Datetime < '2018-10-01'].copy()
test = active.loc[active.Datetime >= '2018-10-01'].copy()
```

检查温湿度物理范围、非负天气变量、露点与气温关系（允许测量/舍入误差）、异常日期、缺失小时。异常值先溯源；不得只因箱线图超界而删除暴雨、高需求等真实记录。保存数据审计表、处理前后行数和每项排除原因。保留完整时间轴，后续不得把删除非运营后的相邻行当相邻小时。

## 3. 初步探索与数据描述（Ch1–3、9）

输出：描述性统计（n、均值、标准差、分位数、偏度、峰度、零值比例）、分类频数、每日总量与每天运营小时数、全年逐小时曲线、季节/月/星期/小时均值与箱线图、工作日与周末曲线、星期×小时热图、8个天气散点图及平滑曲线、Pearson/Spearman矩阵。

日总量在非全天运营时不可直接与全天运营日比较；同时报告每运营小时均值。气温用摄氏度时不建议使用变异系数比较相对离散程度。

Pearson $r=S_{xy}/\sqrt{S_{xx}S_{yy}}$；Spearman 为秩的 Pearson 相关，并列值采用平均秩。Ch2 pp.52–63 的正态相关模型下零相关检验 $t=r\sqrt{(n-2)/(1-r^2)}$，Fisher变换 $z=\operatorname{atanh}(r)$ 的标准误约 $1/\sqrt{n-3}$。时间依赖下不直接宣称经典p值可靠，可用区块Bootstrap区间。相关不等于因果。

对组间差异可以补充 Welch t、ANOVA、Kruskal–Wallis（拓展），但逐小时不是独立样本；优先通过后续回归的变量组稳健检验回答问题。

## 4. 一元线性回归：完整走通一次（Ch1–5）

### 4.1 建立模型与估计

先选气温作为教学主例，再分别拟合 Hum、Wind、Vis、Dew、Solar、Rain、Snow。模型 $Y_i=\beta_0+\beta_1X_i+\epsilon_i$，均值函数 $E(Y_i|X_i)=\beta_0+\beta_1X_i$。经典条件：均值正确、误差均值0、同方差、互不相关；精确小样本t/F另需正态。

$$b_1=\frac{\sum(x_i-\bar x)(y_i-\bar y)}{\sum(x_i-\bar x)^2},\quad b_0=\bar y-b_1\bar x.$$

OLS最小化 $SSE=\sum e_i^2$，含截距时 $\sum e_i=0,\sum x_ie_i=0$。$MSE=SSE/(n-2)$；正态模型MLE的误差方差估计为 $SSE/n$，与无偏估计不同。输出OLS与手工值核对。

### 4.2 参数检验与ANOVA（Ch2）

$H_0:\beta_1=0$ vs $H_a:\beta_1\ne0$；$SE(b_1)=\sqrt{MSE/S_{xx}}$；$SE(b_0)=\sqrt{MSE(1/n+\bar x^2/S_{xx})}$。统计量 $t=(b_j-\beta_{j0})/SE(b_j)$，经典条件下自由度 $n-2$，置信区间 $b_j\pm t_{1-\alpha/2,n-2}SE(b_j)$。

| 来源 | 平方和 | df | MS | F |
|---|---|---|---|---|
| Regression | SSR | 1 | SSR | MSR/MSE |
| Error | SSE | n−2 | SSE/(n−2) | |
| Total | SSTO | n−1 | | |

$SSTO=SSR+SSE$；$R^2=1-SSE/SSTO=r^2$；经典 $F=t^2$。一般线性检验：完整模型含斜率，受限模型只含截距，$F=(SSE_R-SSE_F)/(SSE_F/(n-2))$。

### 4.3 均值估计、个体预测与同时推断（Ch2 pp.21–33；Ch4）

在实际气温范围内选低、中、高三个代表值（如训练分位数），对每个 $x_h$：

$$\hat y_h=b_0+b_1x_h,\quad s_h=\sqrt{MSE[1/n+(x_h-\bar x)^2/S_{xx}]}.$$

均值区间 $\hat y_h\pm t s_h$；新小时观测区间 $\hat y_h\pm t\sqrt{MSE+s_h^2}$。独立同条件的m个新观测均值将额外MSE换为MSE/m。Working–Hotelling全回归线置信带使用 $W=\sqrt{2F_{1-\alpha;2,n-2}}$ 代替t。g个预先指定均值或预测点的Bonferroni区间使用 $t_{1-\alpha/(2g),n-2}$；Scheffé同时预测临界值为 $\sqrt{gF_{1-\alpha;g,n-2}}$（相应经典独立新观测条件）。联合估计两个系数可用Bonferroni或联合F椭圆 $(b-\beta)'X'X(b-\beta)/(2MSE)\le F_{1-\alpha;2,n-2}$。

这些是课程基准公式，不应在确认时间相关或异方差后直接当最终区间。截距仅在X=0具有实际含义时解释。Ch4的过原点回归不适用（0℃并不意味着零需求）；逆预测气温无明确运营用途；测量误差可能造成衰减偏差，缺少测量误差信息时作为限制；X水平选择属于实验设计，不可事后改变观察性天气数据。

### 4.4 一元模型诊断（先做气温主例，其余批量执行）

按第7—12节相同规则检查散点/残差、正态、方差、时间依赖、影响点；重点说明一元模型遗漏小时与季节等因素，不能把所有异常当作随机误差问题。比较原始斜率与多元条件斜率，不能根据一元p值机械删除变量。

```python
weather = ['Temp','Hum','Wind','Vis','Dew','Solar','Rain','Snow']
slr = {v: smf.ols(f'Y ~ {v}', data=train).fit() for v in weather}
for v,m in slr.items():
    print(v, m.params.to_dict(), m.bse.to_dict(), m.rsquared, m.fvalue)
```

## 5. 多元回归与矩阵理论（Ch5–7）

统一记号：n为样本量，p为包含截距的设计矩阵有效列数（与课件一致），不是原始字段数。$Y=X\beta+\epsilon$，$b=(X'X)^{-1}X'Y$；实际数值计算优先QR/SVD而不是显式求逆。$H=X(X'X)^{-1}X'$，$\hat Y=HY,e=(I-H)Y$，$H^2=H,H'=H,\operatorname{tr}H=p$。经典 $Var(b|X)=\sigma^2(X'X)^{-1}$，$Var(e|X)=\sigma^2(I-H)$。正态下 $SSE/\sigma^2\sim\chi^2_{n-p}$，$MSE=SSE/(n-p)$。一般误差协方差 $\Omega$ 下 $Var(e|X)=(I-H)\Omega(I-H)'$。

### 5.1 分层基准模型

```python
W = 'Temp + Hum + Wind + Vis + Dew + Solar + Rain + Snow'
H = 'C(Hour, Treatment(reference=0))'
S = 'C(Season, Treatment(reference="Winter"))'
formulas = {
 'M1': f'Y ~ {W}',
 'M2': f'Y ~ {W} + {H}',
 'M3': f'Y ~ {W} + {H} + {S}',
 'M4': f'Y ~ {W} + {H} + {S} + HolidayFlag + Weekend',
 'M5': f'Y ~ {W} + {H} + {S} + HolidayFlag + Weekend + Trend',
}
models = {k:smf.ols(f, data=train).fit() for k,f in formulas.items()}
m = models['M4']
assert np.linalg.matrix_rank(m.model.exog) == m.model.exog.shape[1]
print(m.summary())
```

M1天气；M2加小时；M3加季节；M4加节假日与周末；M5探索趋势。M5趋势仅一年，可能混淆季节与增长。基准M4不是最终模型。分类变量m水平、含截距时仅m−1列；各系数相对指定基准，交互存在时主效应为参考条件下效应。

### 5.2 整体、单项与变量组检验（Ch6–7）

整体 $H_0:\beta_1=\cdots=\beta_{p-1}=0$，$F=[SSR/(p-1)]/[SSE/(n-p)]$。单系数t同第4节，df=n−p。完整模型F与受限模型R同样本嵌套，新增q个自由参数：

$$SSR(X_A|X_B)=SSE_R-SSE_F,\quad F=\frac{(SSE_R-SSE_F)/q}{SSE_F/(n-p_F)}.$$

额外平方和顺序依赖；区分顺序贡献与控制其余变量后的边际贡献。偏决定系数 $R^2_{Y,A|B}=(SSE_R-SSE_F)/SSE_R$，表示加入A解释掉原受限模型残差变异的比例；单变量偏相关符号取斜率符号、绝对值为偏R²平方根。可另用 $R^2_F-R^2_R$ 描述对总变异的增量，二者不相同。

```python
r,f = models['M1'],models['M2']
F,pval,q = f.compare_f_test(r)
partial_R2 = (r.ssr-f.ssr)/r.ssr
```

依次检验小时、季节、假日与周末、趋势；再对每组做控制其他全部变量后的检验。异方差/自相关时用稳健Wald：$W=(Rb-r)'[R\widehat{Var}(b)R']^{-1}(Rb-r)$，大样本参照 $\chi^2_q$。报告效应大小及置信区间，不仅p值。

### 5.3 标准化回归（Ch7 pp.25–37）

课件相关变换 $X_j^*=(X_j-\bar X_j)/(s_j\sqrt{n-1})$，Y亦同；$X^{*\prime}X^*=R_{XX}$。用常规z-score得到相同标准化斜率 $b_j^*=b_js_j/s_Y$。标准化系数可比较连续变量一个标准差的条件关联，但不等同于变量重要性或因果贡献。原单位系数为 $b_j=b_j^*s_Y/s_j$，截距由均值恢复。分类变量优先报告实际组间差异。

### 5.4 模型拟合和推断输出

$R_a^2=1-[SSE/(n-p)]/[SSTO/(n-1)]$；报告ANOVA表、系数表（b、SE、t、p、CI）、拟合优度、额外平方和及偏R²、标准化系数。对关键天气系数，比较M1–M5符号及幅度。预测新向量 $x_h$ 的均值SE为 $\sqrt{MSE\,x_h'(X'X)^{-1}x_h}$，个体预测额外加MSE；多元Scheffé均值同时区间临界值 $\sqrt{pF_{1-\alpha;p,n-p}}$，Bonferroni同前。

## 6. 均值模型精炼与变量选择（Ch8–9）

诊断的第一原则：先检查均值结构是否合理，再解释残差方差和相关性。先画第7节基础图、附加变量图，按诊断结果回到本节精炼；不是无条件加入所有项。

### 6.1 多项式与交互（Ch8）

气温中心化 $T_c=T-\bar T_{train}$，模型加入 $T_c^2$；比较一次、二次、必要时三次。多项式对参数仍线性。若二次系数为负，转折点 $T^*=\bar T_{train}-b_1/(2b_2)$；需要在有足够样本支持的区间内，报告两端斜率及区块Bootstrap转折点区间，不能仅凭二次项负值声称倒U型。

Temp×Hum：$E(Y|X)=\cdots+b_TT_c+b_HH_c+b_{TH}T_cH_c$，温度边际效应 $b_T+b_{TH}H_c$。Hour×Weekend允许工作日与周末24小时曲线不同，检验23个交互系数整体为0。Temp×Season用于比较季节斜率，若同时检验组截距及斜率，可构造一般线性限制检验（Ch8 p.45）。保留交互及高阶项对应主效应，遵循层级原则。

降雨和降雪可比较线性量与两部分编码：是否降雨及正降雨量斜率（可用log1p Rain）；不能把零降雨当缺失。太阳辐射与小时高度相关，评估加入后增益。周期替代模型用 $\sin(2\pi h/24),\cos(2\pi h/24)$ 与二阶谐波；类别模型更灵活，周期模型便于未见季节/时间外推。

### 6.2 变量缩减与选择（Ch9 pp.14–37）

固定必要时间控制项，针对8天气变量做256个子集；不将每个小时虚拟变量作为独立搜索对象。检查完全共线性，保持同样本、同响应尺度、满秩。记录每个候选模型及保留理由。

| 指标 | 公式/原则 |
|---|---|
| SSE、R² | 只比较同复杂度或展示拟合增量 |
| MSE、调整R² | SSE/(n−p)最小、调整R²最大 |
| Mallows Cp | SSE_p/MSE_full−n+2p；小且接近p较理想，经典同方差下解释 |
| AIC | n log(SSE/n)+2p（课件省略共同常数） |
| SBC/BIC | n log(SSE/n)+p log n |
| PRESS | Σ[e_i/(1−h_ii)]²，删除预测平方和，小为好 |
| R²pred | 1−PRESS/SSTO |

PRESS是留一法，不是未来时间验证；逐小时邻近信息会使它偏乐观。AIC/BIC跨响应变换需处理Jacobian，不直接拿logY模型与原Y模型的软件AIC比较。若误差结构不正确，Cp、经典AIC/BIC主要作初筛，最终按时间验证及适配的似然决定。

前进选择：从固定控制项开始，逐次加入改善最大者。后退：从全模型出发逐次删除。逐步：每次加入后再检查已入变量。可复现设定：BIC下降才接受、同分时优先少参数；另演示课程的F进入/剔除法（例如进入p<0.05、剔除p>0.10，非最终推断）。输出选择路径、变量组及指标，不把自动选择当因果识别。

```python
from itertools import combinations
base = f'{H} + {S} + HolidayFlag + Weekend'
full = smf.ols(f'Y ~ {base} + {W}', data=train).fit()
rows = []
for k in range(len(weather)+1):
    for subset in combinations(weather,k):
        form = 'Y ~ ' + ' + '.join([base,*subset])
        fit = smf.ols(form,data=train).fit()
        X = fit.model.exog
        if np.linalg.matrix_rank(X) < X.shape[1]: continue
        p = X.shape[1]; n = int(fit.nobs)
        h = fit.get_influence().hat_matrix_diag
        press = np.sum((fit.resid/(1-h))**2) if np.max(h)<1-1e-10 else np.inf
        rows.append(dict(formula=form,p=p,adjR2=fit.rsquared_adj,
                         Cp=fit.ssr/full.mse_resid-n+2*p,
                         AIC=fit.aic,BIC=fit.bic,PRESS=press))
subsets = pd.DataFrame(rows).sort_values('BIC')
```

## 7. 基础诊断与函数形式检验（Ch3、6、10）

每个基准及主要修正模型输出同一套残差诊断：残差对拟合值、对每个连续X、对未入选X、时间顺序残差、按小时/季节的箱线图、直方图、正态概率图、绝对/平方残差对拟合值及X。检查是否有曲率、遗漏周期、漏斗、偏态、异常簇。不能以残差和为0判断模型正确，这只是含截距OLS的代数性质。

### 7.1 附加变量图（Added-variable plot，Ch10 pp.4–8）

对Temp：先用其余变量回归Y得到残差 $r_Y$，再用其余变量回归Temp得到残差 $r_T$；画 $r_Y$ 对 $r_T$，拟合斜率恰为完整模型温度系数（Frisch–Waugh–Lovell）。用于观察控制其他变量后的关系、特殊点及边际贡献。与部分残差图 $e_i+b_jx_{ij}$ 对 $x_{ij}$ 不同；后者更适于观察曲率。对尚未加入的平方项也可做附加变量图。不能仅凭图判断因果。

```python
import matplotlib.pyplot as plt
from statsmodels.graphics.regressionplots import plot_partregress
plot_partregress('Y','Temp', ['Hum','Wind','Vis','Solar','Rain','Snow',
                             'C(Hour)','C(Season)','Weekend','HolidayFlag'],
                 data=train, obs_labels=False)
plt.savefig('outputs/figures/added_variable_temp.png',dpi=200)
```

### 7.2 纯误差与失拟 F 检验（Ch3 pp.45–51）

一元温度模型中按原始记录的相同温度值分组（不人为分箱制造重复）。c个不同水平，组内 $n_j$ 条。完整模型各温度水平有各自均值 $\mu_j$；受限模型为直线。

$$SSPE=\sum_j\sum_i(y_{ij}-\bar y_j)^2,\quad SSLF=SSE-SSPE.$$

$$F^*=\frac{SSLF/(c-2)}{SSPE/(n-c)}.$$

H0：各温度的均值都落在同一直线上；Ha：至少一个不满足。经典独立正态同方差且c>2、n>c时参照F(c−2,n−c)。多元推广必须按完整X向量真正重复分组，df=c−p；此数据通常缺乏足够重复，不强行实施。即使温度相同，其他天气、小时也可能不同，所谓纯误差包含未控制变量的影响；加上时间依赖，经典失拟F仅作课程演示。实际均值结构选择用稳健变量组检验与验证。

```python
s = slr['Temp']; g = train.groupby('Temp').Y
sspe = ((train.Y-g.transform('mean'))**2).sum()
c = g.ngroups; n = len(train)
if n>c>2 and sspe>0:
    F = ((s.ssr-sspe)/(c-2))/(sspe/(n-c))
    print(F,stats.f.sf(F,c-2,n-c))
```

### 7.3 RESET（拓展）

扩展原模型加入拟合值平方/立方，检验其系数共同为0。若拒绝说明可能函数形式有误，不指出具体漏项。先根据附加变量图、背景与残差周期选择候选项；使用时间稳健Wald或区块方法确认。

## 8. 多重共线性诊断（Ch7 pp.38–48；Ch10 pp.35–40）

**何时做**：拟合每个多元候选模型后，尤其加入多项式、交互或季节后。完全共线性意味着参数不唯一；近似共线性使参数方差增大但不必导致预测差或OLS偏差。

1. 检查X秩、奇异值、相关矩阵；Temp、Dew、Hum重点观察。单对相关不足以排除多变量共线性。
2. 以第j列为响应，对其余列（含截距）回归，得 $R_j^2$，$VIF_j=1/(1-R_j^2)$；标准化相关矩阵的逆对角等于VIF。$Var(b_j)=\sigma^2VIF_j/S_{jj}$。
3. 课件不仅看最大VIF（>10警示），还看平均VIF：标准化参数平方误差期望和相对于无共线性情况的膨胀倍数。5作为额外预警线，不是检验临界值。分类变量组可用GVIF及 $GVIF^{1/(2df)}$（拓展）。
4. 拓展条件指数：标准化X相关矩阵特征值 $\lambda_k$，$CI_k=\sqrt{\lambda_{max}/\lambda_k}$；>30为经验警示，结合方差分解比例定位变量群。

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
X=m.model.exog; names=m.model.exog_names
vif=pd.DataFrame({'term':names,'VIF':[variance_inflation_factor(X,j) for j in range(X.shape[1])]})
vif=vif[vif.term!='Intercept'].sort_values('VIF',ascending=False)
```

**修正**：先处理虚拟变量陷阱及常数列；比较保留Temp/Hum与保留Dew的合理替代模型，不默认删除；中心化平方项及交互主项；有必要保留高度相关变量时做岭回归（第13节）。结果表展示删除前后每项VIF、最大/平均VIF、b、SE、偏R²、测试误差。不能只看VIF下降，遗漏关键变量可能导致偏差。

## 9. 异常值与强影响点（Ch10 pp.9–34）

Y异常是残差大，X异常是杠杆大，影响点是删除后估计明显变化，三者不是同义词。经典模型下：

| 指标 | 计算 | 参考筛查 |
|---|---|---|
| 杠杆 | $h_{ii}=x_i'(X'X)^{-1}x_i$，平均p/n | >2p/n |
| 内部学生化 | $r_i=e_i/\sqrt{MSE(1-h_{ii})}$ | abs>2或3 |
| 删除残差 | $d_i=e_i/(1-h_{ii})$ | PRESS组成 |
| 外部学生化 | $t_i=e_i/\sqrt{MSE_{(i)}(1-h_{ii})}$ | 经典t(n−p−1) |
| DFFITS | $t_i\sqrt{h_{ii}/(1-h_{ii})}$ | 大样本abs>2√(p/n) |
| Cook距离 | $r_i^2 h_{ii}/[p(1-h_{ii})]$ | 排名、F(p,n−p)参考位置；4/n辅助 |
| DFBETAS | $(b_j-b_{j(i)})/\sqrt{MSE_{(i)}c_{jj}}$ | 大样本abs>2/√n |

删除MSE公式 $MSE_{(i)}=[SSE-e_i^2/(1-h_{ii})]/(n-p-1)$。课件的正式异常值检验：对最大绝对外部学生化残差应用Bonferroni，阈值 $t_{1-\alpha/(2n),n-p-1}$；时间相关及异方差存在时只能参考。新样本杠杆 $h_{new}=x_{new}'(X'X)^{-1}x_{new}$，超过训练杠杆范围警示隐藏外推（Ch10 p.24）。

大样本避免对每行重新拟合，使用解析删除公式：

```python
X=m.model.exog; e=np.asarray(m.resid); n,p=X.shape
C=np.linalg.pinv(X.T@X)
h=np.einsum('ij,jk,ik->i',X,C,X)
valid=(1-h)>1e-10
s2del=np.full(n,np.nan)
s2del[valid]=(m.ssr-e[valid]**2/(1-h[valid]))/(n-p-1)
tdel=e/np.sqrt(s2del*(1-h))
D=(e**2/m.mse_resid)*h/(p*(1-h)**2)
dffits=tdel*np.sqrt(h/(1-h))
delta=(X@C)* (e/(1-h))[:,None]
dfbetas=delta/np.sqrt(s2del[:,None]*np.diag(C)[None,:])
```

高杠杆近1的样本单独记录，删除后可能失秩。输出影响图（学生化残差vs杠杆，Cook大小）、指标索引图、排名前20的日期/小时/天气/运营状态及判定原因。核实错误才从主样本删除；真实极端天气保留。做全样本vs排除被标记点的敏感性、按天/周整块删除的敏感性；Huber稳健回归为额外方法，不能保证解决高杠杆或自相关。

## 10. 异方差：诊断、检验与修正（Ch3 pp.39–44、52–64；Ch11 pp.4–23）

定义 $Var(\epsilon_i|X)=\sigma_i^2$；条件均值正确时OLS仍可无偏，但经典SE失效且通常不再有效。先用残差图定位，曲率或遗漏周期先修均值。报告方差随拟合值十分位变化的实际大小，而非只看显著性。

### 10.1 Brown–Forsythe 检验（课件重点）

按Temp或拟合值预先划分高低两组（中位数分组，保证组大小），组内残差中位数 $\tilde e_j$，$d_{ij}=|e_{ij}-\tilde e_j|$。H0：两组误差方差相等（以绝对偏差均值为代理）。合并方差 $s_d^2=[\sum(d_{i1}-\bar d_1)^2+\sum(d_{i2}-\bar d_2)^2]/(n_1+n_2-2)$，统计量 $t_{BF}=(\bar d_1-\bar d_2)/(s_d\sqrt{1/n_1+1/n_2})$，近似t(n−2)。`scipy.stats.levene(group1,group2,center='median')` 两组情况下对应F=t²。稳健于非正态，不代表稳健于时间依赖。可扩展到小时或季节组；多个分组检验需校正。

### 10.2 原始 Breusch–Pagan 与 Koenker 版本

课件：$\log\sigma_i^2=\gamma_0+z_i'\gamma$，H0: $\gamma=0$。OLS残差平方对Z（含截距）辅助回归，得 $SSR^*$；

$$LM_{BP}=\frac{SSR^*/2}{(SSE/n)^2}\overset{a}{\sim}\chi^2_q.$$

依赖独立正态误差等条件。Koenker学生化版本 $LM=nR_{aux}^2$，对非正态更稳健，但仍需独立性等条件。q为辅助回归有效非截距列数。必须区分两个公式，不能将默认软件版本误称为原始BP。

### 10.3 拓展检验

White：残差平方对原X、平方及两两交叉项，$nR^2$参照卡方（有效秩−1）；小时虚拟变量多时完整展开冗余严重，先做精简天气组或拟合值平方辅助回归（后者不是完整White）。GQ：按疑似方差驱动变量排序，去中部，分别拟合后比较两组MSE之比，要求组内设计满秩且独立正态；不适合作为主证据。Spearman：绝对残差与X的秩相关，探索单调方差变化。

```python
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
z=sm.add_constant(train.loc[m.model.data.row_labels,['Temp','Hum','Rain','Solar']])
print(het_breuschpagan(m.resid,z,robust=False)) # 原BP
print(het_breuschpagan(m.resid,z,robust=True))  # Koenker
print(het_white(m.resid,z))
low=m.fittedvalues<=m.fittedvalues.median()
print(stats.levene(m.resid[low],m.resid[~low],center='median'))
```

常规检验p值标为经典参考。如果时间依赖明显，采用真实时间HAC辅助回归Wald或适当区块重采样校准（见第11、15节），不直接以经典p值定论。

### 10.4 修正A：变换（Ch3）

若曲率但方差稳定，优先变换X（如Rain的log1p或平方项）；若均值与方差联动，比较Y平方根、log(Y+1)、Box–Cox。Yeo–Johnson为拓展。Box–Cox课程算法：令 $G=(\prod y_i)^{1/n}$（用log均值求），当lambda非零 $W_i=(y_i^\lambda-1)/(\lambda G^{\lambda-1})$，lambda=0时 $W_i=G\log y_i$。对每个lambda在相同设计矩阵上回归W，最小化SSE（等价正态回归轮廓似然最大化）。Y有零时预先使用Y+1并报告。不能直接用只看Y边际分布的 `stats.boxcox` 最优lambda代替含X回归的轮廓似然。

```python
from scipy.special import boxcox
X=m.model.exog; y=np.asarray(m.model.endog)+1
G=np.exp(np.log(y).mean())
vals=[]
for lam in np.linspace(-2,2,81):
    w=boxcox(y,lam)/G**(lam-1)
    vals.append((lam,sm.OLS(w,X).fit().ssr))
lam_best=min(vals,key=lambda a:a[1])[0]
```

变换后重新检查均值、方差、正态与自相关。log模型解释在log(Y+1)尺度；原尺度预测用训练期Duan smearing $\exp(\hat\eta)\overline{\exp(e)}-1$，异方差时需条件smearing；不直接认为指数反变换是条件均值。Box–Cox逆变换注意定义域，采用模拟或适合的偏差修正。原尺度统一评价。

### 10.5 修正B：WLS/FGLS（课件核心）

已知 $\Omega=diag(\sigma_i^2)$，$w_i=1/\sigma_i^2$，$b_W=(X'WX)^{-1}X'WY$。若只知相对权重 $w_i=k/\sigma_i^2$，共同倍数不影响系数；估计协方差 $MSE_W(X'WX)^{-1}$，$MSE_W=\sum w_ie_i^2/(n-p)$。真实权重已知时精确协方差为 $(X'WX)^{-1}$。

未知方差：课件给出两条辅助回归路径（pp.14–19）。

- 方差函数：$e_i^2=z_i'\gamma+v_i$，得拟合 $\hat v_i$，$\hat w_i=1/\hat v_i$。
- 标准差函数：$|e_i|=z_i'\gamma+v_i$，得拟合 $\hat s_i$，$\hat w_i=1/\hat s_i^2$。绝对残差受极端值影响较小，且正态时 $E|\epsilon|=\sigma\sqrt{2/\pi}$，比例常数不影响相对权重。

备选：真正重复或近重复观测组内样本方差，但本案例其他天气和时段不相同，分组近似须明确说明。可采用分组方差（时段/拟合值区间）作为敏感性方案，不把组内所有差异视为纯误差。

根据图形选Z：Temp、Hum、拟合值、Hour、Season，必要时二次项。不能用 $1/e_i^2$：单点平方噪声大、接近零时权重爆炸；残差方差也受杠杆影响。辅助回归是估计条件方差，不保证消除异方差。线性辅助拟合可能为负，先记录，再考虑正值方差模型（log-link Gamma GLM或log残差平方模型）。

```python
work=train.loc[m.model.data.row_labels].copy()
work['e2']=np.asarray(m.resid)**2
work['abs_e']=np.abs(np.asarray(m.resid))
work['mu']=np.asarray(m.fittedvalues)
aux='mu + Temp + Hum + C(Hour)'
varfit=smf.ols('e2 ~ '+aux,data=work).fit()
sdfit=smf.ols('abs_e ~ '+aux,data=work).fit()
print('invalid variance',sum(varfit.fittedvalues<=0))
print('invalid sd',sum(sdfit.fittedvalues<=0))
# 正值替代：Gamma log-link拟合残差平方的条件均值
work['e2_pos']=work.e2.clip(lower=1e-6)
vpos=smf.glm('e2_pos ~ '+aux,data=work,
             family=sm.families.Gamma(sm.families.links.Log())).fit()
w=1/vpos.fittedvalues
lo,hi=w.quantile([.01,.99]); w=w.clip(lo,hi); w=w/w.mean()
wls=smf.wls(formulas['M4'],data=work,weights=w).fit()
white_resid=np.sqrt(w)*wls.resid
```

Gamma方案、1%截尾是额外数值选择，报告敏感性；课程两个线性函数在拟合值均正时分别实际估计并比较。迭代FGLS：在原尺度用WLS残差重新估计方差函数，更新权重，直到相对系数变化<1e−6且权重稳定或50轮上限；记录收敛失败。重新诊断白化残差 $e_i^*=\sqrt{w_i}e_i$，而非要求原残差同方差。估计权重的SE是近似的，考虑稳健协方差或重新估计权重的区块Bootstrap。

### 10.6 修正C：稳健标准误（拓展）

HC3 $\widehat V=(X'X)^{-1}X'diag(e_i^2/(1-h_{ii})^2)X(X'X)^{-1}$；不改变OLS系数及预测、不消除异方差，也不处理时间相关。对同时存在自相关的情况使用第11节HAC。比较普通、HC3、HAC及WLS的系数与SE，明确哪些只是推断修正。

## 11. 自相关：课程三种修正及预测（Ch12 pp.5–31）

误差AR(1)：$\epsilon_t=\rho\epsilon_{t-1}+u_t$，$|\rho|<1$，u为白噪声，$Var(\epsilon_t)=\sigma_u^2/(1-\rho^2)$，$Cov(\epsilon_t,\epsilon_s)=\rho^{|t-s|}\sigma_u^2/(1-\rho^2)$。遗漏时间因素是可能原因之一；先修均值中的小时、周末交互及趋势。

### 11.1 时间索引与诊断

保留 raw 的完整日历索引，将运营时段拟合残差合并回原时间轴，非运营残差为NaN，而非0。经典等间隔DW/BG/ACF在连续运营区间做；同时在全运营样本用真实时距计算配对残差相关（报告每阶有效对数），或使用能处理缺失观测的状态空间方法。绝不能对active直接shift(24)称为24小时前。

DW $d=\sum_{t=2}^n(e_t-e_{t-1})^2/\sum e_t^2\approx2(1-r_1)$。课程正自相关检验：H0:rho=0、Ha:rho>0；d<dL拒绝，d>dU不拒绝，dL≤d≤dU不确定；负相关使用4−d。查与样本数及预测变量数对应临界值，查不到则报告d并用额外检验，不随意用1.5–2.5替代正式检验。有滞后Y时传统DW不适用。

拓展BG：辅助回归 $e_t=X_t'\alpha+\sum_{j=1}^q\rho_je_{t-j}+v_t$，H0全部rho_j=0，LM=n_eff R²。使用连续有效窗口。ACF/PACF绘制至168小时；Ljung–Box $Q=n(n+2)\sum_{k=1}^m r_k^2/(n-k)$，报告1、6、24、48、168阶及适当自由度（拟合ARMA后调整）。时间相关时异方差可能影响这些检验的参考分布，必要时使用稳健检验。

```python
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
work=train.copy()
work['segment']=work.Datetime.diff().ne(pd.Timedelta(hours=1)).cumsum()
seg=max((g for _,g in work.groupby('segment')),key=len)
ms=smf.ols(formulas['M4'],data=seg).fit() # 注意区间内可能缺少季节类别导致失秩
print(durbin_watson(ms.resid))
# 检验前删掉区间内恒定因素及冗余列，确保满秩；此处仅示意
# acorr_breusch_godfrey(ms,nlags=24)
# acorr_ljungbox(ms.resid,lags=[6,24,48,168],return_df=True)
```

选择连续区间时以长度而不是显著性为标准；全样本模型与局部重拟合的结果不是同一对象，须分开报告。

### 11.2 Cochrane–Orcutt（课程 pp.20–21）

1. 原模型OLS得残差；在真正相邻时点上无截距回归 $e_t=\rho e_{t-1}+v_t$，$\hat\rho=\sum e_te_{t-1}/\sum e_{t-1}^2$。
2. 变换 $y_t^*=y_t-\hat\rho y_{t-1}$，$x_t^*=x_t-\hat\rho x_{t-1}$；截距列也变为1−rho（若拟合普通截距则需除以1−rho恢复原截距）。丢弃每个连续区段首个观测。
3. 对变换数据OLS；课程在变换残差上重新DW检验判断是否继续。实践同时记录rho与系数收敛、白化残差ACF，原尺度残差更新rho；若多轮仍有24阶峰值，AR(1)结构不足。

### 11.3 Hildreth–Lu（课程 p.22）

在rho∈(−1,1)网格搜索，例如−0.95到0.95每0.01，使用同一组相邻时点，逐个进行广义差分与OLS，选择使变换SSE最小的rho，再细化搜索。不能通过改变有效样本数获得更小SSE。输出rho—SSE曲线、最优rho与Cochrane–Orcutt比较，并重新DW/ACF。该搜索是课程的条件平方和方法，不等同完整AR(1)极大似然。

```python
X=m.model.exog; y=np.asarray(m.model.endog)
t=train.loc[m.model.data.row_labels,'Trend'].to_numpy()
idx=np.flatnonzero(np.diff(t)==1)+1
assert len(idx)>X.shape[1]
def co_fit(rho):
    return sm.OLS(y[idx]-rho*y[idx-1],X[idx]-rho*X[idx-1]).fit()
grid=np.linspace(-.98,.98,197)
rho_hl=min(grid,key=lambda r:co_fit(r).ssr)
rho=0.; b=np.asarray(m.params)
for _ in range(50):
    e=y-X@b
    newrho=np.clip(e[idx]@e[idx-1]/(e[idx-1]@e[idx-1]),-.99,.99)
    fit=co_fit(newrho); newb=fit.params
    if abs(newrho-rho)<1e-6 and np.linalg.norm(newb-b)/(1+np.linalg.norm(b))<1e-6:
        rho,b=newrho,newb; break
    rho,b=newrho,newb
# 对白化残差按实际连续区段做诊断
```

### 11.4 一阶差分（课程 pp.23–25）

当rho接近1、SSE曲线在1附近较平坦或存在随机游走误差时，可比较 $\Delta Y_t=\Delta X_t'\beta+u_t$。rho=1时原截距被差掉，不能由差分回归直接识别；课件利用原样本均值恢复截距是一种额外水平定位，不是差分模型识别出的参数。只使用真实相邻小时，区分水平关系和变化关系；误差非单位根时过度差分可能产生负自相关。对天气/日历数据不默认差分。

### 11.5 Prais–Winsten、真实时距GLS及联合FGLS（拓展）

平稳AR(1)可保留首个观测，首行变换为 $\sqrt{1-\rho^2}(y_1,x_1)$（创新方差尺度）。正常运营数据有时间缺口，使用真实间隔 $d_i=t_i-t_{i-1}$，相关矩阵 $R_{ij}=\rho^{|t_i-t_j|}$。

异方差和自相关同时存在时：$\Omega=DRD$，$D=diag(\sigma_i)$；先用方差函数估计sigma，再以标准化残差估计rho，然后GLS，必要时迭代更新。不能简单把WLS与GLSAR的软件结果相乘。对于标准化残差的平稳AR(1)，可直接递推白化，不必构造8760×8760矩阵：先将y、X除以sigma；首行保留，后续 $(z_i-\rho^{d_i}z_{i-1})/\sqrt{1-\rho^{2d_i}}$。正负rho均要求整数小时间隔。

```python
def whiten(y,X,t,sigma,rho):
    assert abs(rho)<1 and np.all(sigma>0)
    d=np.diff(t).astype(int); assert np.all(d>0)
    a=rho**d; den=np.sqrt(1-a*a)
    z=y/sigma; Z=X/sigma[:,None]
    yw=np.r_[z[0],(z[1:]-a*z[:-1])/den]
    Xw=np.vstack([Z[0],(Z[1:]-a[:,None]*Z[:-1])/den[:,None]])
    return yw,Xw
# sigma需来自当前训练数据的方差函数；rho可由标准化残差条件似然估计
# yw,Xw=whiten(y,X,t,sigma,rho); joint=sm.OLS(yw,Xw).fit()
```

rho估计建议最大化标准化残差的真实时距AR(1)条件似然，包含 $\log(1-\rho^{2d_i})$ 项；不能把不同间距直接当成一阶。迭代后检查白化残差图、ACF和方差；如仍有日周期，考虑AR误差更高阶或SARIMAX（拓展），根据验证结果决定。

### 11.6 HAC标准误（拓展）

$g_t=x_te_t$，Newey–West sandwich中间矩阵 $S=\sum g_tg_t'+\sum_{l=1}^L(1-l/(L+1))\sum_t(g_tg_{t-l}'+g_{t-l}g_t')$。在完整真实时间轴上，非运营时点没有进入估计方程，令其score为0（不是令其残差为0）；这样滞后对应实际小时。比较L=24、48、168，报告带宽敏感性。该方法需要适当弱依赖等条件，不改变回归系数。

```python
def calendar_hac(fit, hours, L):
    X=np.asarray(fit.model.exog); e=np.asarray(fit.resid)
    t=np.asarray(hours,dtype=int); assert np.all(np.diff(t)>0)
    g=np.zeros((t[-1]-t[0]+1,X.shape[1])); g[t-t[0]]=X*e[:,None]
    S=g.T@g
    for l in range(1,min(L,len(g)-1)+1):
        A=g[l:].T@g[:-l]; S+=(1-l/(L+1))*(A+A.T)
    B=np.linalg.pinv(X.T@X)
    return B@S@B
V=calendar_hac(m,t,24)
se=np.sqrt(np.diag(V)); zval=np.asarray(m.params)/se
pval=2*stats.norm.sf(abs(zval))
```

该代码为OLS大样本HAC，无小样本修正；WLS需相应加权score与bread，不能直接套用。

### 11.7 自相关修正后的预测（Ch12 pp.26–31）

广义差分是估计方法，不表示原尺度误差不再相关。给定最后已观测时点n，残差 $e_n=y_n-x_n'b$，则 $E(\epsilon_{n+s}|\mathcal F_n)=\rho^s\epsilon_n$，所以

$$F_{n+s}=x_{n+s}'b+\hat\rho^s e_n.$$

若已知参数，创新导致预测误差方差 $\sigma_u^2\sum_{j=0}^{s-1}\rho^{2j}$；另需考虑参数估计不确定性。异方差AR模型的修正项为 $\hat\sigma_{n+s}\rho^s e_n/\hat\sigma_n$。滚动一步预测可以使用已观测上一小时Y；固定起点24小时预测不得使用未来真实Y更新残差。非运营缺口按真实时间s计算。报告两种任务各自误差及区间覆盖率。

## 12. 正态性与最终再诊断（Ch3 pp.35–38、54；Ch6）

课程正态概率相关检验：将残差从小到大排序，与正态期望顺序统计量（近似 $z_i=\Phi^{-1}((i-0.375)/(n+0.25))$）计算相关r；r越接近1越支持正态。正式临界值应按课件/适用表或模拟获取，不使用普通Pearson零相关p值。对回归残差可在固定X正态模型下模拟Y、重新OLS、计算r，取下尾经验p；在异方差/相关结构下需按修正模型模拟。Jarque–Bera（拓展）$JB=n[S^2+(K-3)^2/4]/6$，独立条件下渐近卡方2；Shapiro–Wilk大样本p值谨慎。

课程建议方差稳定变换优先，再观察正态性。大样本轻微非正态不必强行追求p>0.05；关注尾部预测、稳健SE、Bootstrap覆盖。最终诊断依据不同模型的适当残差：OLS原残差，WLS加权残差，GLS白化残差，GLM Pearson/deviance残差。不能对变换后的残差随意调用不匹配的经典检验。每次修改都重跑共线性、函数形式、影响点、方差、时间相关、正态/分布检查。

## 13. 岭回归及共线性修正比较（Ch11 pp.24–35）

课件基于相关变换 $X^{*\prime}X^*=R$，岭估计 $b_R^*=(R+cI)^{-1}X^{*\prime}Y^*$，c≥0，不惩罚截距。偏差 $-c(R+cI)^{-1}\beta^*$，协方差 $\sigma_*^2(R+cI)^{-1}R(R+cI)^{-1}$，MSE=方差+偏差平方。岭方差膨胀诊断采用上述协方差中去掉sigma²后的对角，不能把普通OLS VIF当岭参数函数。

课程选c：画岭迹图及岭VIF随c的变化，选系数趋稳且VIF不再过大的较小c；拓展以时间验证RMSE选c，两者并列。注意若用StandardScaler的Z（方差按n）且直接sklearn Ridge，alpha的数值尺度与课件c不同；应明确转换或直接用相关变换。

```python
# 课程岭迹，例：只展示数值天气设计；正式模型可加入时间虚拟变量
A=train[weather].to_numpy(float); yy=train.Y.to_numpy(float)
mu=A.mean(0); sd=A.std(0,ddof=1); sy=yy.std(ddof=1)
Z=(A-mu)/sd/np.sqrt(len(A)-1); Y=(yy-yy.mean())/sy/np.sqrt(len(A)-1)
R=Z.T@Z; rhs=Z.T@Y; I=np.eye(R.shape[0])
trace=[]
for c in np.r_[0,np.geomspace(1e-5,10,100)]:
    B=np.linalg.pinv(R+c*I)
    trace.append((c,B@rhs,np.diag(B@R@B.T)))
```

比较全变量OLS、删冗余OLS、岭：标准化/原尺度系数、系数稳定性、岭迹、样本外误差。可选PCR（气象变量PCA、保留控制项，按时间验证选主成分数）、Lasso、Elastic Net；它们不属于课件核心，且普通OLS p值不能直接套用到正则化参数。

## 14. 真正非线性回归（Ch13）

多项式是对参数线性；本节建立对参数非线性的温度响应，例如 $f(T;\theta)=b_0+A\exp[-(T-\mu)^2/(2s^2)]$，s>0，A≥0；也可把时间控制项线性加入f。此函数是针对单车情景提出的候选形式，不是课件示例的复刻。若散点不支持峰形，不强行采用。

NLS最小化 $S(\theta)=\sum(y_i-f_i)^2$。根据Ch13的直接搜索、Taylor线性化与数值优化思想，记录初值、迭代、停止条件。Jacobian $J_{ij}=\partial f_i/\partial\theta_j$；高斯–牛顿更新 $\Delta=(J'J)^{-1}J'(Y-f)$，$\theta^{new}=\theta+\Delta$；LM使用阻尼项，避免J近奇异。实际使用QR/SVD或信赖域方法，进行多初值检查。

```python
from scipy.optimize import least_squares
T=train.Temp.to_numpy(); Y=train.Y.to_numpy()
def fn(theta):
    b,A,mu,s=theta
    return b+A*np.exp(-.5*((T-mu)/s)**2)
fits=[least_squares(lambda th:Y-fn(th),[100,900,mu,10],
                   bounds=([0,0,T.min(),.1],[np.inf,np.inf,T.max(),100]))
      for mu in np.quantile(T,[.25,.5,.75])]
fit=min(fits,key=lambda a:a.cost)
```

输出收敛标志、SSE轨迹（若优化器支持记录）、参数、Jacobian条件数、残差图及预测。经典近似协方差 $MSE(J'J)^{-1}$，近似t区间只在局部线性化及误差条件适当时可靠；参数边界或时间依赖使用适合的Bootstrap。嵌套非线性模型可用额外平方和近似F，非嵌套峰形与二次模型用验证比较。神经网络是Ch13可选拓展，仅作预测基准（训练内调参、早停），不替代回归推断。

## 15. Bootstrap（Ch11 pp.36–44）

课程fixed-X残差抽样：均值函数正确、固定X、误差同方差独立时，有放回抽取中心化残差，构造 $Y_i^*=\hat Y_i+e_i^*$，重新估计。random-X成对抽样：有放回抽整行(X,Y)，适用于随机X及异方差等情况，但普通成对抽样仍要求观测独立。两种均建议做小规模课程演示，不能将逐小时IID区间作为最终推断。

B次参数估计 $b_j^{*(b)}$，Bootstrap SE为样本标准差。**课程反射（basic）区间**：若qL、qU为Bootstrap 2.5%/97.5%分位数，区间 $[2b_j-q_U,2b_j-q_L]$；不同于百分位区间 $[q_L,q_U]$。报告两种，课程建议反射区间至少约500次，本研究建议1000–2000次并固定随机种子。

时间拓展：在完整日历上抽连续24、48、168小时区块，保留运营标记、区块内真实时距；拟合静态OLS时可成对抽区块再仅保留运营行；若重新估计AR模型，区块边界不得假装连续，需重置创新过程或采用模型残差区块/参数Bootstrap。若明显非平稳或季节趋势，考虑按季节分层或基于拟合创新重采样，说明条件。

```python
rng=np.random.default_rng(20261209)
B=1000; L=168
# 在连续完整训练期小时轴上抽区块；此例只估计静态OLS系数
calendar=raw.loc[raw.Datetime<'2018-10-01'].reset_index(drop=True)
# 对已有设计矩阵按真实时间映射，固定类别编码
pos={int(h):i for i,h in enumerate(t)}
boot=[]
for _ in range(B):
    starts=rng.integers(0,len(calendar)-L+1,size=int(np.ceil(len(calendar)/L)))
    ids=np.concatenate([np.arange(s,s+L) for s in starts])[:len(calendar)]
    keep=[pos[int(h)] for h in calendar.iloc[ids].Trend if int(h) in pos]
    A=X[keep]; Yb=y[keep]
    if np.linalg.matrix_rank(A)<A.shape[1]: continue
    boot.append(np.linalg.lstsq(A,Yb,rcond=None)[0])
boot=np.asarray(boot)
qlo,qhi=np.quantile(boot,[.025,.975],axis=0)
b=np.asarray(m.params)
print('valid replicates:',len(boot),'SE:',boot.std(0,ddof=1))
print('basic CI:',np.c_[2*b-qhi,2*b-qlo])
```

代码中的X、y、t必须取第11节同一基准OLS的设计矩阵、响应与小时索引，而非第13/14节覆盖的临时变量。正式模块中使用独立命名/函数参数。报告失败次数；对选模/FGLS/岭可明确区分固定模型条件区间与每次重做整个流程的区间。

## 16. GLM与计数回归（Ch14 II pp.43–53）

Y为计数；Poisson是合理候选但高计数及过度离散需要实证检验。GLM三要素：随机成分（指数族）、系统成分 $\eta=X'\beta$、连接函数 $g(\mu)=\eta$。高斯identity与Poisson log、Binomial logit不同。Poisson $Y_i\sim Pois(\mu_i)$，$\mu_i=\exp(x_i'\beta)$，条件方差=均值。等长小时无需offset；若实际暴露时长不同且已知，可加log exposure。

$$\ell(\beta)=\sum_i[y_ix_i'\beta-\exp(x_i'\beta)-\log(y_i!)]$$

MLE可用IRLS，工作响应 $z=\eta+(y-\mu)/\mu$，权重mu。注意这里IRLS是GLM似然优化，与估计OLS异方差的FGLS不是同一方法。个别系数Wald z，组检验似然比 $G^2=2(\ell_F-\ell_R)=DEV_R-DEV_F$，在正确独立似然下渐近卡方q；时间依赖时采用稳健Wald或适配方法。无交互时IRR=exp(b_j)，变化百分比=100[exp(b_j)−1]%。

Deviance $D=2\sum[y_i\log(y_i/\hat\mu_i)-(y_i-\hat\mu_i)]$，0log0=0；deviance残差为带符号的单项deviance平方根；Pearson残差 $(y_i-\hat\mu_i)/\sqrt{\hat\mu_i}$。绘制索引、拟合值残差图、半正态模拟包络（课件p.49），检查离散度 $\hat\phi=\sum r_{P,i}^2/(n-p)$、残差周期与高影响点。

```python
pois=smf.glm(formulas['M4'],data=train,family=sm.families.Poisson()).fit()
print(pois.pearson_chi2/pois.df_resid,pois.deviance)
# 拓展：NB2离散回归估计alpha，而非GLM默认固定alpha
nb=smf.negativebinomial(formulas['M4'],data=train).fit(disp=False,maxiter=200)
```

过度离散若明显，先检查均值遗漏，再比较准Poisson（调整方差推断）与负二项NB2 $Var(Y|X)=\mu+\alpha\mu^2$（拓展）。负二项仍可能有时间相关，检查收敛、alpha及残差；不能机械认为计数模型解决一切。Poisson/NB预测均值非负，使用对应分布或模拟构造区间并检验覆盖率。若需预测0的概率，Poisson为exp(−mu)，仅适用于正常运营条件。

## 17. Logistic与其他分类模型（Ch14 I、II；可选，单独研究问题）

不为了覆盖课程而把主要计数Y随意二值化。若有明确车辆调度预警目标，可定义高需求事件 $Z=1(Y>c)$，阈值来自运营容量或训练分位数（如75%），冻结后应用测试集。建立简单与多元logistic $\pi=\exp(X'\beta)/(1+\exp(X'\beta))$，二项对数似然 $\sum[z_i\log\pi_i+(1-z_i)\log(1-\pi_i)]$；MLE/IRLS，Wald、LR组检验、OR=exp(b)、均值概率区间（logit尺度反变换）。

拟合优度：课程的Pearson/deviance拟合优度及Hosmer–Lemeshow分组检验（根据数据是否有重复协变量组判断适用），校准曲线、Brier score；单个二元观测的普通残差不是正态，使用Pearson、deviance、杠杆、影响诊断（Ch14 II pp.3–约20）。ROC-AUC、PR-AUC、灵敏度、特异度、阈值与混淆矩阵为拓展。阈值在验证集确定，测试集不调。时间相关下经典拟合优度p值谨慎。多分类名义logit与有序比例优势模型仅在有明确低/中/高运营类别时选做；有序模型检验平行斜率假设。分类评价不与计数RMSE混排名。

## 18. 模型验证与比较（Ch9 pp.38–46）

课程三条验证路径：新独立数据、与理论/已有实证/模拟比较、留出数据。当前仅有一年数据，不能宣称外部验证已完成。课程p.46明确按时间划分且考虑周期平衡。

### 18.1 可复现时间验证

主测试2018-10-01至11-30；训练截至09-30。训练内扩展窗口（例如分别以2018-06-01、07-01、08-01、09-01为验证月起点，各使用之前全部数据）。逐折检查季节水平；若秋季未见，含季节哑变量模型不能正常估计秋季效应，使用预设的月周期sin/cos替代版本作为可预测模型或将该折列为不适用。所有候选在相同可用折比较，不能对缺失类别模型有利地只挑容易的折。补充分季节连续周留出、两端设置缓冲期，仅评价插值泛化，不称为未来预测。最终模型冻结后可用全数据重估解释系数，但先报告冻结测试结果。

### 18.2 评价目标与基准

条件预测（使用同一时刻已知气象与日历）与滚动一步/固定起点24步预测分开评价。朴素基准：上一小时、昨日同小时、上周同小时，必须是预测时可得的真实历史Y；在完整时间轴构造，缺失历史时预定回退策略（如训练同类时段均值）。不能对不同模型使用不同测试样本而不说明。非运营实际租赁预测另报告完整时间轴结果。

$$MAE=n^{-1}\sum|y-\hat y|,\quad RMSE=\sqrt{n^{-1}\sum(y-\hat y)^2},\quad R^2_{test}=1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y_{test})^2}.$$

WAPE=Σ|误差|/ΣY；相对L2=||误差||₂/||Y||₂。分母0时标NA；MAPE不适用零值。报告负预测比例，若截断到0同时报告未截断和截断结果。区间评价：95%覆盖率、平均宽度、按小时/雨天/季节分组覆盖。对模型误差差异可在同一测试时间轴做区块Bootstrap；不必只按单个RMSE排序。

### 18.3 模型体系与比较表

| ID | 模型 | 主要作用 |
|---|---|---|
| S1–S8 | 一元OLS | 单因素关联、诊断教学 |
| M1–M5 | 分层OLS | 额外平方和、时间控制 |
| M6 | 精炼OLS（非线性项、交互、冗余处理） | 正确均值与稳定系数 |
| M6-HC3/HAC | 同一OLS稳健推断 | 不改变预测 |
| M7 | log/Box–Cox回归 | 方差/函数修正 |
| M8a/b | 方差/标准差辅助WLS | 课件异方差修正 |
| M9a/b/c | Cochrane–Orcutt/Hildreth–Lu/差分（有条件） | 自相关修正对比 |
| M10 | 真实时距联合FGLS | 方差及相关联合建模 |
| M11 | Ridge | 共线性 |
| M12 | NLS | 非线性参数估计 |
| M13/14 | Poisson/NB | 计数及过度离散 |
| 扩展 | PCR/Lasso/Huber/NN | 条件允许时比较 |

最终解释模型以均值合理、系数稳定、推断适当为准；预测模型以独立时序验证及误差/区间表现为准，二者可以不同。选择前制定优先规则：先满足数据适用与可解释性，再考虑误差；差异很小时优先简单模型。不存在“所有检验p>0.05”才可用的硬性标准。

## 19. 检验与修正的决策总表

| 问题 | 必做诊断 | 若有证据 | 修正后检查 |
|---|---|---|---|
| 均值不合理 | 散点、残差图、附加变量、失拟F（有重复才正式）、变量组检验 | 多项式、交互、时间因素、X变换 | 残差曲率、稳健组检验、验证 |
| 共线性 | 秩、相关、最大与平均VIF | 合理删冗余、中心化、岭 | VIF、系数稳定、预测 |
| 影响点 | 学生化删除残差、杠杆、Cook、DFFITS、DFBETAS | 核实、保留真实值、敏感性 | 系数、区间、误差变化 |
| 异方差 | BF、原BP、Koenker、残差方差图 | 变换、WLS、HC3（推断） | 加权残差、方差函数、稳健SE |
| 自相关 | DW、时间图、ACF；BG/LB拓展 | 补均值、CO/HL、差分有条件、HAC | 白化残差与预测创新 |
| 两者并存 | 方差和真实时距相关诊断 | 联合FGLS、HAC | 白化方差和相关同时检查 |
| 非正态 | 正态概率相关、QQ、JB拓展 | 先稳方差、合理变换、Bootstrap | QQ及区间覆盖 |
| 过度离散 | Poisson Pearson/deviance | 修均值、NB/准Poisson | 离散度、残差、验证 |

每项检验记录：模型ID、数据范围、n、统计量、df、原假设、参考分布、p值、适用条件、效应大小、结论、下一步、复检结果。对不适用的检验记录NA及原因，而非人为创造条件。

## 20. 实验工程目录及交付物

```text
SeoulBikeRegression/
  data/raw/SeoulBikeData.csv
  data/processed/
  src/
    01_prepare.py
    02_eda.py
    03_simple_regression.py
    04_multiple_regression.py
    05_mean_specification.py
    06_collinearity.py
    07_influence.py
    08_heteroskedasticity.py
    09_autocorrelation.py
    10_fgls.py
    11_normality.py
    12_selection.py
    13_ridge.py
    14_nls.py
    15_bootstrap.py
    16_glm.py
    17_validation.py
  outputs/figures/
  outputs/tables/
  outputs/models/
  outputs/logs/
  report/
  pyproject.toml
  uv.lock
  README.md
```

脚本编号是组织方式而非一次性线性执行；06–12诊断与选择需反复调用。建立共享 `diagnose(model, timestamps, model_type)` 和 `fit_fold(train, validation, config)` 接口；所有模型配置及随机种子保存，禁止跨折复用已在全样本拟合的变换器。代码片段为实施骨架，各节变量应模块化，不是逐段复制即可无修改运行的单一脚本。

必须输出：

- T01 数据审计与样本筛选；T02 描述性统计；T03 一元回归系数及ANOVA；T04 多元分层结果；T05 额外平方和及偏R²；T06 变量选择路径及Cp/PRESS；T07 VIF前后；T08 影响点名单；T09 异方差检验；T10 方差函数与权重摘要；T11 DW/BG/LB与rho；T12 修正前后残差诊断；T13 普通/HC3/HAC/Bootstrap区间；T14 岭参数；T15 GLM离散度及系数；T16 时序验证误差；T17 最终预测区间覆盖；T18 模型决策日志。
- F01 时间曲线；F02 分布与分类箱图；F03 相关热图；F04 一元回归及置信带；F05 附加变量图；F06 非线性与交互效应；F07 残差诊断面板；F08 影响图；F09 VIF对比；F10 Box–Cox轮廓；F11 方差函数/权重图；F12 ACF/PACF修正前后；F13 rho—SSE曲线；F14 岭迹及岭VIF；F15 Bootstrap分布；F16 测试期实际预测与误差图；F17 区间覆盖；F18 计数模型残差图。

## 21. 最终报告结构与执行验收

1. 绪论：问题与观察性研究边界。
2. 数据与探索：数据来源、变量、运营状态、时间特征。
3. 一元回归：参数估计、t/F、ANOVA、区间、失拟及初步诊断。
4. 多元建模：矩阵估计、变量组、偏决定系数、标准化、分类/交互。
5. 诊断：均值、共线性、影响点、异方差、自相关、正态。
6. 修正：变换、方差/标准差函数WLS、CO/HL/差分条件、联合FGLS及稳健推断。
7. 模型选择与拓展：Cp/PRESS、岭、NLS、Poisson/NB；可选Logistic。
8. 验证与稳健性：时间留出、区块Bootstrap、预测区间、模型对比。
9. 结论：主要变量的条件关联、最佳解释和预测模型、限制与运营建议。

### 验收清单

- [ ] 读取CSV、核对8760条及运营记录实际数量；输出审计日志。
- [ ] 冻结时间划分、核心变量组和预设检验。
- [ ] 手工OLS、ANOVA、软件结果一致；完成同时区间。
- [ ] 完成八个一元模型、气温失拟演示、五层多元模型。
- [ ] 完成附加变量图、偏决定系数、多项式及交互组检验。
- [ ] 计算最大/平均VIF、影响点指标及Bonferroni筛查。
- [ ] 区分原BP与Koenker，完成BF和图形诊断。
- [ ] 实际估计两种课程WLS辅助函数，比较正值方案，白化残差再检验。
- [ ] 保留真实时间间距；完成DW、CO、HL及多步预测，说明差分适用性。
- [ ] 如有必要联合FGLS，报告收敛与残差结构。
- [ ] 完成Box–Cox回归轮廓及正态相关检验。
- [ ] 输出Cp/PRESS及变量选择路径；岭迹和岭VIF。
- [ ] 完成反射Bootstrap区间及时间区块敏感性。
- [ ] NLS和Poisson拓展与各自诊断；分类仅有明确目的时实施。
- [ ] 时间测试集冻结且所有预处理仅使用训练；统一原尺度评价。
- [ ] 最终模型重新诊断，注明仍存在问题及推断边界，不虚构结果。

## 22. 来源、限制与实施说明

课程来源：用户上传的15份 Jinhui Xu, *Applied Regression Analysis and GLMs*, Jinan University 讲义，Ch1–14（Ch14分两份）；具体对应章节与页码见第0节及正文。数据来源：UCI Seoul Bike Sharing Demand（https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand）。本文对讲义方法做了面向案例的组织与改写；额外时间依赖稳健方法和Python工程实现属于本方案拓展，而非声称出现在课件中。

本次仅使用课程PDF与前一版研究设计，未下载运行CSV、未验证任何回归系数、显著性或模型优劣；示例代码尚未在真实数据上端到端运行。所选测试期、阈值、带宽、权重截尾、模型候选及软件为预设建议，实施时记录实际选择和敏感性，不以检验结果倒推预设。课件中经典检验往往基于独立正态同方差条件，本数据的逐小时依赖和单年度范围是重要限制。研究目标不是证明每项假设一定违反或保证全部修正成功，而是用可复核的证据建立、修正和评价模型。
