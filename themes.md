# 主题队列

状态：`todo` → `doing` → `done`（完成时在 INDEX 留链接）。

格式：`- [status] slug | 中文标题 | 关键词`

## 种子主题（来自电气×AI 毕设方向池，仅作教辅选题参考）

- [done] pid-nn-motor-speed | 基于 PID 优化与神经网络的电机调速控制系统 | PID, 神经网络, 电机调速
- [done] pv-lstm-short-term | 面向配网消纳的光伏系统仿真及 LSTM 短期功率预测 | 光伏, LSTM, 配网消纳
- [done] wind-rf-abnormal | 基于随机森林的风电机组出力工况识别与异常预警 | 风电, 随机森林, 异常预警
- [done] park-load-clustering | 基于聚类的工业园区典型用电负荷模式识别 | 聚类, 负荷模式, 工业园区
- [done] dc-microgrid-voltage-ml | 基于仿真数据与机器学习的直流微网电压波动抑制 | 直流微网, 电压波动, 机器学习
- [done] renewables-load-partition | 基于聚类分析的新能源配网负荷特性分区仿真 | 聚类, 新能源配网, 负荷特性
- [done] lstm-voltage-sag | 基于 LSTM 时序模型的配电网电压暂降故障预测 | LSTM, 电压暂降, 故障预测
- [done] rf-pv-inverter-fault | 基于随机森林的光伏逆变器故障诊断仿真 | 随机森林, 光伏逆变器, 故障诊断

## 自定义主题

（在下方追加；Routine 优先取本文件中第一条 `todo`。补货条目可附课堂角度与参考链接。）

- [done] cnn-bilstm-residential-load | 居民侧日前负荷 BiLSTM / CNN-BiLSTM 对比 | BiLSTM, 居民负荷, 短期预测
  - 课堂角度：用公开居民侧聚合负荷做「昨日→次日」滚动预测，对比朴素日翻日、LSTM、BiLSTM、CNN-BiLSTM 的 RMSE，适合专科讲清双向时序与卷积特征提取各自带来什么。
  - 参考：https://arxiv.org/abs/2302.05033 · https://github.com/Varat7v2/STLF-BiLSTM-CNNBiLSTM

- [done] cnn-rf-battery-soh | 锂电健康状态 CNN+随机森林估算 | SOH, CNN, 随机森林, 储能
  - 课堂角度：从部分充放电曲线入手，先用 CNN 抽特征再用随机森林回归容量衰减，接储能/电动汽车导论里的「健康状态」概念，不要求搭完整电池电化学模型。
  - 参考：https://arxiv.org/abs/2010.10452

- [done] seq2point-nilm | 非侵入式负荷分解 seq2point CNN 入门 | NILM, CNN, 负荷分解
  - 课堂角度：只给总表功率，用滑动窗口 CNN 估计单台电器功率（seq2point），可选用 REDD/UK-DALE 公开数据做电器开关识别演示，贴近智能用电与需求侧管理。
  - 参考：https://arxiv.org/abs/1612.09106 · https://github.com/redefik/ConvNILM

- [done] cnn-pf-surrogate-5bus | 五母线潮流 CNN 代理模型课堂实验 | CNN, 潮流, 代理模型
  - 课堂角度：把蒙特卡洛潮流结果当标签，训练一维 CNN 近似电压/支路潮流，对照 pandapower 精确潮流，让学生体会「物理仿真 vs 数据代理」的速度与误差权衡。
  - 参考：https://github.com/enliten/IEEE-course_AI-for-Power-Energy-Systems

- [done] cnn-voltage-quality | 电压质量扰动时序 CNN 分类 | 电能质量, CNN, 暂降 swell
  - 课堂角度：把暂降、暂升、中断、谐波等波形做成多类分类任务，强调特征窗长与噪声鲁棒性，可与继电保护/电能质量实验课联动。
  - 参考：https://arxiv.org/abs/1904.00228

- [done] microgrid-inverter-switch-ml | 微网逆变器开关故障与异常 ML 检测 | 微网, 逆变器, 故障定位, KNN
  - 课堂角度：在含光伏与储能的逆变器主导微网里区分内部开关故障与虚假数据注入类异常，用 KNN 等分类器做开关定位，扩展已有「光伏逆变器故障」选题到系统级场景。
  - 参考：https://arxiv.org/abs/2411.08761

- [done] ml-fault-class-loc | 配网短路故障分类与定位 ML 对比 | 继电保护, 故障分类, 故障定位, 时序窗口
  - 课堂角度：用电磁暂态合成的短窗电压/电流，对比决策树、随机森林与浅层神经网络在故障类型与区段定位上的准确率与推理时延，把「保护定值」和「数据驱动」放在同一节课里对照。
  - 参考：https://arxiv.org/abs/2510.00831

- [done] xgb-dga-transformer | 油浸式变压器 DGA + XGBoost 诊断 | DGA, 变压器, XGBoost, 油色谱
  - 课堂角度：先讲 IEC 三比值编码的局限，再用公开 DGA 样本训练 XGBoost，对照特征重要度与气体产气机理，适合专科「变压器运维」实验把传统经验规则接到可复现的 ML 流水线。
  - 参考：https://arxiv.org/abs/2110.11467

- [done] iforest-pmu-anomaly | PMU 同步相量 Isolation Forest 异常检测 | PMU, 异常检测, Isolation Forest, 广域监测
  - 课堂角度：在合成或公开 PMU 流上注入毛刺/丢包/频率偏移，用 Isolation Forest 做无监督告警，并与重构类方法做 F1 对比，强调「先检出再解释」的课堂节奏。
  - 参考：https://arxiv.org/abs/2509.25612

- [done] pinn-swing-smib | 单机无穷大摇摆方程 PINN 入门 | PINN, 摇摆方程, 暂态稳定, 物理信息
  - 课堂角度：同一 MLP 结构分别做纯数据拟合与带配点残差的 PINN，观察稀疏样本下功角/转速轨迹，让学生体会「把微分方程写进损失函数」相对黑箱拟合的增益。
  - 参考：https://arxiv.org/abs/1911.03737 · https://arxiv.org/abs/2608.02599 · https://github.com/enliten/IEEE-course_AI-for-Power-Energy-Systems

- [done] drl-bess-dispatch | 分时电价下储能 DQN 调度沙盒 | 储能, DQN, 强化学习, 分时电价
  - 课堂角度：用 24 小时负荷与峰谷电价搭一个充/放/待机三动作玩具环境，跑浅层 DQN 并画累计电费曲线，只要求讲清状态—动作—奖励，不要求上真实微网控制器。
  - 参考：https://arxiv.org/abs/2608.02599 · https://github.com/enliten/IEEE-course_AI-for-Power-Energy-Systems

- [done] lstm-ev-charge-forecast | 电动汽车充电站负荷 LSTM 预测 | 充电站, LSTM, 负荷预测, 交通电气化
  - 课堂角度：把校园或公开充电桩功率按 15 min 聚合，对比日翻日基线与 LSTM 的日前误差，串起「交通侧不确定性 → 配电侧峰荷」的教学故事线。
  - 参考：https://arxiv.org/abs/2510.16719 · https://arxiv.org/abs/2512.17257

- [done] gnn-grid-state-estimation | 配电网状态估计 GNN 入门 | GNN, 状态估计, 图结构, 量测
  - 课堂角度：把母线当节点、线路当边，用少量量测加伪量测训练图神经网络估计电压幅值/相角，与加权最小二乘结果对照，帮学生理解「电网拓扑本身就是一张图」。
  - 参考：https://arxiv.org/abs/2201.04056 · https://arxiv.org/abs/2207.11465

- [done] cnn-electricity-theft | 智能电表窃电检测 CNN 课堂案例 | 窃电检测, CNN, 智能电表, 不平衡分类
  - 课堂角度：把用户日用电序列按周折成二维矩阵用 CNN 分类，重点讲正负样本极不平衡时为何看 AUC/召回而不是准确率，贴合用电检查与营销稽查岗位。
  - 参考：https://arxiv.org/abs/2102.06039 · https://github.com/henryRDlab/ElectricityTheftDetection

- [done] yolo-insulator-defect | 无人机巡检绝缘子缺陷 YOLO 检测 | 绝缘子, YOLO, 目标检测, 输电巡检
  - 课堂角度：用公开无人机绝缘子图像跑现成 YOLO 检测缺陷（掉串/破损），讲清标注框、mAP 与漏检代价，连接输电线路运维与智能巡检实训。
  - 参考：https://arxiv.org/abs/2502.07179 · https://arxiv.org/abs/2410.11727 · https://github.com/InsulatorData/InsulatorDataSet

- [done] cnn-pv-el-defect | 光伏组件 EL 图像缺陷 CNN 分类 | 光伏, 电致发光, CNN, 缺陷识别
  - 课堂角度：用公开 EL 电池片图像做「正常/缺陷」分类，从隐裂、断栅的物理成因讲到卷积特征，适合光伏运维与新能源专业的图像类入门实验。
  - 参考：https://arxiv.org/abs/2402.17611 · https://github.com/zae-bayern/elpv-dataset

- [done] epf-day-ahead-lear-dnn | 日前电价预测 LEAR 与 DNN 对比 | 电价预测, 电力市场, LEAR, DNN
  - 课堂角度：借开源基准数据对比朴素基线、带 LASSO 的线性自回归（LEAR）与 DNN 的日前电价误差，顺带讲电力现货市场「日前出清」概念，专升本可延伸到储能套利。
  - 参考：https://arxiv.org/abs/2008.08004 · https://github.com/jeslago/epftoolbox

- [done] wind-power-curve-cleaning | 风机功率曲线异常点识别与清洗 | 风电, 功率曲线, 异常数据, 数据清洗
  - 课堂角度：在风速—功率散点上识别限电、停机与传感器异常点，对比分箱统计法与基于图像/聚类的清洗方法，强调「先洗数据再建模」对风电预测的影响。
  - 参考：https://arxiv.org/abs/2307.08539 · https://arxiv.org/abs/2210.12104

## 2026-11-27 补货

- [done] informer-ett-oiltemp | 变压器油温长序列预测：Informer 与 LSTM 对比 | Transformer 模型, Informer, 油温预测, ETT
  - 课堂角度：用公开 ETT（电力变压器油温与负荷）数据做「过去 96 点 → 未来 24/96 点」预测，对比 LSTM 与 Informer 的误差和训练耗时，顺带讲清「注意力机制」与变压器热老化运维的关系（两个"变压器"别混）。
  - 参考：https://arxiv.org/abs/2012.07436 · https://github.com/zhouhaoyi/ETDataset

- [done] lstm-battery-soc | 锂电池 SOC 估计：LSTM 与库仑计数对比 | SOC, LSTM, 锂电池, 储能
  - 课堂角度：用公开 LG 18650HG2 工况数据（电压、电流、温度），先做安时积分基线，再训练 LSTM 直接回归 SOC，观察初值误差与电流传感器偏置下两者谁更稳，对接电动汽车/储能 BMS 课程。
  - 参考：https://doi.org/10.1109/TIE.2017.2787586 · https://data.mendeley.com/datasets/b5mj79w5w9/2

- [done] cnn1d-cwru-bearing | 电机轴承故障 1D-CNN 分类入门 | 轴承故障, 1D-CNN, 振动, CWRU
  - 课堂角度：在 CWRU 振动数据上对比「包络谱手工特征 + 随机森林」与「原始波形 1D-CNN」两条路线，讲清端到端学习省了什么、又丢了哪些可解释性，适合电机与拖动、设备点检实训。
  - 参考：https://engineering.case.edu/bearingdatacenter

- [done] quantile-pv-probabilistic | 光伏出力概率预测：分位数回归与预测区间 | 概率预测, 分位数回归, 光伏, Pinball Loss
  - 课堂角度：在点预测之外用分位数回归（线性/梯度提升）给出 10%–90% 预测区间，用 Pinball Loss 和区间覆盖率评估，帮助学生理解调度为什么需要"不确定性"而不只是一条曲线。
  - 参考：https://doi.org/10.1016/j.ijforecast.2016.02.001

- [done] vsb-pd-line-fault | 架空线局部放电信号检测（VSB 数据） | 局部放电, 架空线, 特征工程, LightGBM
  - 课堂角度：用 VSB 公开的三相架空线高频电压信号，先做去噪与峰值统计特征，再训练树模型判断是否存在局放，强调 MCC 等不平衡指标，连接高电压技术与绝缘在线监测。
  - 参考：https://www.kaggle.com/c/vsb-power-line-fault-detection

- [done] grid2op-rl-intro | 电网运行强化学习入门：Grid2Op 拓扑操作 | 强化学习, Grid2Op, 线路过载, 调度
  - 课堂角度：在 Grid2Op 小算例里让智能体通过切换线路/母线拓扑缓解过载，先跑"什么都不做"与贪心基线再看 RL 能否撑更久，帮学生直观感受调度员的"N-1 与操作"决策。
  - 参考：https://github.com/rte-france/Grid2Op

- [done] sindy-dc-motor | 直流电机动态方程的数据驱动辨识（SINDy） | 系统辨识, SINDy, 直流电机, 稀疏回归
  - 课堂角度：用仿真得到的电枢电流、转速数据，让 SINDy 从候选函数库里"找回"电机微分方程，再与教材参数对照，展示机器学习也能输出可读的物理模型，而不只是黑箱。
  - 参考：https://arxiv.org/abs/2111.08481 · https://github.com/dynamicslab/pysindy

- [done] tcn-load-forecast | 短期负荷预测：TCN 与 LSTM 对比 | 时间卷积网络, TCN, 负荷预测, 因果卷积
  - 课堂角度：用一周小时级负荷数据，对比因果膨胀卷积（TCN）与 LSTM 的精度和训练速度，借"感受野"概念讲清卷积也能做时序预测，适合在学完 LSTM 后做延伸。
  - 参考：https://arxiv.org/abs/1803.01271 · https://github.com/locuslab/TCN

- [done] shap-xgb-load-explain | 负荷预测模型可解释性：XGBoost + SHAP | 可解释AI, SHAP, XGBoost, 特征重要性
  - 课堂角度：先用温度、小时、星期等特征训练 XGBoost 负荷模型，再用 SHAP 图解释"为什么这一时刻负荷高"，让学生把模型结论和用电常识（空调、峰谷）对上号。
  - 参考：https://arxiv.org/abs/1705.07874 · https://github.com/shap/shap

- [done] bo-pid-tuning | 贝叶斯优化自动整定 PID 参数 | 贝叶斯优化, 高斯过程, PID, 控制
  - 课堂角度：以二阶电机速度环为对象，把 ITAE/超调量作为目标函数，用贝叶斯优化少量试验就找到较优 Kp/Ki/Kd，与 Z-N 经验整定对比，引出"把调参当黑箱优化"的思路。
  - 参考：https://arxiv.org/abs/1807.02811 · https://github.com/bayesian-optimization/BayesianOptimization

- [done] ashrae-building-energy-gbm | 建筑电表能耗预测：梯度提升树实战 | 建筑能耗, LightGBM, 天气特征, Kaggle
  - 课堂角度：借 ASHRAE Great Energy Predictor III 的电表+天气数据，练习特征合并、对数变换和梯度提升树建模，贴近楼宇节能与需求响应的实际场景。
  - 参考：https://www.kaggle.com/c/ashrae-energy-prediction

- [done] gpr-pv-uncertainty | 光伏功率高斯过程回归与置信区间 | 高斯过程回归, 光伏, 不确定性, 核函数
  - 课堂角度：用辐照度、温度预测光伏功率，高斯过程回归直接给出均值和 95% 置信带，直观说明"预测不只是一个数"，与分位数回归主题形成对照。
  - 参考：https://gaussianprocess.org/gpml/ · https://scikit-learn.org/stable/modules/gaussian_process.html

- [done] pvlib-hybrid-pv-ml | 物理模型 + 机器学习的光伏出力混合预测 | pvlib, 混合建模, 残差学习, 光伏
  - 课堂角度：先用 pvlib 计算晴空/理论出力作物理基线，再让机器学习只学习"实测减理论"的残差，对比纯数据模型，体现物理知识对小样本建模的帮助。
  - 参考：https://github.com/pvlib/pvlib-python · https://pvlib-python.readthedocs.io/en/stable/user_guide/modeling_topics/clearsky.html

## 2026-12-11 补货

- [done] mcsa-brb-induction | 感应电机断条故障：定子电流特征分析（MCSA） | MCSA, 断条故障, 感应电机, 频谱
  - 课堂角度：用 LIAS 公开的 1.1 kW 感应电机健康/1 根/2 根断条定子电流数据，先画电流频谱找 (1±2s)f 边频分量，再用边频幅值等特征训练浅层分类器，与已有的振动轴承故障主题对照，说明"只测电流也能做电机状态监测"。
  - 参考：https://github.com/lias-laboratory/mcsa-dc · https://doi.org/10.3390/s22239494

- [done] tsa-39bus-ml-classification | 暂态稳定评估：39 节点仿真特征 + 机器学习分类 | 暂态稳定, 39 节点, 分类, 功角
  - 课堂角度：用公开的 IEEE 39 节点 9360 组机电暂态仿真特征表，训练决策树/随机森林判断故障后系统稳定或不稳定，对照时域仿真的功角曲线，帮专升本学生把"暂态稳定判据"和"数据驱动快速判别"联系起来。
  - 参考：https://zenodo.org/records/7350829

- [done] arc-fault-iaed-detection | 低压串联电弧故障检测：电流波形分类 | 电弧故障, AFDD, 电流波形, 电气安全
  - 课堂角度：用 IAED 公开的家用电器电压/电流波形及燃弧时段标注，切出正常与燃弧片段，比较时频统计特征加分类器的检出效果，引出电弧故障保护电器（AFDD）与电气火灾预防。
  - 参考：https://github.com/inteverdata/IAED · https://ieee-dataport.org/documents/intever-public-database-arcing-event-detection-iaed

- [done] steel-load-type-classification | 工业企业负荷类型分类：轻载/中载/最大负荷 | 工业负荷, 分类, 功率因数, 无功
  - 课堂角度：用 UCI 韩国小型钢厂 15 min 用电数据（有功、无功、功率因数、时段），训练分类器判别轻载/中载/最大负荷，顺带复习功率因数与无功的含义，贴近工业企业用电管理与需求侧响应。
  - 参考：https://archive.ics.uci.edu/dataset/851/steel%2Bindustry%2Benergy%2Bconsumption

- [done] care-wind-scada-anomaly | 风电机组 SCADA 早期故障检测：正常行为模型与异常评分 | SCADA, 异常检测, 预测性维护, 自编码器
  - 课堂角度：用 CARE to Compare 公开的 3 个风场 36 台机组 SCADA 数据，只用正常运行段训练"正常行为模型"（如自编码器），用重构误差提前发现故障，并用 CARE 评分同时看检出率与误报，连接风电运维的预测性维护。
  - 参考：https://arxiv.org/abs/2404.10320 · https://zenodo.org/records/15846963 · https://github.com/aefdi/EnergyFaultDetector

- [done] pv-dust-image-classification | 光伏组件表面积灰图像分类与清洗决策 | 光伏, 积灰, 图像分类, 运维
  - 课堂角度：用公开光伏板图像区分清洁与积灰，讲清图像分类的准确率/召回如何转成"要不要清洗"的运维决策；与已有 EL 隐裂分类主题区分：一个看表面污秽，一个看内部缺陷。
  - 参考：https://www.kaggle.com/datasets/safwanshamsir99/solar-photovoltaics-panell-for-dust-dectection
## 2026-12-18 补货

- [done] pv-ir-thermal-fault | 光伏组件红外热成像故障分类：热斑、二极管与遮挡识别 | 光伏, 红外热成像, 热斑, 图像分类
  - 课堂角度：用 Raptor Maps 公开的 2 万张光伏红外图像（含热斑、旁路二极管故障、阴影、开路等 12 类），演示无人机巡检热图的轻量 CNN 多分类；与已有的 EL 隐裂和可见光积灰主题对照，帮学生分清不同检测手段适合查什么故障。
  - 参考：https://github.com/RaptorMaps/InfraredSolarModules · https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf

- [done] pmsm-rotor-temp-estimation | 永磁同步电机转子温度软测量：时序回归入门 | PMSM, 永磁同步电机, 温度预测, 软测量
  - 课堂角度：转子高速旋转很难直接贴传感器测温，用帕德博恩大学公开台架数据，以定子电流、电压、转速与冷却液温度为输入，用线性回归/简单时序网络估计永磁体与定子绕组温度，帮学生理解电机热管理里的「虚拟传感器（软测量）」思路。
  - 参考：https://github.com/upb-lea/deep-pmsm

- [done] magnet-core-loss-ml | 电力电子磁芯损耗建模：非正弦 PWM 激励下的神经网络代理 | 电力电子, 磁芯损耗, PWM, Steinmetz
  - 课堂角度：开关电源里的电感与高频变压器常工作在三角波/梯形波等非正弦激励下，经典 Steinmetz 公式误差变大；借普林斯顿 MagNet 公开磁芯实测数据，对比公式估算与小型神经网络预测，把《电力电子技术》里的磁性元件损耗讲活。
  - 参考：https://github.com/PrincetonUniversity/magnet · https://mag-net.princeton.edu/

- [done] citylearn-demand-response | 社区建筑微网需求响应：CityLearn 削峰填谷入门 | 需求响应, 削峰填谷, 社区微网, 强化学习
  - 课堂角度：用开源 CityLearn 仿真环境把光伏、储能与多栋建筑的冷热电负荷放在同一社区里，先跑基于规则的峰谷充放电基线，再对比强化学习策略在降峰谷差与降电费上的效果，适合专升本讲清「需求侧响应」的工程目标。
  - 参考：https://github.com/citylearn-project/CityLearn · https://www.citylearn.net/

- [todo] battery-rul-early-cycle | 锂电池循环寿命早期预测：前 100 周充放电特征工程 | 锂电池, RUL, 特征工程, 弹性网
  - 课堂角度：不靠复杂深度网络，用 MIT-Stanford 公开快充老化数据，只取前 100 次循环中放电电压—容量曲线差值 ΔQ(V) 的方差等物理特征，配 Ridge/ElasticNet 线性模型预测电池总循环寿命，向学生展示「懂电气物理的特征工程」为何能以简胜繁。
  - 参考：https://doi.org/10.1038/s41560-019-0356-8 · https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation

- [todo] lv-smart-meter-phase-id | 低压配电网户变相位辨识：基于智能电表电压时序的聚类 | 低压配网, 相位辨识, 智能电表, 聚类
  - 课堂角度：现场低压台区常出现单相用户 A/B/C 相接错或档案不准，导致三相不平衡；利用同一相用户电压波动高度相关的物理规律，对智能电表电压曲线算相关性并做聚类，让学生看到无监督学习如何解决配电运维的真实痛点。
  - 参考：https://github.com/AlexanderHoogsteyn/PhaseIdentification · https://arxiv.org/abs/2204.06372

## 2027-01-01 补货

- [todo] sdwpf-wind-gru | 风电场超短期功率预测：SDWPF 真实风机数据与 GRU 基线 | 风电, 功率预测, GRU, 时空数据
  - 课堂角度：用百度 KDD Cup 2022 公开的 134 台风机 SCADA 数据（风速、风向、温度、桨距角、有功功率），先讲异常/缺测值如何处理，再用官方 GRU 基线做未来 48 小时出力预测，对照单机与全场聚合预测的误差差异，让学生体会风电预测的工程难点。
  - 参考：https://arxiv.org/abs/2208.04360 · https://github.com/PaddlePaddle/PaddleSpatial/tree/main/apps/wpf_baseline_gru

- [todo] uci-grid-stability-classification | 分散式智能电网稳定性判别：四节点星形电网的分类入门 | 电网稳定, 需求响应, 分类, 决策树
  - 课堂角度：用 UCI 公开的「电网稳定性仿真数据」（1 个发电节点 + 3 个用户节点的反应时间 τ、功率 p、价格弹性 g），先用逻辑回归/决策树判断稳定与否，再看特征重要性，把「用户响应越慢越容易失稳」的物理直觉讲出来，非常适合专科第一堂 ML 分类课。
  - 参考：https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data

- [todo] gefcom-load-temperature-mlr | 负荷—温度多元线性回归：GEFCom 经典「Vanilla 基准」复现 | 负荷预测, 多元线性回归, 温度, 基准模型
  - 课堂角度：以 GEFCom2014 负荷赛道为背景，只用温度的多项式项、小时、星期与月份交互项构建多元线性回归，复现负荷预测领域公认的「Vanilla 基准」，再和 LSTM 等深度模型对比，教学生先立可解释的基线再谈深度学习。
  - 参考：https://doi.org/10.1016/j.ijforecast.2016.02.001

- [todo] opf-ml-surrogate-intro | 最优潮流机器学习代理模型入门：用数据「学会」经济调度 | 最优潮流, 代理模型, 神经网络, 电力系统分析
  - 课堂角度：从《电力系统分析》里的经济调度和潮流约束出发，用 pandapower 在 IEEE 小系统批量求解 OPF 生成样本，训练回归模型直接从负荷预测发电机出力，并检查越限率；再介绍 DeepMind 的大规模 OPFData 数据集，说明代理模型为何能把计算时间压到毫秒级。与实验工具 `dcopf-surrogate-dataset` 配套。
  - 参考：https://arxiv.org/abs/2406.07234 · https://github.com/e2nIEE/pandapower

- [todo] eis-battery-soh-gpr | 用电化学阻抗谱预测锂电池健康状态：高斯过程回归 | 锂电池, EIS, SOH, 高斯过程回归
  - 课堂角度：以 Nature Communications 2020 年的公开研究为例，把不同频率下的阻抗实部/虚部作为特征，用高斯过程回归估计电池剩余容量并给出不确定度区间，把《电路》中的阻抗概念接到电池管理系统；与实验工具 `eis-nyquist-ecm-fit` 配套。
  - 参考：https://doi.org/10.1038/s41467-020-15235-7

- [todo] opsd-net-load-ramp-forecast | 高比例新能源下的净负荷「鸭子曲线」与傍晚爬坡预测 | 净负荷, 鸭子曲线, 爬坡, 负荷预测
  - 课堂角度：用 Open Power System Data 的欧洲各国负荷与风光出力时序，算出「负荷减风光」的净负荷，观察春季午间低谷与傍晚陡坡，并用梯度提升树预测傍晚最大爬坡量，讲清新能源消纳对火电/储能调峰提出的新要求；与实验工具 `opsd-duck-curve-ramp` 配套。
  - 参考：https://github.com/Open-Power-System-Data/time_series
