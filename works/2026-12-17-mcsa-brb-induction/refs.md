# 参考与链接（2026-12-17 mcsa-brb-induction）

1. Silva P. H. O. *Do Time-Series Foundation Models Generalize Across Load? A Leakage-Safe Current-Signature Benchmark for Broken-Rotor-Bar Diagnosis*. arXiv:2611.39203, 2026-11-29（初步结果，作者注明部分实验仍在进行）。https://arxiv.org/abs/2611.39203
2. LIAS 实验室（法国普瓦捷大学）MCSA-DC 公开数据：1.1 kW 感应电机 健康 / 1 根 / 2 根断条，三相电流、电压、转速，CC BY 4.0。https://github.com/lias-laboratory/mcsa-dc  
   引用要求的论文：Boushaba A., Cauet S., Chamroo A., Etien E., Rambault L. *Comparative Study between Physics-Informed CNN and PCA in Induction Motor Broken Bars MCSA Detection*. Sensors, 2022, 22(23): 9494. https://doi.org/10.3390/s22239494
3. Treml A. E., Flauzino R. A., Suetake M., Maciejewski N. A. R. *Experimental database for detecting and diagnosing rotor broken bar in a three-phase induction motor*. IEEE DataPort, 2020. https://doi.org/10.21227/fmnm-bn95 （文献 1 使用的数据集：1 hp、34 条转子导条、0–4 根断条、8 个负载、各 10 次重复）
4. 经典综述：Thomson W. T., Fenger M. *Current Signature Analysis to Detect Induction Motor Faults*. IEEE Industry Applications Magazine, 2001, 7(4): 26–34. https://doi.org/10.1109/2943.930988
5. 本仓相关：[2026-12-02 电机轴承故障 1D-CNN 分类入门（CWRU 振动）](../2026-12-02-cnn1d-cwru-bearing/README.md) · [2026-12-08 直流电机动态方程的数据驱动辨识（SINDy）](../2026-12-08-sindy-dc-motor/README.md)

> 演示数据：全部由 `mcsa_brb_demo.py` 按教学设定合成（参数仿 LIAS 试验台铭牌），未向本仓库提交任何外部数据文件。
