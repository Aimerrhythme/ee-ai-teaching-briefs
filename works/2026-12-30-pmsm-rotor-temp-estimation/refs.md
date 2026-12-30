# 参考资料（2026-12-30 永磁同步电机转子温度软测量）

核验日期：2026-12-30。

1. 公开数据集：Paderborn University, LEA (Wilhelm Kirchgässner). *Electric Motor Temperature*. Kaggle，CC BY-SA 4.0。本次使用第 3 版中的 `measures_v2.csv`，该 CSV 文件的 SHA256 为 `78f3d150f0f2ad9c5dc7ff24dd12c00d386ad530f48c1589ad24fcd88867d3ad`。https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
2. 近期论文：Niks Kordjukovs, Danilo Pietro Pau. *Scheduled Foster Networks for Sensorless Magnet Temperature Estimation in PMSM Drives*. *Symmetry*, 2026, 18(12), 2063，2026-12-07 发表。DOI: [10.3390/sym18122063](https://doi.org/10.3390/sym18122063)。https://www.mdpi.com/2073-8994/18/12/2063
3. 预印本：Xinyuan Liao, Shaowei Chen, Shuai Zhao. *Parallelizable Complex Neural Dynamics Models for PMSM Temperature Estimation with Hardware Acceleration*. arXiv:2511.16093，2025-11-20。https://arxiv.org/abs/2511.16093
4. 开源项目：W. Kirchgässner 等. *Thermal Neural Networks: Lumped-Parameter Thermal Modeling With State-Space Machine Learning*. GitHub，MIT 许可。最近提交 `531f2275adcbb9ad562dd59cb1c8043630ae0e11`（2026-10-25）。https://github.com/wkirgsn/thermal-nn ；论文预印本 https://arxiv.org/abs/2103.16323
5. 开源项目：upb-lea. *deep-pmsm*. GitHub，MIT 许可。核验提交 `1f6acc0c690bd3f3c9e645eee5b4577ce612dd2a`。https://github.com/upb-lea/deep-pmsm
6. 数据集对应论文：W. Kirchgässner, O. Wallscheid, J. Böcker. *Estimating Electric Motor Temperatures With Deep Residual Machine Learning*. *IEEE Transactions on Power Electronics*, 2021, 36(7), 7480–7488。DOI: [10.1109/TPEL.2020.3045596](https://doi.org/10.1109/TPEL.2020.3045596)
7. 延伸阅读：Wilhelm Kirchgässner, Oliver Wallscheid, Joachim Böcker. *Data-Driven Permanent Magnet Temperature Estimation in Synchronous Motors With Supervised Machine Learning: A Benchmark*. *IEEE Transactions on Energy Conversion*, 2021。DOI: [10.1109/TEC.2021.3052546](https://doi.org/10.1109/TEC.2021.3052546)；预印本 https://arxiv.org/abs/2001.06246

## 数据与图像许可

两张图由上述公开数据集绘制，仅展示温度曲线、模型估计结果和误差统计。衍生图按 CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/）共享。
