# 参考与链接（2026-12-21 arc-fault-iaed-detection）

1. IAED 数据集：Gan Zhou, Meng Fu, Zhi Li, Huiyun Tian, Bei Zhang, Yanjun Feng, Chengwei Huang. *Intever Public Database for Arcing Event Detection (IAED)*. IEEE DataPort, 2021-01-16, DOI 10.21227/j9eg-mz75, CC BY。https://ieee-dataport.org/documents/intever-public-database-arcing-event-detection-iaed  
   GitHub 镜像（39 个分卷，约 406 MB）：https://github.com/inteverdata/IAED  
   本演示使用其中 `10000_recorder/single-load`（10 kHz）6 种单一家用电器记录。
2. 配套论文：Zhou G., Huang L., Li Z., Tian H., Zhang B., Fu M., Feng Y., Huang C. *Intever Public Database for Arcing Event Detection: Feature Analysis, Benchmark Test, and Multi-Scale CNN Application*. IEEE Transactions on Instrumentation and Measurement, 2021, 70: 1–15. https://doi.org/10.1109/tim.2021.3082998
3. 标准：IEC 62606:2013+AMD1:2017+AMD2:2022 *General requirements for arc fault detection and protection devices (AFDDs)*，合并版 1.2，2022-11-17。https://webstore.iec.ch/en/publication/80273
4. BEAMA. *Guide to Arc Fault Detection Devices (AFDDs)*（转引 BS EN 62606 表 1 的最大分断时间：2.5 A→1 s，5 A→0.5 s，10 A→0.25 s，16 A→0.15 s，32 A→0.12 s，63 A→0.12 s）。https://www.beama.org.uk/static/bcbd4e85-1578-4395-b5317a01cb89ebf3/BEAMA-Guide-Arc-Fault-Detection-Devices-AFDDs.pdf
5. UL Standards & Engagement. *UL 1699, Arc-Fault Circuit-Interrupters*，第 4 版，2025-11-17。https://www.shopulstandards.com/ProductDetail.aspx?productId=UL1699
6. Li J., Mahato N. K., Guo Y., Yang J. *MDJA-Trans: a multivariate data joint analysis transformer architecture with dynamic gating for load-aware low-voltage AC Arc fault detection*. Energy Informatics, 2026-03-28. https://link.springer.com/article/10.1186/s42162-026-00663-4 （将 IAED 作为泛化测试数据集 B）
7. Gouaied S., Schweitzer P. *Arc-FaultNet: A Lightweight Dual-Branch CNN with Channel and Cross-Attention for Generalizable Series Arc Fault Detection*. Electronics, 2026, 15(18): 4235, 2026-09-17. https://doi.org/10.3390/electronics15184235
8. 本仓相关：[2026-12-17 感应电机断条故障 MCSA](../2026-12-17-mcsa-brb-induction/README.md) · [2026-12-18 暂态稳定评估 39 节点仿真特征 + 机器学习分类](../2026-12-18-tsa-39bus-ml-classification/README.md)

> 演示数据：使用 IAED 真实公开记录，由 `arc_fault_demo.py` 在本地读取或下载到 `iaed_cache/`；未向本仓库提交任何外部数据文件。
