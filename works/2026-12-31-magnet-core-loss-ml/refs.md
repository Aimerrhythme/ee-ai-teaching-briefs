# 参考资料（2026-12-31 电力电子磁芯损耗建模）

核验日期：2026-12-31。

1. 公开数据集与开源项目：Princeton University, Power Electronics Research Lab. *MagNet*. GitHub，MIT 许可。使用提交 `8a6892e91ac622e42f8b9182a6dfe9094ceea97a` 中的 `src/magnet/data/N87_database.h5`，SHA256 为 `263c0087f6f43ccfd1b338d105abb6b9432be2cb85c59528539317f99b25bd63`。https://github.com/PrincetonUniversity/magnet ；在线平台 https://mag-net.princeton.edu/
2. 数据集对应论文：H. Li 等. *How MagNet: Machine Learning Framework for Modeling Power Magnetic Material Characteristics*. *IEEE Transactions on Power Electronics*, 2023。DOI: [10.1109/TPEL.2023.3309232](https://doi.org/10.1109/TPEL.2023.3309232)
3. 预印本：Haoyu Wang, Jialin Zheng, Ziyang Xu, Yihao Wu, Alex Hanson. *Discovering Explicit Magnetic Core-Loss Equations via Symbolic Sparse Identification*. arXiv:2611.33364，2026-11-24 UTC（北京时间 2026-11-25）。https://arxiv.org/abs/2611.33364
4. 预印本：Cong Yao, Chunye Gong. *Cross-Material Support Transfer for Core-Loss Prediction Under Waveform Covariate Shift*. arXiv:2609.31659，2026-09-15。https://arxiv.org/abs/2609.31659
5. 方法与数据说明：MagNet 仓库中的 `app/ui_faq.py`（测量方式、单位和波形编码）及 *MagNet Challenge 2023 Handbook*（`magnetchallenge/handbook.pdf`，Steinmetz 与 iGSE）。https://github.com/PrincetonUniversity/magnet/tree/8a6892e91ac622e42f8b9182a6dfe9094ceea97a
