# 参考与链接（2026-12-10 shap-xgb-load-explain）

1. Abubakkar M., Debnath S., Mia M. U. *Interpretable Physics-Informed Load Forecasting for U.S. Grid Resilience: SHAP-Guided Ensemble Validation in Hybrid Deep Learning Under Extreme Weather*. arXiv:2604.23500 (2026-04-26). https://arxiv.org/abs/2604.23500
2. Hertel M., Nikoltchovska A., Pütz S., Mikut R., Schäfer B., Hagenmeyer V. *Explainable Load Forecasting with Covariate-Informed Time Series Foundation Models*. arXiv:2604.28149 (2026-04-30). https://arxiv.org/abs/2604.28149
3. SHAP v0.54.1 发布说明（2026-10-16）. https://github.com/shap/shap/releases/tag/v0.54.1
4. Lundberg S. M., Lee S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017. arXiv:1705.07874. https://arxiv.org/abs/1705.07874 · 代码 https://github.com/shap/shap
5. Lundberg S. M. 等 *From local explanations to global understanding with explainable AI for trees*. Nature Machine Intelligence, 2020, 2: 56–67. https://doi.org/10.1038/s42256-019-0138-9
6. Chen T., Guestrin C. *XGBoost: A Scalable Tree Boosting System*. KDD 2016. arXiv:1603.02754. https://arxiv.org/abs/1603.02754 · https://xgboost.readthedocs.io/
7. 延伸（同类应用）：Alba E. L. 等 *Electricity Consumption Forecasting: An Approach Using Cooperative Ensemble Learning with SHapley Additive exPlanations*. arXiv:2605.25305 (2026-05-25)，用 SHAP 做特征选择，发现滞后值影响强、气候变量影响弱。https://arxiv.org/abs/2605.25305
8. 本仓相关：[2026-12-09 TCN 与 LSTM 短期负荷预测](../2026-12-09-tcn-load-forecast/README.md) · [2026-12-03 光伏分位数回归](../2026-12-03-quantile-pv-probabilistic/README.md)

> 演示数据：全部由 `shap_xgb_load_demo.py` 按教学设定合成，未向本仓库提交任何外部数据文件。
