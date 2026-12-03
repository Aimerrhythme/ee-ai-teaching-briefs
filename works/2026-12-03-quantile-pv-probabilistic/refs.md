# 参考与来源（2026-12-03 核验）

1. Martin János Mayer, Ágnes Baran, Sebastian Lerch, Nina Horat, Dazhi Yang, Sándor Baran. *Post-processing of ensemble photovoltaic power forecasts with distributional and quantile regression methods*. arXiv:2508.15508 (2025-08-21 v1, stat.AP；arXiv journal_ref: Solar Energy 307 (2026), paper 114361). https://arxiv.org/abs/2508.15508 （arXiv API 元数据与摘要核验）
2. Slawek Smyl, Paweł Pełka, Grzegorz Dudek. *Probabilistic Multi-Regional Solar Power Forecasting with Any-Quantile Recurrent Neural Networks*. arXiv:2602.05660 (2026-02-05 v1, cs.LG). https://arxiv.org/abs/2602.05660 （arXiv API 元数据与摘要核验）
3. Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli, Rob J. Hyndman. *Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond*. International Journal of Forecasting 32(3): 896–913, 2016-07. DOI 10.1016/j.ijforecast.2016.02.001. https://doi.org/10.1016/j.ijforecast.2016.02.001 （题名、作者、卷期页码经 Crossref 核验；摘要据 DTU Orbit 页面；99 分位 + Pinball Loss 评分、光伏赛道 3 座澳大利亚电站与 12 个 ECMWF 变量，据作者公开 PDF https://robjhyndman.com/papers/gefcom2014.pdf ）

延伸（未计入主引用）：
- Roger Koenker, Gilbert Bassett Jr. *Regression Quantiles*. Econometrica 46(1): 33–50, 1978. DOI 10.2307/1913643（Crossref 核验）.
- scikit-learn 文档示例 "Prediction Intervals for Gradient Boosting Regression"：https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html ；API：`sklearn.linear_model.QuantileRegressor`、`sklearn.ensemble.HistGradientBoostingRegressor(loss="quantile")`。

演示数据：全部由 `pv_quantile_demo.py` 合成，未使用上述任何数据集文件。
