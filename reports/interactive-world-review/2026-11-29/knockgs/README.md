# KnockGS 公开 CPU 参数估计示例：本次复现回执

日期：2026-11-29（Asia/Shanghai）。上游固定为 [TuojingAI/KnockGS@d922f0c8cd8d63de87e5c4812362c7a835b41a4a](https://github.com/TuojingAI/KnockGS/tree/d922f0c8cd8d63de87e5c4812362c7a835b41a4a)。

本次运行范围仅为公开 Ficus 的预计算响应特征到弹性/密度尺度估计。12个官方文件按Git blob核验，54个candidate、5个无参数标签query，官方2个unittest通过（含25个归档预测和特征计算）。未运行MPM、未仿真新物理响应、未做Probe-B或机器人操作。

在该固定checkout内复现入口为：

```bash
python -m response_calibration \
  --library examples/ficus/library.csv \
  --queries examples/ficus/queries.csv \
  --output predictions.json
python -m unittest discover -s tests -v
```

本次使用已存在Python3.12.14和NumPy2.3.5，不安装全局依赖。query推理后才用独立ground_truth.csv计算报告；目标参数不输入估计函数。五方法均值由官方fixture生成的25条预测计算，定义为每例弹性尺度、密度尺度相对绝对误差的平均，再对五例平均。

| 方法 | 联合相对误差 |
|---|---:|
| fixed_default | 27.312631% |
| response_nearest | 5.096192% |
| response_knn | 3.708545% |
| global_ridge | 3.715818% |
| local_ridge | 0.629090% |

[完整回执](reproduction_report.json)、[CLI预测](predictions.json)、[上游身份清单](upstream_manifest.json)。这些是该公开fixture的结果，不是我们大厅/Piper的物理准确率，也不是论文Pillow/Probe-B完整复现。
