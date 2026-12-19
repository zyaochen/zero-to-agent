# 03-compaction-summarization

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/03-compaction-summarization.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-03 历史压缩与摘要失真控制配套代码。基于 `common/agent_specs.py` 中的模型定价与延迟基线，量化对比不压缩、滑动窗口、自由文本递归摘要、结构化检查点与分层观测外置五种长程历史压缩策略的 KV 前缀缓存命中率、费用构成、锯齿轨迹、水位线 U 型曲线与多代摘要保真度衰减。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_compaction.py` | CPU | 五种压缩策略 60 轮对比、水位线阈值扫描、三类事实多代失真曲线、滑窗与批量压缩逐轮锯齿轨迹 | 第 1、2、4、5 章 |
| `test_compaction.py` | CPU | 12 个物理不变量与数值断言单元测试（滑窗破防缓存、水位线 U 型代价、锯齿尖峰回落、多代指数衰减等） | 全章 |

## 运行

```bash
cd zero-to-agent/03-compaction-summarization
python3 -m unittest test_compaction.py -v
python3 sim_compaction.py --scenario all
python3 sim_compaction.py --scenario strategies --tier frontier --turns 60
python3 sim_compaction.py --scenario watermark --tier frontier --turns 60
python3 sim_compaction.py --scenario distortion
python3 sim_compaction.py --scenario sawtooth --tier frontier --turns 60
```
