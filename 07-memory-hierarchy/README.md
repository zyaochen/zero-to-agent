# AGT-07 工作记忆与长期记忆分层：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/07-memory-hierarchy.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/07-memory-hierarchy.md](../book/07-memory-hierarchy.md)，量化建模四层记忆架构（工作、情景、语义、程序）的延迟与注入成本、90 天持续对话下四种写入筛选与冲突消解策略的库体膨胀与信噪比、四类记忆在 180 天内的指数衰减与间隔强化曲线，以及 50 轮跨会话场景下的记忆投毒与幻觉自我强化防御效果。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_memory_tiers.py` | Python 3.10+ | 四层记忆成本账本、90 天写入闸门与冲突消解仿真、180 天衰减强化曲线、50 轮防污染蒙特卡洛试验 | 第 1 到 5 章 |
| `test_memory_tiers.py` | Python 3.10+ | 11 项单元测试，覆盖层级成本序、写入去重精度增益、置顶免衰减与防污染收敛性 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_memory_tiers.py --scenario all

# 分场景运行
python3 sim_memory_tiers.py --scenario tiers
python3 sim_memory_tiers.py --scenario write-gate
python3 sim_memory_tiers.py --scenario decay
python3 sim_memory_tiers.py --scenario poisoning

# 单元测试（标准库或 pytest 均可）
python3 -m unittest test_memory_tiers.py -v
pytest -q test_memory_tiers.py
```
