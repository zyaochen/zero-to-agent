# 01-agent-loop-ledger

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/01-agent-loop-ledger.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-01 Agent 运行时最小循环账本配套代码。基于 `common/agent_specs.py` 中的四档模型基线（Frontier-Reasoning、Balanced-Workhorse、Fast-Router-Worker、Self-Hosted-35B-A3B），量化核算多轮追加消息的二次方词元膨胀、KV 前缀缓存收益与 TTL 驱逐惩罚、跨档位费用与时延构成，以及显式状态机在步数、预算、重复调用与超时四道终止条件下的止损效果。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_loop.py` | CPU | 二次方上下文增长扫描、四档模型费用时延拆账、显式状态机终止止损仿真、KV 缓存 TTL 失效惩罚扫描 | 第 1、2、4、5 章 |
| `test_loop.py` | CPU | 12 个物理不变量与状态机终止断言单元测试（闭合二次方和、缓存单调性、五类终止状态验证等） | 全章 |

## 运行

```bash
cd zero-to-agent/01-agent-loop-ledger
python3 -m unittest test_loop.py -v
python3 sim_loop.py --scenario all
python3 sim_loop.py --scenario quadratic --tier frontier
python3 sim_loop.py --scenario tiers --turns 15
python3 sim_loop.py --scenario termination --tier frontier
python3 sim_loop.py --scenario cache_ttl --tier frontier --turns 20
```
