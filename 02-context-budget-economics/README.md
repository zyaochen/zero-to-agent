# 02-context-budget-economics

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/02-context-budget-economics.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-02 上下文窗口账本与 Token 经济配套代码。基于 `common/agent_specs.py` 中的四档模型基线，量化核算上下文四区切分（静态指令区、半静态知识区、动态工作历史区、瞬态当前轮尾部）的可用跑道、四类排布策略的 KV 前缀缓存命中率与破防倍数、缓存写入溢价的回本轮数，以及按模型分层路由的单任务与月度账单。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_context_budget.py` | CPU | 五类 Agent 画像四区切分、四类排布缓存命中对比、缓存写溢价回本曲线、单任务与月度舰队费用核算 | 第 1、2、4、5 章 |
| `test_context_budget.py` | CPU | 12 个物理不变量与数值断言单元测试（四区守恒、臃肿静态区挤占、排布单调性、回本轮数边界等） | 全章 |

## 运行

```bash
cd zero-to-agent/02-context-budget-economics
python3 -m unittest test_context_budget.py -v
python3 sim_context_budget.py --scenario all
python3 sim_context_budget.py --scenario zones
python3 sim_context_budget.py --scenario placement --tier frontier --turns 20
python3 sim_context_budget.py --scenario breakeven --tier frontier
python3 sim_context_budget.py --scenario unit_econ --tasks-per-day 10000
```
