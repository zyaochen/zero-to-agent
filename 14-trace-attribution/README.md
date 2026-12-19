# 14-trace-attribution

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/14-trace-attribution.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-14《Trace 归因与逐层定位：模型、提示、工具与检索四层根因拆解》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与延迟计费基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_trace_attr.py` | 模拟 500 条失败轨迹的四层根因归因、自底向上反事实重放剥离、四类工作负载的 Span 关键路径延迟与成本拆解、以及百万会话规模下的尾部采样存储账 | CPU |
| `test_trace_attr.py` | 11 项单元测试，覆盖四层归因优先级、非模型根因占比、反事实单调收益、关键路径占比守恒、尾部采样 P0 全捕获及 CLI 全场景 | CPU |

## 运行命令

```bash
cd 14-trace-attribution
python3 -m unittest test_trace_attr.py -v
python3 sim_trace_attr.py --scenario all
```

## 单场景命令

```bash
python3 sim_trace_attr.py --scenario taxonomy
python3 sim_trace_attr.py --scenario counterfactual
python3 sim_trace_attr.py --scenario latency_cost
python3 sim_trace_attr.py --scenario sampling
```
