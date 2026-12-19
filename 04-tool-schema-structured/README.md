# 04-tool-schema-structured

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/04-tool-schema-structured.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-04 Tool Schema 与增量结构化输出配套代码。基于 `common/agent_specs.py` 中的四档模型基线，量化核算全量注册工具 Schema 的词元税与首字时延、四类语法约束解码引擎（无约束、朴素正则、预编译 FSM、下推位掩码）的编译与每步掩码开销、参数校验失败触发的截断几何重试放大，以及结构化字段级报错回传的降本提效收益。

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_tool_schema.py` | CPU | 工具数量与冗余度词元税扫描、四类语法约束引擎时延与吞吐降幅对比、失败率重试放大曲线、四套校验修复架构端到端核算 | 第 1、2、4、5 章 |
| `test_tool_schema.py` | CPU | 12 个物理不变量与数值断言单元测试（Schema 线性税、朴素正则吞吐塌陷、截断几何恒等式、复合上下文膨胀放大等） | 全章 |

## 运行

```bash
cd zero-to-agent/04-tool-schema-structured
python3 -m unittest test_tool_schema.py -v
python3 sim_tool_schema.py --scenario all
python3 sim_tool_schema.py --scenario schema_tax --tier frontier
python3 sim_tool_schema.py --scenario grammar_overhead --tier balanced
python3 sim_tool_schema.py --scenario retry_amp --tier frontier --calls 12
python3 sim_tool_schema.py --scenario repair_strategies --tier frontier --calls 15
```
