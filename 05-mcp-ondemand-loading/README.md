# AGT-05 MCP 协议与按需工具加载：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/05-mcp-ondemand-loading.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/05-mcp-ondemand-loading.md](../book/05-mcp-ondemand-loading.md)，量化分析 MCP 多 Server 接入时的工具目录膨胀账本、追加式延迟发现与改写 `tools` 数组对前缀 KV 缓存的截然不同影响、stdio 与 Streamable HTTP 传输层并发天花板，以及多 Server 进程隔离与熔断舱壁的故障半径。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_mcp_loader.py` | Python 3.10+ | 工具膨胀账本、四种加载策略前缀缓存对比、传输层并发与 RSS 核算、6 Server 故障注入与熔断舱壁仿真 | 第 1 到 5 章 |
| `test_mcp_loader.py` | Python 3.10+ | 12 项单元测试，覆盖选型准确率衰减、追加式发现成本优势、连接池并发与故障隔离确定性 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_mcp_loader.py --scenario all

# 分场景运行
python3 sim_mcp_loader.py --scenario explosion
python3 sim_mcp_loader.py --scenario discovery
python3 sim_mcp_loader.py --scenario transport
python3 sim_mcp_loader.py --scenario isolation

# 单元测试（标准库或 pytest 均可）
python3 -m unittest test_mcp_loader.py -v
pytest -q test_mcp_loader.py
```
