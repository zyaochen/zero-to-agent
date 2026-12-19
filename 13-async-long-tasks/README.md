# 13-async-long-tasks

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/13-async-long-tasks.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-13《长任务异步调度与后台监控：事件流通知、排队背压与超时治理》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与前缀缓存计费基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_async_tasks.py` | 模拟五种后台任务通知与轮询成本、三类并发队列背压与短任务队头阻塞、三层超时与心跳租约治理、以及 Worker 宕机后的幂等续跑开销 | CPU |
| `test_async_tasks.py` | 11 项单元测试，覆盖事件流零无效词元、过载双轨隔离、三层超时零误杀零僵尸、幂等零重复副作用及 CLI 全场景 | CPU |

## 运行命令

```bash
cd 13-async-long-tasks
python3 -m unittest test_async_tasks.py -v
python3 sim_async_tasks.py --scenario all
```

## 单场景命令

```bash
python3 sim_async_tasks.py --scenario polling
python3 sim_async_tasks.py --scenario backpressure
python3 sim_async_tasks.py --scenario timeout
python3 sim_async_tasks.py --scenario recovery
```
