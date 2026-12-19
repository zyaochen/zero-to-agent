# AGT-06 幂等调用与错误恢复：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/06-idempotency-error-recovery.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/06-idempotency-error-recovery.md](../book/06-idempotency-error-recovery.md)，量化建模提交后超时场景下的重复副作用率与原子幂等账本、下游中断时的重试风暴放大倍数与 20% 重试预算、多步写操作工具链的 Saga 逆序补偿与死信对账，以及分层错误路由状态机相比原始异常栈直灌 LLM 的成本降幅。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_idempotency.py` | Python 3.10+ | 原子幂等账本与重复副作用仿真、四种退避与重试预算队列、5 步写链 Saga 回滚、错误路由自愈成本对账 | 第 1 到 5 章 |
| `test_idempotency.py` | Python 3.10+ | 12 项单元测试，覆盖幂等键重放与参数冲突检测、重试风暴预算封顶、Saga 零脏残留与概率守恒 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_idempotency.py --scenario all

# 分场景运行
python3 sim_idempotency.py --scenario dedup
python3 sim_idempotency.py --scenario backoff
python3 sim_idempotency.py --scenario saga
python3 sim_idempotency.py --scenario error-routing

# 单元测试（标准库或 pytest 均可）
python3 -m unittest test_idempotency.py -v
pytest -q test_idempotency.py
```
