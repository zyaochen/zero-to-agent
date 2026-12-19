# AGT-08 混合检索与引用溯源：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/08-hybrid-retrieval-grounding.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

本目录配套 [book/08-hybrid-retrieval-grounding.md](../book/08-hybrid-retrieval-grounding.md)，内置纯标准库 Okapi BM25 索引、稠密余弦检索、倒数排名融合（RRF）、MMR 多样性重选与相邻窗合并打包器，量化评测三类查询的 MRR@10、4k Token 预算下的片段冗余率、逐句引用溯源精确率，以及候选池 M 与注入数 K 的端到端帕累托甜点。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|---|---|---|---|
| `sim_retrieval.py` | Python 3.10+ | BM25+向量+RRF+重排评测、4k 预算去重与同源窗合并、引用锚点核验、候选池与 Top-K 帕累托权衡 | 第 1 到 5 章 |
| `test_retrieval.py` | Python 3.10+ | 11 项单元测试，覆盖 BM25 精确符号首排、RRF 共识提权、同源窗合并零冗余与甜点配置优势 | 全章 |

## 运行命令

```bash
# 运行全部 4 个场景
python3 sim_retrieval.py --scenario all

# 分场景运行
python3 sim_retrieval.py --scenario fusion
python3 sim_retrieval.py --scenario dedup
python3 sim_retrieval.py --scenario grounding
python3 sim_retrieval.py --scenario budget

# 单元测试（标准库或 pytest 均可）
python3 -m unittest test_retrieval.py -v
pytest -q test_retrieval.py
```
