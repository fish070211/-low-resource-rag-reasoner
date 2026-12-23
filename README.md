# 面向低资源语言的检索增强多跳推理系统

《人工智能》选修课期末课程项目（2026 秋）：实现一套面向 Swahili / Bengali / Telugu 的检索增强多跳问答系统，集成跨语言混合检索、A*/MCTS 路径搜索、小样本特征校准与对比式检索增强，并提供前后端交互界面、对比实验、人工评估表与 45 秒运行 DEMO。

**论文题目**：面向低资源语言的检索增强多跳推理系统：路径搜索与特征校准的协同设计
**GitHub**：https://github.com/fish070211/-low-resource-rag-reasoner

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成内置可复现基准（396 篇文档、96 条 2-3 跳问答）
python data/build_benchmark.py

# 3. 运行对比与消融实验（输出 experiments/results/）
python experiments/run_experiments.py

# 4. 生成人工评估表
python experiments/human_eval.py --make

# 5. 启动 Web 系统，浏览器打开 http://127.0.0.1:8000
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

## 目录结构

```
data/                     # 基准数据、跨语言词典、实体表、数据生成脚本、真实数据下载脚本
src/
  data_loader.py          # 数据加载、概念映射、校准/测试划分
  retrieval.py            # BM25 + 字符 n-gram + 双语概念词典混合检索
  graph.py                # 证据图构建与检索分归一化
  search.py               # 问题—关系链有序对齐、A* 主搜索、MCTS 兜底探索
  calibration.py          # 小样本特征校准（L2 逻辑回归 + 温度缩放）
  contrastive.py          # 难负例挖掘 + InfoNCE 对比重排
  pipeline.py             # 端到端组装、基线、拒答决策
app/
  server.py               # FastAPI 后端（/api/meta, /api/reason, /api/feedback）
  static/index.html       # 零依赖前端（路径可视化、证据高亮、人工反馈）
experiments/
  run_experiments.py      # 7 组对比与消融实验 + 可视化图表
  human_eval.py           # 人工评估表生成与汇总
  results/                # metrics.json/csv、图表、人工评估表
demo/
  make_demo.py            # 根据真实系统输出生成演示视频
  demo.mp4                # 45 秒运行 DEMO（< 1 分钟）
```

## 方法概览

1. **跨语言混合检索**：拉丁语系按词切分、孟加拉语/泰卢固语叠加字符 3-gram；双语概念词典将低资源词映射到英文概念空间，与 BM25 得分融合生成候选证据。
2. **有序关系链引导的多跳搜索**：从英文问题中抽取按证据链顺序排列的关系概念序列，用 LCS + 精确前缀对齐给候选路径打分；A* 为主搜索，MCTS 在 A* 无有效路径时兜底探索。
3. **小样本特征校准**：每语言仅 6 条标注样本（共 18 条），以可观测路径特征训练 L2 逻辑回归并做温度缩放，输出可靠置信度。
4. **对比式检索增强**：以"同实体、关系冲突"的干扰路径作为难负例，用 InfoNCE 训练线性重排器，输出幻觉风险并在高风险时阻断答案。

## 主要实验结果（78 条测试问答）

| 系统配置 | EM | 证据命中 | 幻觉率 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| BM25 单跳基线 | 0.141 | 0.000 | 0.859 | 0.250 | 0.500 |
| Top-3 RAG（无路径） | 0.141 | 0.000 | 1.000 | 0.250 | 0.500 |
| A* + 检索分 | 0.167 | 0.026 | 0.859 | 0.250 | 0.474 |
| + 跨语言词典 | 0.218 | 0.103 | 0.872 | 0.250 | 0.397 |
| + 语义对齐引导 | 0.872 | 0.872 | 0.128 | 0.250 | 0.372 |
| + 小样本校准 | 0.859 | 0.859 | 0.141 | 0.192 | 0.278 |
| **完整系统** | **0.885** | **0.885** | **0.115** | **0.175** | **0.257** |

分语言 EM：Swahili 1.000 / Bengali 0.846 / Telugu 0.808；平均端到端延迟约 7.5 ms/题（CPU）。

## 关于数据与复现

`data/low_resource_benchmark.json` 为固定随机种子（2026）构造的 TyDiQA/MLQA 风格可复现基准，覆盖 2–3 跳路径与关系冲突干扰文档，用于在不依赖外网和大规模预训练模型的前提下完整验证算法链路。若要接入真实公开数据集，可使用 `data/download_data.sh` 下载 TyDiQA-GoldP / MLQA 子集，并按 `src/data_loader.py` 的文档格式转换。

## 局限与后续方向

- 校准集仅 18 条，风险分数在正负类间仍有重叠（risk AUC 0.635），拒答阈值在当前基准上未触发；
- 英文 pivot 用于跨语言概念对齐，未来可替换为 XLM-R / mBERT 编码器实现端到端神经对齐；
- 基准图谱规模较小，MCTS 兜底触发率低，需在更大证据图上验证其探索收益。
