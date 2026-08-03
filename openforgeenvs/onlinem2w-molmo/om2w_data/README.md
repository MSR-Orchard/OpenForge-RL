# onlinem2w-molmo 数据文件

这里放 onlinem2w-molmo 训练与评测用到的数据。原先它们散在 `openforgeenvs/onlinem2w/`
下（那是另一套独立的 env），但 onlinem2w-molmo **对那套 env 没有任何代码依赖**——
只是借用了它目录下的两个数据文件。为免误导，那个目录已删除，数据迁到这里。

## 文件

| 文件 | 说明 |
|---|---|
| `test.parquet` | Online-Mind2Web fulltest（300 题）。所有 `examples/inference/run_onlinem2w_molmo*.sh` 的任务源，也是训练 val 集的原始输入 |
| `test_val24.parquet` | **生成物**，不在 git 里。由 `make_val_subset.py` 从 `test.parquet` 抽 24 题：<br>`python openforgeenvs/onlinem2w-molmo/make_val_subset.py`<br>训练脚本的 `VAL_RAW_PARQUET` 默认指向它 |
| `deny_access_report.jsonl` | 站点可达性报告，`prepare_dataset.py --deny-report` 的默认值。用于按任务路由浏览器后端 / 过滤被封站点。`train_onlinem2w_molmo_qwen3vl_8b_balanced_s30.sh` 传的是空串，即不启用 |
| `LICENSE.Online-Mind2Web` | `test.parquet` 的上游许可证（MIT，OSU Natural Language Processing） |

## 出处

`test.parquet` 来自 [OSU-NLP-Group/Online-Mind2Web](https://huggingface.co/datasets/osunlp/Online-Mind2Web)
（Xue et al., Online-Mind2Web Benchmark）。上游仓库里的评测源码（`src/methods/*.py`）**没有**
一起带过来——onlinem2w-molmo 用的是自带的 `molmoweb/benchmarks/judges/`，其中
`agenttrek_online_mind2web.py` 与上游 `agenttrek_eval.py` 的判定协议对齐（见该文件头部注释）。

## 为什么目录不叫 `data`

根 `.gitignore` 第 2 行是裸 `data`，会匹配任意层级的 `data/` 目录——叫 `data` 就得每次
`git add -f`。也不能叫 `datasets` 或 `benchmarks`：env 镜像里 `PYTHONPATH=/app/env:/app/env/molmoweb`，
这两个名字会分别遮蔽 HuggingFace 的 `datasets` 包和 `molmoweb/benchmarks`。
