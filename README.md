# MINT-4B 在 LIBERO 上的独立复现与评测

> **方法不是我提出的。** 策略与 tokenizer 均来自 MINT 官方发布（论文 arXiv:2602.08602，MIT 许可），
> 本仓库是我为复现其 LIBERO 结果而写的评测工程：协议、断点续评、逐回合留档与对比报告。
> 上游 README 原文保留在 [`README_upstream.md`](README_upstream.md)。

## 状态：**未完成（1800/2000 回合）**

先看这句再读数字：这是一份进行中的复现记录，缺 200 个回合，**不能当作最终结论**。

## 复现结果

| 套件 | 成功 | 回合 | 本机成功率 | 95% Wilson CI | 论文 MINT-4B | 差值 |
|---|---:|---:|---:|---|---:|---:|
| LIBERO Spatial | 472 | 500 | 94.4% | [92.0, 96.1]% | 97.4% | −3.0 pp |
| LIBERO Object | 495 | 500 | 99.0% | [97.7, 99.6]% | 99.6% | −0.6 pp |
| LIBERO Goal | 490 | 500 | 98.0% | [96.4, 98.9]% | 98.2% | −0.2 pp |
| LIBERO-10（长程） | 289 | 300 | 96.3% | [93.6, 97.9]% | 97.8% | −1.5 pp |
| **总体** | **1746** | **1800** | **97.0%** | **[96.1, 97.7]%** | **98.3%** | **−1.3 pp** |

论文数字取自其 LIBERO 结果表；本机每套件计划 500 回合，长程套件因缺 200 回合未跑满。

**差异解读**：四个套件都略低于论文，Spatial 差 3.0 pp 最明显。我不认为这是“复现失败”，
更可能是：公开 checkpoint 的训练步数无法确认（论文正文与附录给出的迭代数不一致，
公开权重元数据里没有 step 标识），以及评测非逐位确定。这条推断尚未验证。

## 协议（固定下来的部分）

| 项 | 设定 |
|---|---|
| 种子 | start seed 42，seed = 42 + 固定 init-state 索引 |
| 动作执行 | horizon 4 |
| 观测 | 256×256 |
| 渲染 | EGL headless |
| 记录 | 逐回合 JSONL，SHA-256 落盘，可断点续评 |
| 校验 | 1800/2000 唯一协议键，0 校验错误 |

- MINT 源码 revision：`e839375ca39c09ce9d0fdbabe8d5866497ab24b3`
- Policy revision / SHA-256：`9e5c72e…` / `e0248497…`
- Tokenizer revision / SHA-256：`cf061fe…` / `f0c4bebe…`
- 环境：Python 3.12.13、PyTorch 2.11.0+cu128、MuJoCo 3.8.1（hf-libero 0.1.4）、RTX 5080 16 GB

> 关于 PyTorch 版本：LeRobot 0.4.3 通常把 torch 钉在 2.8 以下，但该版本没有 RTX 5080（sm_120）内核，
> 所以本机刻意使用已在 Isaac Lab 验证过的 2.11 + CUDA 12.8，并在报告里记录了这项偏离。

## 我做了什么

- 评测框架：顺序执行、逐回合留档、断点续评、协议完整性校验（唯一键、SHA-256）；
- 复现环境：在 RTX 5080 上把 torch / LeRobot / hf-libero 的版本冲突调到可跑，并留档；
- 结果整理：Wilson 置信区间、与论文逐套件对比、逐任务耗时统计；
- 没有做的事：没有重训策略，没有改模型结构，没有挑选回合。

## 结果文件

```
reports/EVALUATION_PROGRESS.md   逐套件与逐任务结果、协议完整性
reports/STAGE1.md                环境与依赖版本决策记录
reports/RUNBOOK.md               从零复现的操作手册
reports/TRAINING_FEASIBILITY.md  显存与训练可行性评估
scripts/eval_libero_sequential.py  评测入口
```

## 运行

```bash
python scripts/eval_libero_sequential.py \
  --output-dir outputs/eval_stage_1x40_sequential \
  --episodes-per-task 1 --record-first-task-per-suite
```

需要：已下载的 MINT policy / tokenizer、LIBERO 资源、单张 ≥16 GB 显存 GPU。

## 引用与许可

```bibtex
@article{mint2026,
  title  = {Mimic Intent, Not Just Trajectories},
  year   = {2026},
  note   = {arXiv:2602.08602}
}
```

上游代码 MIT；我新增的评测脚本与报告同许可。本仓库不代表 MINT 作者对上述数字的认可。
