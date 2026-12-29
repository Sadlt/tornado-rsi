# 从错例中学习——龙卷风建筑损伤判级的递归自我改进研究

本项目研究建筑位置已知时，判级系统能否根据前一轮的错误自动更新下一轮的判级依据。视觉编码器始终冻结，更新对象是每类 4 张、共 20 张的视觉案例库。系统从已有标注获得反馈，按预定规则选择或拒绝替换方案，并保存每一轮的输入、提案和结果。

**无需下载图像或权重，即可核验 72 条真实迭代记录。** 仓库包含实验代码、测试、脱敏的逐轮记录和汇总统计，不含原始航片、建筑裁片、逐图标签、图像特征、模型权重或课程报告。所有命令均在仓库根目录执行。

## 1. 快速核验

安装 Python 3.11 或更高版本即可。以下命令仅使用 Python 标准库，不需要网络和显卡。

```bash
python -B audit_memory.py
python -B audit_memory.py --details
python -B -m unittest -v test_audit_memory
```

预期输出的前两行如下。

```text
Verified 72 rounds, 360 proposals. Dynamic vs frozen nominations differ in 73/120.
Dynamic accepted 14/24. Held-out macro-F1 rose 12 times and fell 2 times.
```

[逐轮记录](docs/memory_results/swap_rounds.jsonl)包含 3 组替换策略、3 个随机种子和 8 轮实验。每行对应一轮，包含五类候选、选优混淆矩阵、更新决定、前后版本指纹及冻结后的留出混淆矩阵。每次更新只在选优集上比较，留出分数在所有组的版本固定后计算。

[核验程序](audit_memory.py)依据反馈增量检查动态组和冻结组的候选选择，检查随机组所提方案的合法性。随后利用混淆矩阵重算选优增量，核对 0.01 的更新条件及本轮状态能否接到下一轮，最后将留出得分与[汇总结果](docs/memory_results/summary.json)比较。矩阵按无损、EF0、EF1、EF2、EF3 排列，行为真值，列为预测。

记录由[导出脚本](export_memory_audit.py)根据正式实验日志和保存的特征生成。初始参考图以 `R0-位置` 表示，新图以 `R轮次-等级序号-候选序号` 表示，避免泄露原始文件名和样本编号。该检查验证记录内部的一致性。从图像重算特征、反馈增量和逐框预测仍需已授权的数据。

## 2. 实验结果与范围

6 个留出地区合计 11,074 个建筑标注框。先对每个种子分别计算五类 Macro-F1，再对种子 11、22、33 的结果取平均。各方法的细分结果见[逐种子得分](docs/memory_results/scores.csv)。

| 案例替换方法 | Macro-F1 | 重损召回率 |
| --- | ---: | ---: |
| 固定初始库 | 0.1974 | 45.33% |
| 随机提案后选优 | 0.2437 | 47.05% |
| 按初始误差提案后选优 | 0.2593 | 39.05% |
| 逐轮重算误差后选优 | 0.2545 | 36.95% |

动态组相对初始库提高 0.0571。冻结反馈组也在每轮选优和继承，最终得分略高于动态组。三组共用候选图像及筛选预算，现有结果尚不能证明逐轮重算误差带来了稳定的额外收益。EF2 和 EF3 在事后筛查分析中合为重损，175 个重损标注框各评估 3 次，共 525 次判断。动态组的重损命中由 238 次降为 194 次。

| 报告内容 | 核心代码 | 验证重点 |
| --- | --- | --- |
| 图像分辨率与提示词改写 | [分辨率对照](resolution_pilot.py)、[提示词迭代](run_loop.py)、[48 个候选评分](docs/候选逐轮评分.csv) | 448、672、896 像素对照后选用 672。48 个候选均未超过初始指引 |
| 视觉最近邻开发实验 | [留组验证](development_memory_probe.py) | 在 428 个诊断框上比较标注标签与打乱标签的结果 |
| 视觉案例替换 | [迭代和评估](memory_loop.py) | 每类每轮至多 16 个候选，各与 4 个同类位置组合。每类提交 1 个方案，选优池中最优增量达到 0.01 才继承 |
| 近邻投票校正 | [校正方法](memory_residual.py) | 固定图像，在 1 个全局区域及 20 个视觉邻域上比较校正策略。多轮组第 7 轮用完区域，第 8 轮保留原版本 |
| 汇总与统计 | [配对分析](memory_analysis.py) | 按来源或原图配对重采样，分别检查改对和改错的样本数 |

## 3. CPU 单元测试与绘图

建议使用独立的 Python 环境。全部回归测试使用 NumPy 和 Pillow，在本地生成小型测试样本，并核验公开日志。可选绘图另需 Matplotlib。

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -v
```

使用仓库内的汇总结果即可复绘两组图表。

```bash
python -m pip install "matplotlib>=3.7,<4"
python memory_analysis.py plot --summary docs/memory_results/summary.json --out runs/figures
```

## 4. 已获授权的小样本复现

如果数据持有人另行提供了含 75 张裁片及其特征的演示包，可在安装 CPU 依赖后执行以下命令。将示例路径替换为解压后的目录，输出使用新目录。

```bash
python make_memory_demo.py --replay /path/to/authorized-demo --out runs/demo-replay
```

程序先核对包内文件校验值，再重新拟合两种方法，比较中间候选、更新决定和预测结果。小样本的 15 个评估框上，初始库、逐轮换例及逐轮投票校正的 Macro-F1 分别为 0.4556、0.3889 和 0.2800。该示例用于检验闭环能否运行，不能据此估计全部样本的收益。

## 5. 基于授权原图的正式实验

以下命令适用于 Linux Bash。数据准备脚本校验原项目固定版本的标注文件，不能直接读入任意结构的检测数据。下文的 `/path/to/...` 为占位路径，执行时需使用获准访问的标注快照、原图目录及本地权重文件。拟合和评估使用 CPU，图像特征提取使用 CUDA。原实验环境为 Python 3.11.13、PyTorch 2.8.0+cu126、torchvision 0.23.0+cu126、NumPy 2.3.2、Pillow 11.0.0。正式配置使用 4 张 RTX 4090。特征提取也可通过 `--devices 0` 指定单张显卡，并按显存调整批量。

### 5.1 数据准备与特征提取

[数据准备](memory_data.py)从原训练区划出候选案例池、反馈池和选优池。候选案例池和反馈池使用同一批地区的不同原图，选优池和留出集按地区隔离。四组分别有 1,333、667、606 和 11,074 个标注框。留出地区曾用于历史实验，在本轮拟合和筛选中保持隔离。

[特征提取](memory_encode.py)使用 OpenAI CLIP ViT-L/14@336px。图像等比例缩放并补灰边，输出 768 维单位向量。编码前核对[官方模型清单](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py#L30-L40)中相应权重的校验值。视觉编码器实现及其许可见 [third_party/openai_clip](third_party/openai_clip)。

```bash
set -euo pipefail
gt=/path/to/gt.jsonl
originals=/path/to/originals
weights=/path/to/ViT-L-14-336px.pt
run=runs/visual-reproduction
data="$run/data"
feat="$run/features"
mkdir -p "$feat"
python prepare_private.py --gt "$gt" --source-root "$originals" --output data_private
python memory_data.py --gt "$gt" --source-root "$originals" --baseline-data data_private --out "$data"
for role in pool feedback gate eval; do
  python memory_encode.py --manifest "$data/$role.jsonl" --weights "$weights" \
    --out "$feat/$role.npz" --devices 0 1 2 3 --batch-size 1024 --memory-target .92
done
```

### 5.2 拟合、冻结及独立评估

接上一步，在同一个 Bash 会话中先完成两个方法的拟合，再评估留出地区。若重新运行，请为结果指定新的输出目录。

```bash
fit_input=(--pool "$data/pool.jsonl" "$feat/pool.npz"
           --feedback "$data/feedback.jsonl" "$feat/feedback.npz"
           --gate "$data/gate.jsonl" "$feat/gate.npz")
eval_input=(--pool "$data/pool.jsonl" "$feat/pool.npz" --eval "$data/eval.jsonl" "$feat/eval.npz")
python memory_loop.py fit "${fit_input[@]}" --out "$run/primary-fit"
python memory_residual.py fit "${fit_input[@]}" --out "$run/secondary-fit"
python memory_loop.py evaluate "${eval_input[@]}" --fit "$run/primary-fit" --out "$run/primary-eval"
python memory_residual.py evaluate "${eval_input[@]}" --fit "$run/secondary-fit" --out "$run/secondary-eval"
python memory_analysis.py summarize "${eval_input[@]}" \
  --primary-fit "$run/primary-fit" --primary-eval "$run/primary-eval" \
  --secondary-fit "$run/secondary-fit" --secondary-eval "$run/secondary-eval" \
  --out "$run/summary" --private "$run/private-audit"
python export_memory_audit.py --data "$data" --features "$feat" \
  --fit "$run/primary-fit" --evaluation "$run/primary-eval" \
  --summary "$run/summary/summary.json" --out "$run/swap_rounds.jsonl"
```

### 5.3 前期实验

428 个诊断框的视觉开发实验复用第 5.1 节的输入和权重。

```bash
python memory_encode.py --manifest data_private/diagnosis.jsonl --image-root data_private \
  --weights "$weights" --out "$feat/diagnosis.npz" --devices 0 1 2 3
python development_memory_probe.py --manifest data_private/diagnosis.jsonl \
  --features "$feat/diagnosis.npz" --out runs/development-replay
```

提示词实验使用未量化的 Qwen3-VL-8B-Instruct BF16 权重。运行[环境检查脚本](ops/prepare_instance.sh)前，需具备第 5 节的原始 CUDA 基础环境及本地模型快照。该脚本会检查环境并安装独立的依赖包，具体要求见 `bash ops/prepare_instance.sh --help`。以下过程使用第 5.1 节已准备的 `data_private`。

```bash
RSI_PROJECT_ROOT="$PWD" RSI_MODEL_DIR=/path/to/Qwen3-VL-8B-Instruct bash ops/prepare_instance.sh
source ops/env.sh
export PATH="$(dirname "$PY"):$PATH"
mkdir -p runs
pids=()
for spec in 0:448 1:672 2:896; do
  gpu=${spec%:*}
  size=${spec#*:}
  CUDA_VISIBLE_DEVICES="$gpu" RSI_GPU_MEMORY_TARGET=0.92 RSI_MEMORY_LOG="runs/memory-$size.jsonl" \
    python resolution_pilot.py --data data_private --model "$M" \
    --out "runs/resolution-$size" --sizes "$size" --seed 11 --batch-size 96 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
python resolution_pilot.py --merge runs/resolution-448 runs/resolution-672 runs/resolution-896 --out runs/resolution-final
unset RSI_GPU_MEMORY_TARGET
bash run_four_gpus.sh 672 "$M" data_private 20
runs=(runs/feedback-11 runs/blind-11 runs/feedback-22 runs/blind-22 runs/feedback-33 runs/blind-33)
python evaluate.py --data data_private --out evaluation --devices 0 1 2 3 --batch-size 20 --runs "${runs[@]}"
python study_report.py --evaluation evaluation --runs "${runs[@]}" --out runs/study-report.json
```

真实裁片、缓存特征、逐框预测和原始标注均应保留在已获授权的环境中。公开核验只需第 1 节的命令。
