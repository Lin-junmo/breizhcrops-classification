# BreizhCrops 作物分类

基于 BreizhCrops 2017 L2A 数据的地块级作物分类最小可运行项目。项目比较随机森林（Random Forest）和轻量时序 Transformer，并提供 official45 与 custom24 两种输入方案。

## 技术方案

- **official45**：按官方规则随机选择 45 个观测，10 个光谱波段；
- **custom24**：按 2017 年 24 个半月窗口聚合有效观测；
- **RF-45 / RF-24**：scikit-learn Random Forest；
- **Transformer-45 / Transformer-24**：项目内的 `TemporalTransformer`；
- 评价指标：OA、Macro-F1、Weighted-F1、Kappa。

## 项目结构

```text
src/          # 数据处理、模型、评价代码
scripts/      # 缓存、训练、评价、比较脚本
configs/      # 四组主模型配置
tests/        # 最小单元测试
data/sample/  # 71 个真实地块的最小示例数据
paper/        # LaTeX 论文源文件与图片
```

## 环境

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

GPU 环境需安装与本机 CUDA 匹配的 PyTorch wheel。历史实验中 RF-45 使用系统 Python/sklearn 1.5.1，RF-24 使用 `.venv`/sklearn 1.9.1。

## 数据

`data/sample/` 是从完整 BreizhCrops 2017 L2A 数据中抽取的真实地块子集，共 71 个地块，覆盖四个区域和九个类别，仅用于验证读取、预处理和训练流程。**不是**论文实验数据。

完整数据可通过以下脚本准备：

```bash
.venv/bin/python scripts/download_breizhcrops_l2a.py --dry-run
.venv/bin/python scripts/download_breizhcrops_l2a.py
```

完整数据约 3.2 GB，需自行构建完整缓存。

## 最小运行流程

以下命令使用 sample 和临时输出目录，验证两套预处理和四个模型入口：

```bash
# 构建 sample 缓存
.venv/bin/python scripts/build_official45_cache.py \
  --data-root data/sample --output /tmp/bzh_cache/official45
.venv/bin/python scripts/build_custom24_cache.py \
  --data-root data/sample --output /tmp/bzh_cache/custom24

# RF-45
.venv/bin/python scripts/train_rf_official45.py \
  --cache-dir /tmp/bzh_cache/official45 \
  --output-dir /tmp/bzh_runs/rf45 --max-train 35 --max-val 18 \
  --n-estimators 10 --evaluate-test

# Transformer-45
.venv/bin/python scripts/train_transformer_official45.py \
  --cache-dir /tmp/bzh_cache/official45 \
  --output-dir /tmp/bzh_runs/tf45 --epochs 1 --batch-size 8 \
  --num-workers 0 --ce-mode sqrt
.venv/bin/python scripts/evaluate_transformer_official45.py \
  --run-dir /tmp/bzh_runs/tf45 --cache-dir /tmp/bzh_cache/official45

# RF-24
.venv/bin/python scripts/train_rf_custom24.py \
  --cache-dir /tmp/bzh_cache/custom24 \
  --output-dir /tmp/bzh_runs/rf24 --max-train 35 --max-val 18 \
  --n-estimators 10 --evaluate-test

# Transformer-24
.venv/bin/python scripts/train_transformer_custom24.py \
  --cache-dir /tmp/bzh_cache/custom24 \
  --output-dir /tmp/bzh_runs/tf24 --epochs 1 --batch-size 8 \
  --num-workers 0 --ce-mode plain
.venv/bin/python scripts/evaluate_transformer_custom24.py \
  --run-dir /tmp/bzh_runs/tf24 --cache-dir /tmp/bzh_cache/custom24
```

sample 只有几十个地块，训练轮数和样本量仅用于 smoke 检查，完整数据应使用原实验配置和完整训练轮数。

## 论文

论文源文件位于 `paper/`，编译说明见 `paper/README.md`：

```bash
cd paper
latexmk -xelatex -interaction=nonstopmode -halt-on-error \
  -outdir=build main.tex
```

论文 PDF 输出到 `paper/build/main.pdf`。

## 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests
```


## 实验结果 (FRH04 测试集)

| 模型 | OA | Macro-F1 | Weighted-F1 | Kappa |
| :--- | :--- | :--- | :--- | :--- |
| RF-45 | 0.7224 | 0.4860 | 0.7056 | 0.6348 |
| Transformer-45 | 0.7857 | 0.5644 | 0.7815 | 0.7212 |
| RF-24 | 0.7431 | 0.5021 | 0.7416 | 0.6693 |
| Transformer-24 | **0.8098** | **0.5952** | **0.8098** | **0.7534** |