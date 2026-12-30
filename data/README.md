# 情绪语音数据集

本目录用于存放 EmoRoute 项目的原始数据与后续处理结果。

## 目录结构

```text
data/
├── raw/
│   ├── crema_d/       CREMA-D 官方仓库的 AudioWAV 音频
│   └── ravdess/       RAVDESS 官方纯语音压缩包及解压文件
├── processed/         后续生成的四分类标准化音频和元数据
└── download_manifest.sha256
```

## CREMA-D

- 原始项目：https://github.com/CheyneyComputerScience/CREMA-D
- 本项目下载源：https://gitlab.com/cs-cooper-lab/crema-d-mirror
- 内容：官方仓库 AudioWAV 目录中的 7,442 条 WAV 音频
- 情绪：anger、disgust、fear、happy、neutral、sad
- 说明：通过 Git LFS 稀疏下载，仅拉取 AudioWAV 和说明文件，不下载视频资产。

## RAVDESS

- 官方来源：https://zenodo.org/records/1188976
- 文件：Audio_Speech_Actors_01-24.zip
- 内容：24 位演员的 1,440 条纯语音 WAV 文件
- 许可：CC BY-NC-SA 4.0
- 官方 MD5：bc696df654c87fed845eb13823edef8a

## 项目使用范围

后续数据处理阶段将统一保留 neutral、angry、sad、fearful 四类情绪，并按照说话人划分训练集、验证集和测试集，避免同一说话人跨集合造成数据泄漏。

## 数据处理

在 `final` 目录执行：

```powershell
..\.venv\Scripts\python.exe .\training\legacy\prepare_emotion_data.py
```

处理完成后执行完整性检查：

```powershell
..\.venv\Scripts\python.exe .\training\legacy\verify_emotion_data.py
```

脚本会自动忽略未下载成功的 Git LFS 指针文件，使用 Kaggle 的有效 CREMA-D 音频和已经解压的 RAVDESS 音频。输出位于 `data/processed`：

```text
processed/
├── audio/
│   ├── train/
│   ├── val/
│   └── test/
├── metadata.csv
├── split_speakers.json
└── statistics.json
```

处理规则：

- 只保留 neutral、angry、sad、fearful 四类。
- 统一输出为 16 kHz、单声道、PCM 16-bit WAV。
- 不做峰值归一化，以保留可能与情绪有关的能量信息。
- CREMA-D 和 RAVDESS 分别按说话人以约 70%/15%/15% 划分，保证同一说话人不会跨集合。

## eGeMAPS 特征提取

安装依赖：

```powershell
..\.venv\Scripts\python.exe -m pip install opensmile
```

先对少量样本试运行：

```powershell
..\.venv\Scripts\python.exe .\training\legacy\extract_egemaps.py --limit 20 --workers 2
```

确认无误后运行完整提取：

```powershell
..\.venv\Scripts\python.exe .\training\legacy\extract_egemaps.py --workers 4
```

输出保存在 `data/features`：

- `egemaps_features.npz`：包含特征矩阵 `X`、标签 `y`、划分和数据集信息。
- `feature_metadata.csv`：与特征行严格对齐的元数据。
- `feature_names.json`：eGeMAPSv02 特征名。
- `egemaps_summary.json`：样本数和特征维度摘要。
- `cache/`：逐文件缓存，中断后重新运行会自动续做。

## SVM 基线训练

安装依赖：

```powershell
..\.venv\Scripts\python.exe -m pip install scikit-learn joblib matplotlib
```

训练并评价：

```powershell
..\.venv\Scripts\python.exe .\training\legacy\train_svm.py
```

脚本使用训练集搜索参数、验证集选择最佳参数，然后用训练集和验证集合并训练最终模型，只在最后评价测试集。模型保存到 `models/svm_egemaps.joblib`，实验结果保存到 `results/svm`。

## 单条音频推理

```powershell
..\.venv\Scripts\python.exe -m backend.algorithms.predict_emotion "音频文件路径.wav"
```

脚本会自动转换为 16 kHz 单声道、提取 eGeMAPSv02 特征，并输出预测情绪、四类概率、置信度等级及是否建议人工复核。默认规则为：置信度不低于 0.80 是高置信度，0.50 到 0.80 是中等置信度，低于 0.50 建议人工复核。
