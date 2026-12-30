# 离线脚本

中文训练与评估命令见[项目说明](../README.md)。training/ 存放训练脚本，evaluation/ 存放评估脚本，legacy/ 保留英文基线。下方记录早期独立预处理工具的用法。

## 早期英文数据处理脚本

`prepare_emotion_data.py` 用于将 CREMA-D 和 RAVDESS 整理成统一的四分类语音情绪数据集。

## 默认输入

```text
final/data/raw/crema_d/kaggle/AudioWAV
final/data/raw/ravdess/audio_speech
```

## 输出结构

```text
final/data/processed/
├── audio/
│   ├── train/
│   ├── val/
│   └── test/
├── metadata.csv
├── speaker_splits.csv
└── stats.json
```

处理后的音频统一为 16 kHz、单声道、PCM-16 WAV。保留以下共同情绪：

| 标签 | 编号 | CREMA-D | RAVDESS |
|---|---:|---|---|
| neutral | 0 | NEU | 01 |
| angry | 1 | ANG | 05 |
| sad | 2 | SAD | 04 |
| fearful | 3 | FEA | 06 |

## 使用方法

在项目根目录执行数据检查，不写入文件：

```powershell
.\.venv\Scripts\python.exe .\final\scripts\prepare_emotion_data.py --dry-run
```

正式处理：

```powershell
.\.venv\Scripts\python.exe .\final\scripts\prepare_emotion_data.py
```

如果需要重新生成已经存在的音频：

```powershell
.\.venv\Scripts\python.exe .\final\scripts\prepare_emotion_data.py --overwrite
```

脚本按数据集分别随机划分说话人，默认比例为 70% 训练、15% 验证、15% 测试，随机种子为 42。同一说话人的音频只会出现在一个集合中。
