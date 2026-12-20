# EmoRoute 客服通话情绪路由模拟器

EmoRoute 是一个面向客服通话场景的语音情绪识别与智能路由原型。系统从录音中识别中性、愤怒、悲伤、恐惧/紧张四类情绪，再结合模型置信度和可选的转写文本关键词，将通话分配到普通队列、优先队列或高级坐席，并给出可解释的路由原因和推荐安抚话术。

## 当前成果

- 中文主模型：EmotionTalk中文对话 + emotion2vec+ base嵌入 + 类别加权线性SVM。
- 英文基线：CREMA-D/RAVDESS + eGeMAPS + RBF-SVM。
- 深度学习对照：log-Mel频谱 + 轻量1D-CNN。
- 中文主模型测试准确率约为 `72.21%`，Macro-F1约为 `56.30%`。
- 中文主模型路由默认中门槛为 `0.40`，高门槛为 `0.65`。
- 中门槛 `0.40`：升级精确率约 `73.3%`、召回率约 `62.0%`、误转率约 `9.4%`。
- 高门槛 `0.65`：升级精确率约 `85.7%`、召回率约 `42.9%`、误转率约 `3.0%`。

阈值结果属于测试集敏感性分析，报告中应称为“演示系统工作点”，不能表述为使用测试集调出的最优参数。

## 运行环境

推荐使用 Windows、PowerShell、Python 3.11。以下命令均假设当前目录为：

```powershell
Set-Location 'D:\26autumn\speechrecognition\final'
```

项目使用上一级目录中的虚拟环境：

```text
D:\26autumn\speechrecognition\.venv
```

安装推理、评估及 API 依赖：

```powershell
..\.venv\Scripts\python.exe -m pip install -r .\requirements-api.txt
```

如需训练或使用 CNN，再安装：

```powershell
..\.venv\Scripts\python.exe -m pip install -r .\requirements-cnn.txt
```

## 最快使用方法

### 命令行分析一条通话

```powershell
..\.venv\Scripts\python.exe .\route_call.py `
  ".\data\processed\audio\test\crema_d\1023\1023_DFA_ANG_XX.wav" `
  --emotion-model svm `
  --transcript "我已经等了很久，问题一直没人处理，我要投诉"
```

保存完整 JSON 结果：

```powershell
..\.venv\Scripts\python.exe .\route_call.py `
  ".\data\processed\audio\test\crema_d\1023\1023_DFA_ANG_XX.wav" `
  --emotion-model svm `
  --transcript "我已经等了很久，问题一直没人处理，我要投诉" `
  --output ".\results\routing\demo_route.json"
```

不提供 `transcript` 时，系统只使用语音情绪和置信度进行路由。文本目前由前端、人工或其他语音转写模块提供，本模块不负责自动语音转写。

### 仅进行情绪识别

```powershell
..\.venv\Scripts\python.exe .\predict_emotion.py ".\example.wav"
```

返回情绪类别、四类概率、置信度等级以及是否建议人工关注。

## 启动后端 API

启动服务：

```powershell
..\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

可访问：

- 健康检查：<http://127.0.0.1:8000/api/health>
- Swagger 接口文档：<http://127.0.0.1:8000/docs>

使用 PowerShell 调用分析接口：

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/analyze" `
  -F "audio=@.\data\processed\audio\test\crema_d\1023\1023_DFA_ANG_XX.wav" `
  -F "emotion_model=zh_svm" `
  -F "transcript=我已经等了很久，问题一直没人处理，我要投诉"
```

`POST /api/analyze` 使用 `multipart/form-data`，字段如下：

| 字段 | 必需 | 说明 |
| --- | --- | --- |
| `audio` | 是 | WAV、FLAC、OGG、AIFF 音频，最大 25 MB |
| `emotion_model` | 否 | `zh_svm`、`svm` 或 `cnn`，默认 `zh_svm` |
| `transcript` | 否 | 通话转写文本，可用于关键词融合 |
| `medium_threshold` | 否 | 覆盖模型的中置信度门槛 |
| `high_threshold` | 否 | 覆盖模型的高置信度门槛 |

响应的主要结构：

```json
{
  "emotion_model": "zh_svm",
  "emotion_prediction": {
    "emotion": "angry",
    "emotion_zh": "愤怒",
    "confidence": 0.68,
    "probabilities": {
      "neutral": 0.10,
      "angry": 0.68,
      "sad": 0.12,
      "fearful": 0.10
    }
  },
  "transcript": "我要投诉",
  "routing": {
    "route": "senior_agent",
    "route_zh": "高级坐席",
    "keyword_hits": {
      "critical": [],
      "escalation": ["投诉"],
      "dissatisfaction": []
    },
    "reasons": ["angry 情绪达到高置信度门槛"],
    "recommended_script": "我理解您现在非常着急，我将立即为您转接高级坐席优先处理。"
  }
}
```

示例数值只用于说明字段结构，以实际模型输出为准。

## 路由规则

默认中文模型路由逻辑如下：

1. 出现诈骗、安全、被盗、报警等紧急关键词时，直接转高级坐席。
2. 愤怒或恐惧情绪置信度不低于 `0.65` 时，转高级坐席。
3. 愤怒或恐惧情绪置信度处于 `0.40–0.65` 时，进入优先队列。
4. 负面情绪与投诉、主管、举报等升级关键词同时出现时，转高级坐席。
5. 未达到条件时进入普通队列；低置信度结果会附带人工关注标记。

规则位于 `routing_engine.py`，关键词、风险权重和安抚话术均可修改。前端不应自行复制一份规则，而应直接显示 API 返回的路由结果。

## 测试

运行数据处理和路由规则测试：

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s .\tests -p "test_*.py" -v
```

接口启动后，先访问 `/api/health`，确认 `models.svm` 为 `true`，再上传一条 WAV 音频测试 `/api/analyze`。

## 路由阈值实验

已有 SVM 和 CNN 预测文件时，可直接运行：

```powershell
..\.venv\Scripts\python.exe .\evaluate_routing_thresholds.py `
  --thresholds "0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90"
```

结果保存在 `results/routing/`：

- `threshold_sensitivity.csv`：各阈值的完整数值；
- `threshold_sensitivity.json`：结构化实验结果；
- `threshold_sensitivity.png`：精确率、召回率、漏转率和误转率曲线。

## 从数据重新训练英文基线 SVM

原始数据准备完毕后，按以下顺序运行：

```powershell
..\.venv\Scripts\python.exe .\prepare_emotion_data.py
```

```powershell
..\.venv\Scripts\python.exe .\verify_emotion_data.py
```

```powershell
..\.venv\Scripts\python.exe .\extract_egemaps.py --workers 4
```

```powershell
..\.venv\Scripts\python.exe .\train_svm.py
```

流程使用 CREMA-D 和 RAVDESS，统一为 16 kHz 单声道，并按说话人划分训练集、验证集和测试集，避免同一说话人跨集合造成数据泄漏。

训练完成后主要生成：

```text
models/svm_egemaps.joblib
results/svm/metrics.json
results/svm/classification_report.csv
results/svm/confusion_matrix.png
results/svm/predictions.csv
```

## CNN 对照实验

训练：

```powershell
..\.venv\Scripts\python.exe .\train_cnn.py --device auto --epochs 50 --batch-size 32 --workers 0
```

单条音频推理：

```powershell
..\.venv\Scripts\python.exe .\predict_emotion_cnn.py ".\example.wav" --device auto
```

CNN 当前用于实验对比，不作为系统默认模型。

## 重新训练中文主模型

中文模型流程为：EmotionTalk数据处理、emotion2vec嵌入提取、类别加权SVM训练。

```powershell
..\.venv\Scripts\python.exe .\prepare_emotiontalk.py
..\.venv\Scripts\python.exe .\extract_emotion2vec.py --device cuda
..\.venv\Scripts\python.exe .\train_emotion2vec_svm.py
```

生成的中文模型为 `models/emotion2vec_svm_zh.joblib`。

## 主要目录

```text
final/
├── api.py                         # 前端调用的 FastAPI 服务
├── route_call.py                  # 单条通话完整流程
├── routing_engine.py              # 关键词融合和路由规则
├── predict_emotion.py             # SVM 单条音频推理
├── predict_emotion_zh.py          # 中文emotion2vec+SVM推理
├── prepare_emotiontalk.py         # EmotionTalk中文数据处理
├── extract_emotion2vec.py         # emotion2vec嵌入提取
├── train_emotion2vec_svm.py       # 中文分类器训练与评估
├── train_svm.py                   # SVM 训练与评估
├── extract_egemaps.py             # eGeMAPS 特征提取
├── prepare_emotion_data.py        # 数据清洗、转换与划分
├── verify_emotion_data.py         # 数据验证
├── emotion_cnn.py                 # CNN 公共模型组件
├── train_cnn.py                   # CNN 训练与评估
├── predict_emotion_cnn.py         # CNN 推理
├── evaluate_routing_thresholds.py # 路由阈值敏感性实验
├── models/                        # 已训练模型
├── results/                       # 实验结果
├── tests/                         # 单元测试
└── data/                          # 数据、元数据与特征
```

## 使用限制

- 当前仅识别中性、愤怒、悲伤、恐惧/紧张四类情绪。
- 中文主模型使用中文对话语料，但EmotionTalk仍不是实际客服录音，真实业务场景可能存在领域偏移。
- 情绪结果只能作为辅助路由信号，不应作为惩罚用户、拒绝服务或高风险自动决策的唯一依据。
- 原始 CREMA-D 和 RAVDESS 音频不建议随作业代码压缩包重复分发，应保留数据来源说明并遵守各数据集许可。

完整交付范围见 `交付文件清单.md`。
