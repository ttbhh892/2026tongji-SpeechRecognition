# EmoRoute 客服通话情绪路由模拟器

EmoRoute 是一个面向客服通话场景的语音情绪识别与智能路由原型。系统从录音中识别中性、愤怒、悲伤、恐惧/紧张四类情绪，再结合模型置信度和可选的转写文本关键词，将通话分配到普通队列、关注队列、优先队列或人工复核，并给出可解释的路由原因和推荐安抚话术。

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

没有转写文本时，语义分为零。命令行支持手动传入文本，后端接口还支持 Whisper 自动转写。

### 仅进行情绪识别

```powershell
..\.venv\Scripts\python.exe .\predict_emotion.py ".\example.wav"
```

返回情绪类别、四类概率、置信度等级以及是否建议人工关注。

## 通话会话与情绪趋势

每个 WebSocket 连接对应一通电话。每段分析结果包含 `call_id`、从 1 开始的 `segment_id`、`end_sec`、`emotion_risk` 和 `trend`。正常断开或异常关闭都会结束会话，重新连接会创建新会话。

按文件分段提交时，依次调用以下接口。

1. `POST /api/calls?model=svm` 创建会话，保存返回的 `call_id`。可选模型为 svm、cnn、zh_svm。
2. `POST /api/analyze` 在音频表单中附加相同的 `emotion_model`、`call_id` 和递增的 `segment_id`。默认连续计时，抽样窗口可用 `end_sec` 指定原录音中的结束秒数。每段可提供文本或使用 `asr=true`。整段复核时省略会话字段，避免重复计数。
3. `GET /api/calls/{call_id}` 查询起止时间、状态、分段转写、情绪概率、置信度、时间范围及趋势。
4. `POST /api/calls/{call_id}/end` 结束会话，可重复调用。编号重复、乱序、时间重叠、模型不匹配或向已结束的会话追加片段会返回 409。未知或已清理的会话返回 404。

单段风险为四类概率与风险权重的加权和，中性 0、悲伤 0.35、紧张 0.8、愤怒 1。最近最多 5 段从旧到新按 1 到 n 加权平均得到 `trend.score`，`delta` 为窗口末段减首段的风险差。该分值描述近期情绪风险，满足片段数量与置信度要求后参与融合。

不足 3 段时返回“片段不足”。首尾变化至少 0.15、反向波动不超过 0.05，且倒数第二段相对首段已有至少 0.05 的同向变化，才判定“持续恶化”或“逐渐缓和”。其余情况按最近 3 段均不低于 0.65、窗口极差至少 0.15、其他情况依次判为“持续负面”“短暂波动”“平稳”。这些初始阈值尚待中文客服测试集校准。

仅限本地单进程演示。活动会话缓存在内存中，片段与路由同步写入 SQLite，不留存音频。最多 128 个会话，每通最多 300 段。空闲 30 分钟后在后续访问时清理，容量不足时优先淘汰最早结束的会话。清理缓存不删除历史记录，重启后通过历史接口查询。查询包含转写文本，未配置身份认证，请仅监听本机。

## 启动后端 API

在仓库根目录使用项目虚拟环境安装 `requirements-api.txt`。Whisper 按 small、base、tiny 的顺序读取 `~/.cache/whisper/` 下的本地 .pt 文件，也可在启动前设置 `$env:EMOROUTE_WHISPER` 指定权重路径。首次转写时才加载模型。

- `GET /api/features` 返回布尔字段 `asr` 和 `stream`，用于检查 Whisper 包和权重是否存在、分段接口是否启用。
- `POST /api/transcribe` 以 multipart 字段 `audio` 上传录音，返回 `{"transcript":"..."}`。没有可用权重时返回 503。
- `WS /api/stream?model=svm&asr=true` 每条二进制消息发送独立的 16 kHz 单声道 PCM16 WAV，建议 4 秒，支持 0.2 至 10 秒，最大 320044 字节。按片段顺序返回与分析接口一致的 JSON。关闭 ASR 或缺少权重时仅分析情绪。浏览器来源须为本机或同主机。错误音频关闭码为 1003，来源或模型不符为 1008。
- `frontend.server:app` 兼容原启动命令，并在存在 `frontend/dist` 时提供静态页面。

启动服务：

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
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
| `asr` | 否 | 默认为 false。设为 true 且未提供非空文本时自动转写，缺少模型时返回 503 |
| `wait_seconds` | 否 | 已排队秒数，默认 0，须为非负有限数 |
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
    "route": "priority_queue",
    "route_zh": "优先队列",
    "recommended_agent": "高级专员",
    "confidence_level": "high",
    "urgent": false,
    "keyword_hits": {
      "critical": [],
      "escalation": ["投诉"],
      "dissatisfaction": []
    },
    "contributions": {"emotion": 0.238, "semantic": 0.245, "trend": 0, "waiting": 0},
    "routing_score": 0.483,
    "reasons": ["angry 情绪置信度 68%", "风险表达：投诉", "融合评分 0.483 达到优先门槛"],
    "recommended_script": "我会为您优先安排专员核实并处理。"
  }
}
```

示例数值只用于说明字段结构，以实际模型输出为准。

## 路由规则

语义规则位于 `semantic_risk.py`。紧急安全、投诉升级、退款、等待、质问、不满分别计 1、0.70、0.35、0.35、0.40、0.35。同一类只计一次，各类相加最高 1。直接否定的风险词不计分，例如“我不是要投诉”。“是不是诈骗”“不是我花的”仍按安全风险处理。命中位置 `keyword_spans` 为当前转写中按 Unicode 字符计的左闭右开区间。规则仅处理常见措辞，不能可靠判断反讽、复杂否定或转述。

`routing_engine.py` 根据情绪模型的置信度分档。默认中档下限为 0.40，高档下限分别为 SVM 0.50、中文 SVM 0.65、CNN 0.70。恰好等于门槛时进入更高一档。这里的置信度来自情绪识别，与 ASR 转写准确率无关。

| 条件（按优先顺序） | 去向 |
| --- | --- |
| 低置信度 | 人工复核，紧急语义额外标记为紧急 |
| 中、高置信度且命中紧急安全表达 | 优先队列 |
| 其余中置信度 | 关注队列 |
| 高置信度且融合分 ≥ 0.47 或高置信度且语义分 ≥ 0.70 | 优先队列 |
| 其余高置信度且融合分 ≥ 0.10 | 关注队列 |
| 其余 | 普通队列 |

### 多信号融合

`fusion_score = 0.35 × 情绪 + 0.35 × 语义 + 0.20 × 趋势 + 0.10 × 等待`。四项加权贡献见 `contributions`。通常 `routing_score` 等于融合分，紧急安全表达单独置为 1 并标记 `urgent`，低置信度仍走紧急人工复核。推荐坐席见 `recommended_agent`。这些权重与分界值属于演示初值，尚未经过独立中文测试集校准。

- 情绪取预测类别风险权重乘置信度。只有当前情绪达到高置信度门槛时，情绪和趋势才计分。
- 语义取上述规则分。文本中的“等了两天”属于语义信号，不会修改实际排队时间。
- 最近至少 3 段时采用趋势分。持续恶化增加 0.15，最高 1。逐渐缓和或短暂波动时减半。没有历史时趋势贡献为 0，不重新分配权重。
- 等待取 `min(wait_seconds / 300, 1)`，从加入队列开始计算。命令行参数为 `--wait-seconds`。

通过 `POST /api/route` 提交 JSON 可复用预测结果重算，无需再次处理音频。该模拟接口按模型默认置信度门槛判断，`history` 可省略，或按时间先后传入最近至多 5 段的四类概率，每段概率之和应为 1。

```json
{"emotion_model":"svm","emotion":"angry","confidence":0.9,"transcript":"退款","wait_seconds":150,"history":[]}
```

该例从刚入队时的 0.4375 分（关注）升至 0.4875 分（优先）。队列服务采用后端计时，忽略客户端传入的等待秒数和路由结论。

## 动态客服队列

使用单进程启动 `frontend.server:app` 后，打开两个独立的浏览器窗口（可用普通窗口和隐私窗口），确认队列页显示两个不同的坐席编号。首次启动时在线队列为空，后续启动会恢复未处理的队列。选择预设案例并加入队列，在另一个窗口查看同步结果。校正原通话的转写并重新分析后，点击“更新排队结果”可保留入队时间并重新分配队列。接入后等待时间冻结，原坐席结束通话后可继续接待。尚未接入的通话可从详情中撤回。

| 接口 | 用途 |
| --- | --- |
| `POST /api/queue/join` | 提交分析结果，返回票号 `id`。相同 `call_id` 和内容重复提交返回同一条记录 |
| `GET /api/queue` | 查询等待列表 `waiting`、接待列表 `serving`、四队列计数 `counts` 和操作版本 `revision` |
| `PUT /api/queue/{id}` | 使用同一通话编号及完整的新分析结果更新等待记录 |
| `DELETE /api/queue/{id}` | 撤回尚未接入的通话 |
| `POST /api/queue/{id}/accept` | 坐席接入，请求体为 `{"agent":"A-01"}` |
| `POST /api/queue/{id}/finish` | 同一坐席提交相同编号，结束通话并移出接待列表 |
| `WS /api/queue/stream` | 浏览器连接后立即收到全量快照，变更时推送，空闲时每 15 秒刷新一次 |

入队及更新请求示例，`points` 按时间递增，最多 300 段。最近 5 段用于计算趋势。在线模拟只需要情绪预测、文本和趋势数据，不传音频。

```json
{
  "call_id": "demo-001",
  "source": "退款进度咨询",
  "emotion_model": "svm",
  "emotion": "angry",
  "confidence": 0.9,
  "transcript": "申请退款",
  "points": [{"time": 4, "values": {"neutral": 0.1, "sad": 0, "angry": 0.9, "fearful": 0}}]
}
```

后端每次读取或推送快照时用单调时钟计算等待时长，以紧急标记、队列等级（优先、复核、关注、普通）、风险评分、等待时长及入队顺序排序。时间本身只会增加等待分，更正分析结果可令等级降低。版本号计入队、更新、接入、撤回、结束及实际发生的队列等级变化。

每个坐席同时接待一通，每通只能有一个坐席。状态或编号冲突返回 409，找不到票号返回 404，参数不合法返回 422。等待和接待合计最多 128 条，内存缓存最近 512 个已结束或撤回的编号，数据库会继续按通话编号去重。队列与语音分段会话独立，结束录音不等于结束坐席接待。

排队和接待记录写入 SQLite，刷新网页和重启后端都可恢复。坐席编号保存在标签页的 sessionStorage 中，关闭前请结束接待。坐席编号用于模拟并发冲突，不提供身份认证。所有连接者都能读取转写文本，仅限本机、授权样本演示。

## SQLite 持久化与通话历史

启动 FastAPI 时自动创建 `data/emoroute.sqlite3`，无需另装数据库服务。使用 Python 标准库 sqlite3。仅支持单进程单 worker，启动时需要启用 FastAPI lifespan（默认开启）。可在启动前指定其他数据库文件，例如：

```powershell
$env:EMOROUTE_DB = "D:\2026tongji-SpeechRecognition\data\demo.sqlite3"
.\.venv\Scripts\python.exe -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
```

| 表 | 保存内容 |
| --- | --- |
| `calls` | 通话编号、来源、模型、时间、录音状态、整段转写与预测 |
| `segments` | 片段编号、时间范围、转写、置信度、情绪概率、趋势和决策 |
| `routing_records` | 按时间记录分析、排队、调整、接入和结束时的评分与依据 |
| `queue_records` | 票号、排队时间、分析依据、状态、坐席、接入时等待秒数 |

- `GET /api/history?limit=15&offset=0&q=退款` 返回总数和分页列表，按开始时间倒序排列。搜索支持通话编号、票号、整段或片段转写。单页最多 100 条。
- `GET /api/history/{call_id}` 查询详情，包括分段结果、历次路由事件和队列状态。录音状态与排队状态相互独立。
- `POST /api/analyze` 独立整段分析会返回新的 `call_id`。复核已有录音时可提交 `summary_id` 绑定其通话编号，避免生成重复的整段记录。不要与片段字段 `call_id`、`segment_id` 混用。
- 重新启动后，未正常结束的录音标记为 `interrupted`，不续接原音频流。等待中的电话从原入队时间继续计算，停机时间也计入。接待中的电话保留原坐席与冻结的等待时长，已结束或撤回的电话只保留在历史中。
- 数据库包含明文转写，默认持续保留。使用已授权的演示数据，不要对外开放服务或分发数据库文件。默认 SQLite 文件及其日志已加入 Git 忽略规则。测试使用独立的临时文件。

## 测试

运行数据处理和路由规则测试：

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s .\tests -p "test_*.py" -v
```

接口启动后，先访问 `/api/health`，确认 `models.svm` 为 `true`，再上传一条 WAV 音频测试 `/api/analyze`。

## 多信号消融与系统测试

查看 [实验报告](results/routing/REPORT.md)、[对比图](results/routing/ablation.png) 与 [逐例决策](results/routing/ablation_decisions.csv)。数据分析页新增模拟场景对比、两项独立的门槛实验及音频扰动结果。前端读入构建时的 JSON，重新计算后需重新构建。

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
