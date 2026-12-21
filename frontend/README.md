# EmoRoute 前端与本地联调

Vue 3、TypeScript、Vue Router、ECharts 与 Web Audio API。下列命令在仓库根目录的 PowerShell 中执行。默认服务只监听本机。

## 预览前端页面

需要 Node.js 20.19 或以上版本、npm。保留仓库的 `results/` 目录，构建时会读取其中的实验数据。

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

打开 Vite 打印的地址，通常是 http://localhost:5173 。不启动 Python 也可以播放预设案例、切换模型查看预计算结果、模拟接入和查看实验。此时上传、录音可在当前页预览，无法做新的推理。

## 完整运行

需要 Python 3.11 至 3.13。建议将虚拟环境放在仓库根目录下，这样 openSMILE 可以通过相对路径读取配置。安装依赖与首次下载 emotion2vec 和 Whisper 需要网络。只应使用可信的模型权重。已有 GPU 版 PyTorch 时，请使用相同版本和 CUDA 构建的 torchaudio。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r frontend/requirements.txt
.\.venv\Scripts\python.exe predict_emotion_zh.py frontend/public/cases/0.wav
.\.venv\Scripts\python.exe -c "import whisper; whisper.load_model('small', device='cpu')"
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000/ 。已安装依赖并完成构建后，只需重复最后一行。修改前端源码后重新构建并刷新浏览器。开发时也可以将 Python 服务和 Vite 一起运行，由 Vite 代理 HTTP 和 WebSocket。不要同时在 8000 端口运行两个 API 服务。

- 两个入口共享同一个 FastAPI 应用。使用 `api:app` 启动后端，使用 `frontend.server:app` 可同时托管已构建的前端。
- 中文 SVM 使用仓库中的 `models/emotion2vec_svm_zh.joblib` 和 ModelScope 的 `iic/emotion2vec_plus_base`（权重约 1.12 GB）。首次运行上面的单文件测试会加载这个模型，无需下载训练集。确认成功后，在使用同一缓存的 PowerShell 中可设置 `$env:FUNASR_MODELSCOPE_LOCAL_ONLY='1'` 以便离线运行（本机验证版本为 FunASR 1.4.30）。健康检查只检查分类器文件，判断实际可用性请提交音频。
- 默认优先查找 `~/.cache/whisper/small.pt`，再依次查找 `base.pt` 和 `tiny.pt`。可在启动前设置 `$env:EMOROUTE_WHISPER='D:\models\base.pt'`。未配置权重时可手动转写。首次使用需等待模型加载，普通电脑可能无法跟上每个片段的录制速度。
- 麦克风需要 localhost、127.0.0.1 或 HTTPS，推荐 Chrome 或 Edge。只使用授权录音。使用联调入口时，音频在本机推理，在线队列由后端单进程保存，刷新浏览器后仍可查询，后端重启后从 SQLite 恢复。
- Windows 下若 npm 安装遇到 esbuild 的 EBUSY，请等待占用释放后重试。若 openSMILE 仍提示 ASCII 编码错误，请在仅含英文和数字的目录创建虚拟环境。

## 演示顺序

1. 在实时通话页播放“退款进度投诉”。默认使用中文 SVM，可切换英文 SVM 与英文 CNN。预设文字是合成语音的原文，初始结果是模型快照。点击“重新分析”会提交实际音频与页面上的文字。打开浏览器开发者工具的网络面板，检查 `/api/analyze` 的请求与响应中 `emotion_model` 是否均为所选模型。
2. 切换 CNN，依次选择“套餐续费咨询”“退款进度投诉”“账户安全求助”。当前 CNN 快照分别进入关注、关注、优先队列。账户安全案例同时标为紧急。点击“加入客服队列”，到客服队列页筛选、查看详情、模拟接入并点击“结束通话”。
3. 点击“开始录音”，连续说话约 12 秒。每 4 秒提交一次片段，点击“结束录音”后对整段音频重新分析。也可上传 WAV、FLAC、OGG、AIFF 或 AIF，单文件最多 25 MB。浏览器不能解码的格式可能仅能整段分析。点击转写区铅笔修改错词，再点击对勾触发重新分析。
4. 数据分析页可切换模型和拖动升级阈值。阈值只改变实验展示，不改变在线路由。测试集的愤怒与恐惧/紧张样本作为升级目标。人工关注比例按置信度低于 0.40 的样本占比计算，和实际人工复核完成率不同。

5. 在“通话历史”页搜索通话编号、票号或转写关键词，点击“详情”查看各个片段和路由事件。重启后端后可以继续查看。离线演示队列不会写入历史。

## 与后端对接

| 接口 | 约定 |
| --- | --- |
| GET /api/health | 检查模型文件与上传限制 |
| POST /api/analyze | multipart 字段 audio、emotion_model、transcript，默认使用各模型的门槛 |
| GET /api/features | 返回 asr 和 stream 是否可用 |
| POST /api/transcribe | multipart 字段 audio，返回 transcript |
| WS /api/stream?model=zh_svm&asr=true | 每条二进制消息是独立的 16 kHz 单声道 16 位 PCM WAV，每段返回一条与 analyze 同结构的 JSON |

- 录音上限 10 分钟。每次实时连接独立记录通话，停止时会补发至少 0.2 秒的尾段并最多等候 8 秒。通道中断时回退为整段分析。上传文件通过 `/api/calls` 建立会话，最多抽取 8 个窗口分析情绪，转写仍使用整段音频。趋势栏从第 3 段开始展示近期情绪风险，悬停可查看通话编号。分段和整段复核均使用后端融合评分。
- 路由结果与风险词直接取自后端，每条通话仅对应一个队列，紧急标记可与人工复核同时出现。打开队列页后通过 `/api/queue/stream` 获取全量快照，变更时立即更新，空闲时每 15 秒重算等待分。通道断开后尝试 HTTP 查询并自动重连。坐席编号在当前标签页刷新后保留，请在关闭前结束接待。接口和请求体详见仓库根目录 README 的“动态客服队列”。
- 三条预设由同一 Windows 中文语音合成，未包含真实用户信息。中文 SVM 均预测为中性，但文本和趋势使退款投诉、账户安全进入优先队列，套餐咨询进入普通队列。预设用于验证流程。比较模型时，请用同一批未参与训练的真人录音。未连接过后端时可使用离线队列，离线数据不会上传或自动合并到共享队列。
- 中文 SVM 对应 `zh_svm` 与 `results/emotiontalk_svm/`，英文 SVM 和 CNN 分别对应 `svm` 与 `cnn`。实验页从各自目录的 `metrics.json`、`predictions.csv` 以及 `results/routing/threshold_sensitivity.json` 读取结果。中文模型在 EmotionTalk 测试集上的准确率为 72.21%，Macro-F1 为 56.30%。不同测试集的分数不宜直接排名。

## 检查与维护

```powershell
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m pip install httpx
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s frontend/tests -v
```

模型或路由规则更新后，在根目录执行 `.\.venv\Scripts\python.exe -m frontend.generate_cases` 重算案例快照。只更新中文模型可追加 `--model zh_svm`。核对变更后重新构建。
