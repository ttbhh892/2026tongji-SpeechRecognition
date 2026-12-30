# EmoRoute 中文客服通话智能路由模拟器

## 项目介绍

当多位用户同时来电时，哪些诉求需要优先处理？EmoRoute 结合用户的语气、转写内容、近期情绪变化和排队时长，给出普通、关注、优先或人工复核建议。坐席可以查看命中的风险词、修正转写、重新评分，并在队列中模拟接听和查看历史记录。

语音分支用 emotion2vec+ base 提取 768 维特征，由线性 SVM 识别中性、愤怒、悲伤和恐惧。文本分支通过 Whisper 转写或读取已有文本，再用词典和否定规则识别风险。当前情绪、文本、趋势和等待时间分别占 35%、35%、20% 和 10%。置信度门控决定声学信号能否计分。例如，高置信度的中性来电仍可因明确投诉而优先处理。

[项目介绍（Word）](docs/EmoRoute客服通话智能路由模拟器项目介绍.docx) · [接口与路由规则](docs/运行与接口说明.md) · [前端开发](frontend/README.md)

## 目录结构

| 目录 | 用途 |
| --- | --- |
| [frontend](frontend/) / [backend](backend/) | 客服界面、服务、队列与路由实验 |
| [backend/algorithms](backend/algorithms/) | 语音推理、情绪趋势、文本风险与分流规则 |
| [requirements](requirements/) | API、训练和数据处理依赖 |
| [training](training/) | 中文数据预处理、特征提取和 SVM 训练 |
| [scripts/evaluation](scripts/evaluation/) | 本地录音评估、案例准备和阈值分析 |
| [training/legacy](training/legacy/) | 早期英文基线与数据下载 |
| [models](models/) / [data](data/) / [results](results/) | 模型、数据说明与实验结果 |
| [docs](docs/) | 项目介绍、架构图与接口说明 |
| [tests](tests/) / [backend/tests](backend/tests/) / [frontend/tests](frontend/tests/) | 数据、后端及前端测试 |

## 环境配置

以下命令适用于 Windows PowerShell。建议使用 Python 3.11、Node.js 22.12 或更高的 22.x 版本、npm 和 Git。CPU 可以运行，使用 NVIDIA GPU 时请确保 PyTorch 与 torchaudio 版本和 CUDA 构建一致。

### 1. 获取代码

已有项目可直接进入包含 README.md、backend 和 frontend 的仓库根目录。首次下载执行以下命令。

~~~powershell
git clone https://github.com/ttbhh892/2026tongji-SpeechRecognition.git
Set-Location 2026tongji-SpeechRecognition
~~~

### 2. 安装依赖并构建页面

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r frontend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
~~~

frontend/requirements.txt 会引入后端和模型依赖。构建前请保留 results 目录中的实验数据。如果已有上级目录的虚拟环境，可跳过创建步骤，并将下文的 $py 设为 "..\.venv\Scripts\python.exe"。

### 3. 准备预训练权重

仓库已包含训练好的中文 SVM，无需下载训练集即可运行。首次执行下面的示例会联网获取语音编码器权重。第二条命令用于缓存 Whisper small，启用自动转写时需要它。

~~~powershell
& $py -m backend.algorithms.predict_emotion_zh frontend/public/cases/0.wav
& $py -c "import whisper; whisper.load_model('small', device='cpu')"
~~~

## 启动方法

完成安装和构建后，每次在仓库根目录运行以下命令。使用上级虚拟环境时，把第一行路径开头的单点改为双点。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
~~~

打开 [客服工作台](http://127.0.0.1:8000/)，选择预设案例或上传 WAV，检查情绪概率、转写和分流建议，再点击“加入客服队列”。[健康检查](http://127.0.0.1:8000/api/health) 可查看模型状态，[接口文档](http://127.0.0.1:8000/docs) 可调试请求。

服务使用单进程管理队列，按 Ctrl+C 停止。修改前端后重新构建。仅开发接口时可把启动模块换成 backend.api:app，避免同时占用 8000 端口。

## 模型训练

仅复现实验或更新模型时需要此步骤。按 [EmotionTalk 数据集](https://huggingface.co/datasets/BAAI/Emotiontalk) 的授权要求获取 Audio.tar，保存到 data/raw/emotiontalk/Audio.tar。沿用上面的 $py 变量，从仓库根目录依次执行。

~~~powershell
& $py training/prepare_emotiontalk.py
& $py training/extract_emotion2vec.py --device cpu
& $py training/train_emotion2vec_svm.py
~~~

1. 预处理脚本将录音转换为 16 kHz 单声道，按会话组划分训练集、验证集和测试集，输出到 data/emotiontalk_processed/。
2. 特征脚本生成 data/emotiontalk_features/emotion2vec_features.npz。GPU 环境可将 cpu 换成 cuda。
3. 训练脚本拟合标准化器和类别加权线性 SVM，按验证集宏平均 F1 选择 C，再用对数损失选择温度。合并训练集和验证集重新拟合后，在测试集上评估。

**重新训练会覆盖 models/emotion2vec_svm_zh.joblib 和 results/emotiontalk_svm/ 下的同名结果。** 如需保留原版，请先备份。更新模型后重启服务。

当前版本使用 11,994 条训练样本、1,498 条验证样本和 1,472 条测试样本。测试准确率为 72.21%，宏平均 F1 为 56.30%。[查看完整指标](results/emotiontalk_svm/metrics.json)。这些结果来自中文对话语料，实际客服场景需要单独验证。

## 测试与评估

~~~powershell
& $py -m unittest discover -s tests
& $py -m unittest discover -s backend/tests
& $py -m unittest discover -s frontend/tests
& $py scripts/evaluation/evaluate_routing_thresholds.py
& $py -m backend.experiments.evaluate_ablation
~~~

前三条运行自动化测试，后两条生成阈值分析和路由消融结果。手工构造的路由场景用于检验规则，无法直接衡量真实坐席的服务效率。系统仅用于辅助分流和教学演示，关键决策应由人工复核。
