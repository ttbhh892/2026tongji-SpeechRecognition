# 中文语音情绪模型训练

在仓库根目录执行以下 PowerShell 命令。示例使用上一级目录中的虚拟环境。请先将授权获取的 EmotionTalk 音频归档放入 `data/raw/emotiontalk/Audio.tar`。首次提取需要下载或缓存 emotion2vec+ base 权重。

~~~powershell
..\.venv\Scripts\python.exe -m pip install -r requirements/requirements-emotiontalk.txt
..\.venv\Scripts\python.exe training\prepare_emotiontalk.py
..\.venv\Scripts\python.exe training\extract_emotion2vec.py --device cuda
..\.venv\Scripts\python.exe training\train_emotion2vec_svm.py
~~~

没有 CUDA 时将 cuda 改为 cpu。三个脚本依次完成数据分组与重采样、768 维特征提取、线性 SVM 训练与温度校准。训练会更新 models/emotion2vec_svm_zh.joblib 和 results/emotiontalk_svm/，需要保留旧结果时请先备份。

[早期英文基线](legacy/) 独立存放。中文模型无需运行该目录中的脚本。应用启动与离线评估见[项目说明](../README.md)。
