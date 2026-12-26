# 中文 CNN 使用方法

当前部署使用第二版逆频率权重中文 CNN（未校准）：
models/cnn_zh_v2_inverse/cnn_logmel_zh.pt，分析结果来自
results/emotiontalk_cnn_v2_inverse/（准确率 66.85%，macro-F1 51.04%）。
启动前需清除 EMOROUTE_CNN_MODEL 环境变量，避免覆盖默认权重路径。
第一版与校准版文件保留用于对比；新增风险门控保持启用。

中文 SVM 和中文 CNN 均使用 EmotionTalk 的四类标签及既有分组划分。
CNN 从 16 kHz 音频提取 64 维 log-Mel 频谱，通过 TemporalEmotionCNN
学习时间变化；不读取转写文本，不使用英文权重初始化。
训练复用类别加权交叉熵、波形增强、SpecAugment、学习率调度和验证集
macro-F1 早停。测试集只在训练结束后评估，不用于选最佳轮次。

以下命令在 final 目录执行，每条单独执行。

```powershell
..\.venv\Scripts\python.exe -m pip install -r .\requirements-cnn.txt
..\.venv\Scripts\python.exe .\train_cnn_zh.py --device cuda --epochs 60 --batch-size 32 --patience 12 --workers 0
```

CPU 环境将 cuda 改为 cpu；显存不足时将 batch-size 改为 16 或 8。
现有 data/emotiontalk_processed/metadata.csv 和对应音频必须完整保留。
无需重新下载数据或提取 emotion2vec 特征。

输出：

- models/cnn_logmel_zh.pt：最佳验证轮次的中文权重。
- results/emotiontalk_cnn/metrics.json：总体及各类别测试指标。
- results/emotiontalk_cnn/predictions.csv：测试逐条预测。
- results/emotiontalk_cnn/confusion_matrix.png：混淆矩阵。
- results/emotiontalk_cnn/：训练历史及曲线。

单条预测和完整路由：

```powershell
..\.venv\Scripts\python.exe .\predict_emotion_cnn.py "D:\audio\test.wav" --model .\models\cnn_logmel_zh.pt --device cuda
..\.venv\Scripts\python.exe .\route_call.py "D:\audio\test.wav" --emotion-model zh_cnn --transcript "我等了很久，请帮我处理" --device cuda
```

前端接入：

```powershell
npm --prefix .\frontend run build
..\.venv\Scripts\python.exe -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000/ ，通话页面只提供中文 SVM、中文 CNN。
中文 CNN 没有预计算的演示结果，选择预设音频时通过后端实际预测。
通话页和分析页均只展示中文 SVM、中文 CNN，API 也只接受 zh_svm、zh_cnn。
分析页直接读取 results/emotiontalk_cnn/metrics.json 展示中文 CNN 的
准确率、F1、混淆矩阵和各类别表现；修改实验结果后需重新构建前端。
旧英文预设和英文扰动实验展示组件已删除。历史训练脚本、权重和实验文件
不参与当前系统，用于保留已有研究记录。

中文 CNN 的路由门槛 0.40/0.70 暂为初始值，训练后应使用独立验证数据
确定；softmax 分数未独立校准，不能解释成已保证的正确率。
CNN 是否优于预训练 emotion2vec + SVM，需要比较同一测试集的宏平均 F1、
愤怒召回率及真人客服录音结果，不能由网络类型直接保证。

按用户要求，本次只编写代码，训练、运行与测试由用户执行。建议运行：

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s .\tests -p "test_*.py" -q
..\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -p "test_*.py" -q
..\.venv\Scripts\python.exe -m unittest discover -s .\frontend\tests -p "test_*.py" -q
```
