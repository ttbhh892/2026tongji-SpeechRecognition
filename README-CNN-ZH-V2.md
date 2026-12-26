# 中文 CNN 第二版

当前在线项目已接入逆频率权重版本（class-weight-power=1），最佳第 29 轮。
API 与 route_call.py 的 zh_cnn 使用 models/cnn_zh_v2_inverse/cnn_logmel_zh.pt。
分析页与关注比例读取 results/emotiontalk_cnn_v2_inverse/ 下的指标与预测。
测试准确率 66.85%，macro-F1 51.04%。第一版保留为历史对照。
重新构建前端并重启服务后生效；发布项目需同时携带上述模型和结果目录。

仍采用 log-Mel + 时间 CNN。现有音频和 metadata.csv 可直接复用。

改动：

- 类别权重指数可调：0 为无权重，0.5 为平方根逆频率，1 为原方案。
  权重只从训练集统计，默认 0.5，减轻少数类别过度补偿。
- 验证、测试及部署均使用 4 秒窗口、50% 重叠、窗口 softmax 概率平均。
  训练继续采用随机裁剪、波形增强和 SpecAugment。
- 默认学习率 0.0003、标签平滑 0.02。多个改动一起变化时不能将收益
  单独归因于类别权重，权重比较应在同一套第二版配置下进行。
- 每轮记录四类验证召回率及预测数量，便于观察恐惧误报。
- 验证损失改为整句聚合概率的未加权负对数似然，与加权训练损失口径不同。
- 输出独立保存，页面和在线 API 当前继续使用第一版权重。

在 final 目录执行。GPU 不可用时将 cuda 换成 cpu。

```powershell
..\.venv\Scripts\python.exe .\train_cnn_zh.py --device cuda --epochs 60 --patience 12 --workers 0 --skip-test
```

默认权重输出 models/cnn_zh_v2/cnn_logmel_zh.pt，验证汇总输出
results/emotiontalk_cnn_v2/validation_summary.json；training_history.csv
和训练曲线也在该目录。默认未提取或微调 emotion2vec。

可选对照（不评估测试集，各自保存在独立目录）：

```powershell
..\.venv\Scripts\python.exe .\train_cnn_zh.py --device cuda --epochs 60 --patience 12 --class-weight-power 0 --models-dir .\models\cnn_zh_v2_none --results-dir .\results\emotiontalk_cnn_v2_none --skip-test
..\.venv\Scripts\python.exe .\train_cnn_zh.py --device cuda --epochs 60 --patience 12 --class-weight-power 1 --models-dir .\models\cnn_zh_v2_inverse --results-dir .\results\emotiontalk_cnn_v2_inverse --skip-test
```

以验证宏平均 F1 选择版本，同时观察每类指标。不要根据测试集反复选择配置。
默认第二版的测试命令如下；如果选了其他权重方案，需要同时修改两个目录。

```powershell
..\.venv\Scripts\python.exe .\train_cnn_zh.py --device cuda --evaluate-only --models-dir .\models\cnn_zh_v2 --results-dir .\results\emotiontalk_cnn_v2
```

此命令读取最佳权重的窗口长度、mel 维度、dropout，跳过训练并生成
metrics.json、predictions.csv、confusion_matrix.png。不覆盖已有训练历史。
与第一版比较时注意评估窗口协议已变化，因此属于系统方案比较。

单条录音测试：

```powershell
..\.venv\Scripts\python.exe .\predict_emotion_cnn.py "D:\audio\test.wav" --model .\models\cnn_zh_v2\cnn_logmel_zh.pt --device cuda
```

代码检查与分窗聚合测试（本次未代用户执行）：

```powershell
..\.venv\Scripts\python.exe -m py_compile .\train_cnn.py .\train_cnn_zh.py .\predict_emotion_cnn.py
..\.venv\Scripts\python.exe -m unittest discover -s .\tests -p "test_cnn_window_aggregation.py" -v
```

待验证、测试和真人录音效果确认后，再将选定权重及报告接入在线系统。
新的 softmax 置信度尚未独立校准，原路由阈值需要重新验证。
