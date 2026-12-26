# 中文 CNN 概率校准与风险门控

calibrate_cnn_zh.py 从原始第二版逆频率权重模型提取验证集整句概率，
使用 log(p)/temperature + class_bias 后 softmax 进行校准。
参数在验证集的一部分会话组上拟合，在其余会话组检查 log-loss。
检查集 log-loss 没有改善时保存原始模型（calibration=null），不强行压低恐惧。
只接受检查集改善的候选，且不在检查集上继续优化或反复选方案。
原验证集曾参与模型选择，因此此检查不能视为独立的最终泛化评估。
校准可能改变类别，改善 log-loss 不保证宏平均 F1 或恐惧识别改善。

趋势门控要求最大概率至少 0.65 且领先第二类至少 0.20，
只对获胜类别计算 risk_prior * confidence；中性获胜为零。
零表示没有足够的负面声学证据，不表示用户没有投诉或风险。
单段路由也增加 0.20 概率差门控；文本风险和等待时间仍走现有独立规则。
阈值是初始配置，尚未经校准后的验证实验选择。

在 final 目录按顺序执行：

```powershell
..\.venv\Scripts\python.exe -m py_compile .\cnn_calibration.py .\calibrate_cnn_zh.py .\predict_emotion_cnn.py .\emotion_trend.py .\routing_engine.py
..\.venv\Scripts\python.exe -m unittest discover -s .\tests -p "test_cnn_calibration.py" -v
..\.venv\Scripts\python.exe .\calibrate_cnn_zh.py --device cuda
Get-Content .\results\emotiontalk_cnn_calibrated\calibration_report.json -Encoding UTF8
```

检查 accepted 与 check_log_loss_before/after。无需重训 CNN。
参数和原模型权重一起保存为：
results/emotiontalk_cnn_calibrated/cnn_logmel_zh_calibrated.pt。

验证接受后再运行一次测试集评估（不再次拟合）：

```powershell
..\.venv\Scripts\python.exe .\calibrate_cnn_zh.py --device cuda --evaluate-test --model .\results\emotiontalk_cnn_calibrated\cnn_logmel_zh_calibrated.pt
Get-Content .\results\emotiontalk_cnn_calibrated\metrics.json -Encoding UTF8
```

测试输出包含校准前后 log-loss 和校准后的分类指标。不要根据测试集调校准参数。
对真人录音进行检查：

```powershell
..\.venv\Scripts\python.exe .\predict_emotion_cnn.py "D:\audio\test.wav" --model .\results\emotiontalk_cnn_calibrated\cnn_logmel_zh_calibrated.pt --device cuda
```

确认采用后，可在启动服务的同一窗口临时切换权重：

```powershell
$env:EMOROUTE_CNN_MODEL = 'D:\26autumn\speechrecognition\final\results\emotiontalk_cnn_calibrated\cnn_logmel_zh_calibrated.pt'
..\.venv\Scripts\python.exe -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
```

运行中的旧服务需先 Ctrl+C。清除该变量后恢复原模型：

```powershell
Remove-Item Env:EMOROUTE_CNN_MODEL -ErrorAction SilentlyContinue
```

此时通话页读取实时校准结果，分析页仍显示第二版未校准的历史测试报告。
校准通过验证、完成测试后，再决定是否永久替换分析页指标与默认权重。
风险门控是后端修改，重启即生效；低置信度复核与中置信度关注队列规则不变。
本轮未代运行模型、校准和测试。
