# Training the Mandarin emotion classifier

Run these commands from the repository root in PowerShell. Follow the [environment setup](../README.md#environment-setup) first. Obtain authorized access to [EmotionTalk](https://huggingface.co/datasets/BAAI/Emotiontalk) and place Audio.tar in data/raw/emotiontalk/. The first extraction may download emotion2vec+ base.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements/requirements-emotiontalk.txt
& $py training/prepare_emotiontalk.py
& $py training/extract_emotion2vec.py --device cpu
& $py training/train_emotion2vec_svm.py
~~~

For a virtual environment one level above the repository, use ..\.venv\Scripts\python.exe. Replace cpu with cuda for a compatible GPU.

| Stage | Output |
| --- | --- |
| Convert to 16 kHz mono and split by conversation group | data/emotiontalk_processed/ |
| Extract 768 features per utterance | data/emotiontalk_features/emotion2vec_features.npz |
| Fit, calibrate and evaluate the linear SVM | models/emotion2vec_svm_zh.joblib and results/emotiontalk_svm/ |

Back up existing outputs before retraining. Restart the server to load the new classifier. The [legacy English baseline](legacy/) is independent of the Mandarin model.
