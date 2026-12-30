# EmoRoute | Customer Service Call Routing Simulator

## Project overview

EmoRoute helps agents decide which Mandarin-speaking callers need attention first. Record a call, upload a recording or play a sample. The dashboard shows the transcript, highlighted phrases, changes in vocal emotion and the reason for the routing recommendation. Agents can correct the transcript, recalculate the score and review the call history.

[Project overview (Word)](docs/EmoRoute%E5%AE%A2%E6%9C%8D%E9%80%9A%E8%AF%9D%E6%99%BA%E8%83%BD%E8%B7%AF%E7%94%B1%E6%A8%A1%E6%8B%9F%E5%99%A8%E9%A1%B9%E7%9B%AE%E4%BB%8B%E7%BB%8D.docx) · [API and routing reference (Chinese)](docs/%E8%BF%90%E8%A1%8C%E4%B8%8E%E6%8E%A5%E5%8F%A3%E8%AF%B4%E6%98%8E.md) · [Frontend guide (Chinese)](frontend/README.md)

### How a call reaches a queue

1. **Speech.** An emotion2vec+ base encoder extracts a 768-dimensional vector. A linear support vector machine (SVM) classifies speech as neutral, angry, sad or fearful.
2. **Text.** The system uses an existing transcript or transcribes the audio with Whisper. Phrase matching and local negation rules identify issues such as complaints and suspected account theft.
3. **Routing.** Vocal emotion and text risk each account for 35% of the score, recent trends for 20% and waiting time for 10%. Confidence checks control when acoustic evidence contributes. A caller who sounds calm can still receive priority for an explicit complaint.

The simulator supports four queues: standard, attention, priority and manual review. Agents should review consequential decisions.

## Repository structure

| Path | Purpose |
| --- | --- |
| [frontend/](frontend/) | Vue 3 dashboard, audio capture and sample calls |
| [backend/](backend/) | FastAPI endpoints, sessions, queue management and storage |
| [backend/algorithms/](backend/algorithms/) | Inference, trend analysis, text risk and routing |
| [requirements/](requirements/) | Python dependencies for the API, data processing and training |
| [training/](training/) | Mandarin preprocessing, feature extraction and SVM training |
| [training/legacy/](training/legacy/) | Earlier English-language baseline |
| [scripts/evaluation/](scripts/evaluation/) | Recording evaluation and threshold analysis |
| [data/](data/) · [models/](models/) · [results/](results/) | Data instructions, trained classifiers and experiment outputs |
| [docs/](docs/) | Project overview, architecture and API reference |
| [tests/](tests/) · [backend/tests/](backend/tests/) · [frontend/tests/](frontend/tests/) | Data, backend and integration tests |

## Environment setup

These commands use Windows PowerShell. We recommend Python 3.11, Node.js 22.12 or a newer 22.x release, npm and Git. CPU inference is supported. For NVIDIA GPUs, install matching PyTorch and torchaudio builds for your CUDA version.

### 1. Get the source

If you already have a checkout, open PowerShell in the directory containing README.md, backend and frontend. Otherwise, run the following commands.

~~~powershell
git clone https://github.com/ttbhh892/2026tongji-SpeechRecognition.git
Set-Location 2026tongji-SpeechRecognition
~~~

### 2. Install dependencies and build the dashboard

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r frontend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
~~~

The frontend requirements file includes the API and model dependencies. Keep the results directory in place because the frontend build reads experiment data. If your virtual environment is in the parent directory, skip environment creation and use the parent path shown below when setting the Python variable.

~~~powershell
$py = "..\.venv\Scripts\python.exe"
~~~

### 3. Cache the pretrained models

The repository includes the trained Mandarin SVM. You can run the application without downloading the training dataset. The first command tests inference on a sample and downloads the speech encoder if needed. The second caches Whisper small for automatic transcription. Initial downloads require an internet connection.

~~~powershell
& $py -m backend.algorithms.predict_emotion_zh frontend/public/cases/0.wav
& $py -c "import whisper; whisper.load_model('small', device='cpu')"
~~~

## Start the application

Run these commands from the repository root after building the frontend. If you use a parent environment, keep the parent path for the first line.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
~~~

Open the [dashboard](http://127.0.0.1:8000/), select a sample or upload a WAV file, inspect the recommendation and add the call to the queue. Check [service health](http://127.0.0.1:8000/api/health) or explore the [API documentation](http://127.0.0.1:8000/docs).

Use one server process for the queue. Press Ctrl+C to stop it. Rebuild the dashboard after editing frontend source files. For API-only development, replace frontend.server:app with backend.api:app. Run only one service on port 8000.

## Train the Mandarin SVM

This step is optional. Request access to [BAAI EmotionTalk](https://huggingface.co/datasets/BAAI/Emotiontalk) and place Audio.tar at data/raw/emotiontalk/Audio.tar. Use the Python variable from setup and run these commands in order.

~~~powershell
& $py training/prepare_emotiontalk.py
& $py training/extract_emotion2vec.py --device cpu
& $py training/train_emotion2vec_svm.py
~~~

1. Convert audio to 16 kHz mono and split by conversation group. The output goes to data/emotiontalk_processed/.
2. Extract utterance embeddings into data/emotiontalk_features/emotion2vec_features.npz. For GPU extraction, replace cpu with cuda.
3. Fit a standardizer and a class-weighted linear SVM. Select C by validation macro F1 and the calibration temperature by validation log loss. Refit on the combined training and validation sets before evaluating on the test set.

**Training overwrites models/emotion2vec_svm_zh.joblib and matching files in results/emotiontalk_svm/.** Back up any results you need to keep. Restart the server after replacing the classifier.

The dataset split contains 11,994 training, 1,498 validation and 1,472 test utterances. Test accuracy was **72.21%** and macro F1 was **56.30%**. See the [evaluation metrics](results/emotiontalk_svm/metrics.json). Performance on real customer service calls requires separate validation.

## Tests and evaluation

~~~powershell
& $py -m unittest discover -s tests
& $py -m unittest discover -s backend/tests
& $py -m unittest discover -s frontend/tests
& $py scripts/evaluation/evaluate_routing_thresholds.py
& $py -m backend.experiments.evaluate_ablation
~~~

The first three commands run automated tests. The final two evaluate threshold sensitivity and routing rules. Simulated cases measure routing behavior under controlled inputs. They cannot establish how much time agents save in a live call center.

## Team

| Member | Responsibilities |
| --- | --- |
| Zhi’an Tao | Data preparation, emotion recognition and model evaluation |
| Hanyue Zheng | Speech transcription, routing logic and backend services |
| Jingwen Wang | Frontend development, integration and deployment |
