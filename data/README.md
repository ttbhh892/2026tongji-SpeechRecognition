# Speech datasets

## Mandarin model

The deployed classifier uses [EmotionTalk](https://huggingface.co/datasets/BAAI/Emotiontalk). Place the approved archive at data/raw/emotiontalk/Audio.tar and follow the [training guide](../training/README.md). The routing experiments use data/routing_scenarios.csv. See the [local recording results](../results/local_cases/recording-results.csv) for a separate evaluation.

## English baseline

- [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) contains 7,442 WAV files in AudioWAV covering anger, disgust, fear, happiness, neutrality and sadness. The [mirror](https://gitlab.com/cs-cooper-lab/crema-d-mirror) supports sparse Git LFS downloads of audio and documentation. The preprocessing script skips unresolved LFS pointers.
- [RAVDESS](https://zenodo.org/records/1188976) provides 1,440 speech recordings from 24 actors in Audio_Speech_Actors_01-24.zip under CC BY-NC-SA 4.0. Archive MD5 is bc696df654c87fed845eb13823edef8a.

Place CREMA-D WAV files in data/raw/crema_d/kaggle/AudioWAV and extract RAVDESS to data/raw/ravdess/audio_speech. Respect each dataset's license.

### Prepare and verify

Run from the repository root after [environment setup](../README.md#environment-setup).

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py training/legacy/prepare_emotion_data.py
& $py training/legacy/verify_emotion_data.py
~~~

Both datasets retain neutral, angry, sad and fearful speech. Each uses a separate speaker split of approximately 70% training, 15% validation and 15% testing. Conversion produces 16 kHz mono PCM16 WAV files without peak normalization to preserve energy differences. See data/processed/ for audio, metadata.csv, split_speakers.json and statistics.json.

### Extract features and train

~~~powershell
& $py -m pip install -r requirements/requirements-data.txt
& $py training/legacy/extract_egemaps.py --limit 20 --workers 2
& $py training/legacy/extract_egemaps.py --workers 4
& $py training/legacy/train_svm.py
& $py -m backend.algorithms.predict_emotion "sample.wav"
~~~

Replace sample.wav with a local recording. The 20-file trial checks extraction before the full run. The data/features/ directory holds egemaps_features.npz, row-aligned feature_metadata.csv, feature_names.json, egemaps_summary.json and a per-file cache for resuming extraction.

Validation selects the SVM parameters. The final fit combines training and validation samples before test evaluation. The model goes to models/svm_egemaps.joblib and reports go to results/svm/. Single-file inference returns the predicted class, probabilities and confidence. The English baseline uses 0.80 for high confidence and recommends review below 0.50.
