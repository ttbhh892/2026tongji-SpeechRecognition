# Standalone preparation of English speech data

For the full English baseline, follow the [data guide](../../data/README.md). This earlier standalone script uses data/raw/crema_d/kaggle/AudioWAV and data/raw/ravdess/audio_speech.

| Label | ID | CREMA-D | RAVDESS |
| --- | ---: | --- | --- |
| neutral | 0 | NEU | 01 |
| angry | 1 | ANG | 05 |
| sad | 2 | SAD | 04 |
| fearful | 3 | FEA | 06 |

Run from the repository root. The first command checks inputs without writing files. The second processes the audio. Add --overwrite only to regenerate existing audio.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py training/legacy/prepare_emotion_data_standalone.py --dry-run
& $py training/legacy/prepare_emotion_data_standalone.py
~~~

The script splits speakers within each dataset using seed 42 and a 70/15/15 train, validation and test split. Each speaker belongs to one split. The output under data/processed/ contains audio/{train,val,test}/ in 16 kHz mono PCM16 WAV format, metadata.csv, speaker_splits.csv and stats.json.
