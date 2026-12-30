# EmoRoute web client

The Vue 3 and TypeScript dashboard uses Vue Router, ECharts and the Web Audio API. Run commands from the repository root. See [environment setup](../README.md#environment-setup) for Python and Node.js requirements.

## Preview the interface

Keep the results directory available during the build. Start Vite with the following commands.

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open the address printed by Vite, usually http://localhost:5173. Without a backend, the dashboard can play synthetic calls, show saved predictions and simulate a local queue. New recordings and uploads require a backend for inference. Offline queue entries stay in the browser and do not merge into the shared queue.

## Run the full application

Install matching builds of torch and torchaudio when using CUDA. Use trusted weights and allow network access for the initial downloads.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r frontend/requirements.txt
.\.venv\Scripts\python.exe -m backend.algorithms.predict_emotion_zh frontend/public/cases/0.wav
.\.venv\Scripts\python.exe -c "import whisper; whisper.load_model('small', device='cpu')"
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/. Repeat only the final command on subsequent launches. Rebuild after changes to the frontend. For development, run Vite alongside backend.api:app on port 8000. Vite proxies HTTP and WebSocket traffic. Only one API process should listen on that port.

## Try the dashboard

1. Play the synthetic refund, account security and plan inquiry examples. The saved neutral predictions illustrate how the same vocal label can lead to different routing outcomes. Recorded cases require the backend.
2. Record up to ten minutes in Chrome or Edge on localhost, 127.0.0.1 or HTTPS. The browser sends four-second windows, flushes a final segment of at least 0.2 seconds and waits up to eight seconds for pending results. It falls back to whole-file analysis if streaming fails.
3. Upload a WAV, FLAC, OGG, AIFF or AIF file up to 25 MB. The browser samples up to eight windows for trends and uses the full recording for transcription. If decoding fails in the browser, only whole-file analysis may be available. Use the pencil and checkmark to correct the transcript and rescore.
4. Inspect the trend after three segments. Join the queue, then open another browser profile to simulate a second agent. Finish the call before closing the tab. A ticket may carry an urgent flag while awaiting manual review.
5. Search call history by call ID, ticket ID or transcript. Online history survives restarts. The analytics view reads metrics.json and predictions.csv from results/emotiontalk_svm/. The share below 0.40 measures low confidence, not completed reviews.

## Backend and troubleshooting

See the [API reference](../docs/API-Reference.md) for endpoints and queue behavior. The health endpoint checks file availability. Test inference with a recording to confirm that the encoder loads.

- Whisper searches ~/.cache/whisper/ for small.pt, base.pt and tiny.pt in that order. Set EMOROUTE_WHISPER to a checkpoint path before startup to override it. Enter text manually if weights are unavailable.
- After caching the encoder, set FUNASR_MODELSCOPE_LOCAL_ONLY to 1 for local loading with the supported ModelScope cache. Initial model loading can delay the first result.
- If esbuild reports EBUSY on Windows, release the file lock and retry. If openSMILE reports an encoding error, use an ASCII-only environment path.

## Checks and maintenance

```powershell
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m pip install httpx
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s frontend/tests -v
```

After updating the classifier or rules, run the following command, inspect the generated snapshots and rebuild the client.

~~~powershell
.\.venv\Scripts\python.exe -m frontend.generate_cases
~~~
