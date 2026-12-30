# EmoRoute API and routing reference

Run commands from the repository root after [setup](../README.md#environment-setup). Examples retain Mandarin inputs and response labels so the risk rules match the original phrases.

## Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs) for request schemas. GET /api/health reports classifier availability and upload limits. GET /api/features reports transcription and streaming support. POST /api/transcribe accepts an audio file and returns a transcript. Set EMOROUTE_WHISPER before starting the service to override the local Whisper checkpoint.

## Analyze a recording

POST /api/analyze accepts multipart/form-data.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/analyze" `
  -F "audio=@frontend/public/cases/0.wav" `
  -F "emotion_model=zh_svm" `
  -F "transcript=我已经等了很久，问题一直没人处理，我要投诉"
```

| Field | Meaning |
| --- | --- |
| audio | Required WAV, FLAC, OGG or AIFF file up to 25 MB |
| emotion_model | zh_svm, the default and only supported model |
| transcript | Optional text used for phrase matching |
| asr | Defaults to false. If true and text is blank, request transcription. Missing weights produce HTTP 503. |
| wait_seconds | Nonnegative finite waiting time for simulation, default 0 |
| medium_threshold, high_threshold | Optional confidence boundaries for the analysis request |

Example response fields

```json
{
  "emotion_model": "zh_svm",
  "emotion_prediction": {
    "emotion": "angry",
    "emotion_zh": "愤怒",
    "confidence": 0.68,
    "probabilities": {
      "neutral": 0.10,
      "angry": 0.68,
      "sad": 0.12,
      "fearful": 0.10
    }
  },
  "transcript": "我要投诉",
  "routing": {
    "route": "priority_queue",
    "route_zh": "优先队列",
    "recommended_agent": "高级专员",
    "confidence_level": "high",
    "urgent": false,
    "keyword_hits": {
      "critical": [],
      "escalation": ["投诉"],
      "dissatisfaction": []
    },
    "contributions": {"emotion": 0.238, "semantic": 0.245, "trend": 0, "waiting": 0},
    "routing_score": 0.483,
    "reasons": ["angry 情绪置信度 68%", "风险表达：投诉", "融合评分 0.483 达到优先门槛"],
    "recommended_script": "我会为您优先安排专员核实并处理。"
  }
}
```

## Sessions and streaming

1. POST /api/calls?model=zh_svm creates a session. Save the returned call_id.
2. Submit each segment to POST /api/analyze with the same emotion_model and call_id and increasing segment_id values. Use end_sec to preserve the original timeline for sampled windows. Omit session fields when rechecking the entire call.
3. GET /api/calls/{call_id} returns segment timing, transcripts, probabilities, confidence and trends.
4. POST /api/calls/{call_id}/end ends a session and can be repeated. Duplicate or overlapping segments, invalid order, mismatched models and appends after closure return 409. Unknown sessions return 404.

For WS /api/stream?model=zh_svm&asr=true, send one self-contained 16 kHz mono PCM16 WAV per binary message. Use four-second segments, within 0.2 to 10 seconds and 320,044 bytes. Results arrive in order. Streaming continues with emotion analysis alone if ASR is disabled or unavailable. Invalid audio closes with 1003. An unsupported origin or model closes with 1008.

## Routing

POST /api/route recalculates a recommendation from a prediction. Optional history contains up to five probability distributions in chronological order. Each distribution must sum to one.

```json
{"emotion_model":"zh_svm","emotion":"angry","confidence":0.9,"transcript":"退款","wait_seconds":150,"history":[]}
```

The score combines current emotion (35%), text risk (35%), recent trend (20%) and waiting time (10%). Each text category counts once. The total text score is capped at one. Local negation rules can suppress a match but may miss sarcasm or reported speech.

The emotion term multiplies confidence by a class coefficient of 0 for neutral, 1 for angry, 0.35 for sad or 0.80 for fearful. For full predictions the acoustic terms require high confidence and a margin of at least 0.20 between the top two probabilities. The trend uses three to five segments with greater weight on recent observations. Sustained worsening adds 0.15 up to one. Improvement or fluctuation halves the trend score. Missing terms contribute zero. Waiting time reaches its maximum at 300 seconds.

Apply these checks in order for the deployed Mandarin model.

| Condition | Queue |
| --- | --- |
| Confidence below 0.40 | Manual review, with an urgent flag for critical language |
| Critical language | Priority |
| Remaining confidence below 0.65 | Attention |
| Combined score at least 0.47 or text risk at least 0.70 | Priority |
| Combined score at least 0.10 | Attention |
| Remaining calls | Standard |

## Shared queue

POST /api/queue/join accepts an analysis and returns a ticket ID. Repeating the same call ID and content returns the existing record. The server measures elapsed waiting time and recalculates routing.

```json
{
  "call_id": "demo-001",
  "source": "退款进度咨询",
  "emotion_model": "zh_svm",
  "emotion": "angry",
  "confidence": 0.9,
  "transcript": "申请退款",
  "points": [{"time": 4, "values": {"neutral": 0.1, "sad": 0, "angry": 0.9, "fearful": 0}}]
}
```

| Endpoint | Behavior |
| --- | --- |
| GET /api/queue | Returns waiting, serving, counts and revision |
| PUT /api/queue/{id} | Updates a waiting ticket with a full analysis for the same call |
| DELETE /api/queue/{id} | Withdraws a waiting call |
| POST /api/queue/{id}/accept | Assigns an agent using a body such as {"agent":"A-01"} |
| POST /api/queue/{id}/finish | The assigned agent submits the same ID to finish |
| WS /api/queue/stream | Sends a full snapshot on connection, on changes and every 15 seconds while idle |

Each agent can serve one caller at a time and each caller can have one agent. Conflicts return 409, missing tickets 404 and invalid parameters 422. The active limit is 128 waiting and serving tickets combined. The service caches 512 recently closed or withdrawn IDs and uses SQLite for persistent deduplication. Ending a recording does not finish an agent session.

## Storage and history

FastAPI creates data/emoroute.sqlite3 during startup. Use a single worker with lifespan enabled. Set EMOROUTE_DB before launch to select a different file.

```powershell
$env:EMOROUTE_DB = "D:\2026tongji-SpeechRecognition\data\demo.sqlite3"
.\.venv\Scripts\python.exe -m uvicorn frontend.server:app --host 127.0.0.1 --port 8000
```

GET /api/history?limit=15&offset=0&q=demo searches call IDs, ticket IDs and transcripts, newest first. The maximum page size is 100. GET /api/history/{call_id} includes segments, routing events and queue status.

Agent IDs simulate concurrency and provide no authentication. Connected users can read transcripts, which persist in plain text. Use authorized recordings on a local server and keep the database and its journal files private.
