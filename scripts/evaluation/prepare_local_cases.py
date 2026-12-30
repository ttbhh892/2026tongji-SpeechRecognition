"""Generate Whisper transcripts and browser WAVs for selected evaluation IDs."""
import json
import shutil

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.services.asr_service import transcribe

out = Path(__file__).resolve().parents[2] / "results/local_cases"
items = json.loads((out / "scores.json").read_text(encoding="utf8"))
cases = []
for index in map(int, sys.argv[1:]):
    wav = out / f"{index}.wav"
    text = transcribe(wav)
    print(index, text, flush=True)
    cases.append(dict(id=index, transcript=text, title=items[index]["source"][:-4]))
    shutil.copyfile(wav, out.parents[1] / "frontend/public/cases" / f"recording-{index}.wav")
(out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf8")
