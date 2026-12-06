"""Opt-in audio relay; diagnostics never change the caller's speech payload."""
import io
import json
import logging
import os
import re
import struct
import threading
import time
import unicodedata
import uuid
import wave
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
from logging.handlers import RotatingFileHandler
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from flask import Flask, Response, jsonify, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024
UPSTREAM = os.getenv("TTS_DEBUG_UPSTREAM", "http://host.docker.internal:49112").rstrip("/")
MODEL = os.getenv("TTS_DEBUG_MODEL", "base.en")
PCM_RATE = int(os.getenv("TTS_DEBUG_PCM_RATE", "24000"))
MAX_AUDIO = 16 * 1024 * 1024
REPORT_TTL = 1800
REPORT_LIMIT = 32
reports = OrderedDict()
lock = threading.Lock()
slots = threading.BoundedSemaphore(3)
worker = ThreadPoolExecutor(max_workers=1)
model = None
TERMINAL = frozenset({"done", "asr_error", "skipped_busy", "upstream_error",
                      "audio_incomplete", "skipped_size", "audio_empty", "client_disconnected"})


class ReopeningReportHandler(RotatingFileHandler):
    """Keep no open file handle between reports so users can clear the log."""
    def emit(self, record):
        try:
            super().emit(record)
        finally:
            stream, self.stream = self.stream, None
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    self.handleError(record)


def report_logger(path):
    if not path:
        return None
    logger = logging.getLogger("tts_debug.reports")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = ReopeningReportHandler(path, maxBytes=5 * 1024 * 1024, backupCount=3,
                                  encoding="utf-8", delay=True)
    logger.addHandler(handler)
    return logger


disk_log = report_logger(os.getenv("TTS_DEBUG_REPORT_LOG"))


def now_utc():
    return datetime.now(timezone.utc).isoformat()

SYMBOLS = {"/": "slash", chr(92): "backslash", "_": "underscore"}
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[/\\_]", re.UNICODE)


def compare(expected, transcript):
    def tokens(value):
        value = unicodedata.normalize("NFKC", value).casefold()
        value = re.sub(r"\bforward[\s-]+slash\b", "slash", value)
        value = re.sub(r"\bback[\s-]+slash\b", "backslash", value)
        raw = TOKEN.findall(value)
        return [SYMBOLS.get(x, x.replace("’", "'")) for x in raw]

    left, right = tokens(expected), tokens(transcript)
    edits = [{"op": tag, "expected_at": a, "heard_at": c,
              "expected": left[a:b], "heard": right[c:d]}
             for tag, a, b, c, d in SequenceMatcher(
                 None, left, right, autojunk=True).get_opcodes() if tag != "equal"]
    return {"match": left == right, "expected_tokens": left, "heard_tokens": right,
            "edits": edits, "comparison_profile": "literal-symbols-v1"}


def audio_for_asr(data, mime):
    # Fix the diagnostic copy only: Pocket TTS streams a WAV with sentinel sizes.
    if (len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
            and data[36:40] == b"data" and struct.unpack_from("<I", data, 40)[0] > len(data) - 44):
        data = (data[:4] + struct.pack("<I", len(data) - 8) + data[8:40]
                + struct.pack("<I", len(data) - 44) + data[44:])
    elif mime == "audio/l16":
        wav = io.BytesIO()
        with wave.open(wav, "wb") as output:
            output.setparams((1, 2, PCM_RATE, 0, "NONE", "not compressed"))
            output.writeframes(data)
        data = wav.getvalue()
    return io.BytesIO(data)


def prune():
    for key, record in list(reports.items()):
        if time.monotonic() - record["_created"] >= REPORT_TTL:
            del reports[key]
    while len(reports) > REPORT_LIMIT:
        reports.popitem(last=False)


def update(record, **values):
    with lock:
        if record["status"] in TERMINAL:
            return
        record.update(values)
        if record["status"] not in TERMINAL:
            return
        record["finished_at"] = now_utc()
        row = {k: v for k, v in record.items() if not k.startswith("_")}
    if disk_log is not None:
        disk_log.info(json.dumps(row, ensure_ascii=True, separators=(",", ":")))


def analyze(record, expected, data, mime):
    global model
    update(record, status="transcribing")
    try:
        if model is None:
            from faster_whisper import WhisperModel
            model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=4)
        segments, _ = model.transcribe(audio_for_asr(data, mime), language="en",
                                      beam_size=1, condition_on_previous_text=False)
        parts = [{"start": s.start, "end": s.end, "text": s.text.strip(),
                  "avg_logprob": s.avg_logprob} for s in segments]
        transcript = " ".join(part["text"] for part in parts).strip()
        update(record, status="done", transcript=transcript, segments=parts,
               **compare(expected, transcript))
    except Exception as exc:
        app.logger.warning("ASR %s failed: %s", record["id"], type(exc).__name__)
        update(record, status="asr_error", error=type(exc).__name__)
    finally:
        slots.release()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


opener = build_opener(ProxyHandler({}), NoRedirect())


@app.after_request
def no_cache(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/debug/reports")
def list_reports():
    with lock:
        prune()
        return jsonify([{"id": k, "status": v["status"], "match": v.get("match")}
                        for k, v in reversed(reports.items())])


@app.get("/debug/reports/<key>")
def report(key):
    with lock:
        prune()
        if key not in reports:
            return jsonify(error="report not found or expired"), 404
        return jsonify({k: v for k, v in reports[key].items() if not k.startswith("_")})


@app.get("/health")
@app.get("/ready")
@app.get("/v1/models")
@app.get("/v1/voices")
@app.post("/v1/audio/speech")
@app.post("/tts")
@app.post("/audio")
def relay():
    body = request.get_data() if request.method == "POST" else None
    headers = {k: request.headers[k] for k in ("Content-Type", "Authorization", "Accept")
               if k in request.headers}
    headers["Accept-Encoding"] = "identity"
    req = Request(UPSTREAM + request.path, data=body, headers=headers, method=request.method)
    try:
        upstream = opener.open(req, timeout=180)
    except HTTPError as exc:
        upstream = exc
    except (URLError, OSError):
        return jsonify(error={"message": "TTS upstream unavailable", "code": "upstream_unavailable",
                              "type": "server_error"}), 502

    response_headers = {k: upstream.headers[k]
                        for k in ("Content-Type", "Content-Length", "Content-Disposition", "Content-Encoding")
                        if k in upstream.headers}
    raw_type = upstream.headers.get("Content-Type", "")
    mime = raw_type.split(";", 1)[0].strip().lower()
    record, acquired = None, False
    payload = request.get_json(silent=True) if body is not None else None
    expected = (payload.get("input") or payload.get("text")) if isinstance(payload, dict) else None
    if isinstance(expected, str):
        key = uuid.uuid4().hex
        response_headers["X-TTS-Debug-Id"] = key
        response_headers["X-TTS-Debug-Report"] = "/debug/reports/" + key
        is_audio = 200 <= upstream.status < 300 and mime.startswith("audio/")
        acquired = is_audio and slots.acquire(blocking=False)
        record = {"id": key, "_created": time.monotonic(), "started_at": now_utc(),
                  "status": "capturing", "original": expected, "voice": payload.get("voice"),
                  "mime": mime, "upstream_status": upstream.status, "asr_model": MODEL,
                  "reference_source": "request input, not upstream preprocessing"}
        with lock:
            reports[key] = record
            prune()
        if not acquired:
            update(record, status="skipped_busy" if is_audio else "upstream_error")

    # Idempotent release even if WSGI closes before the iterator starts.
    owned = acquired
    def cleanup():
        nonlocal owned
        upstream.close()
        if owned:
            owned = False
            slots.release()
            update(record, status="client_disconnected")

    def chunks():
        nonlocal owned
        capture = bytearray()
        oversized = False
        count = 0
        try:
            reader = getattr(upstream, "read1", upstream.read)
            while piece := reader(8192):
                count += len(piece)
                if owned and not oversized:
                    if len(capture) + len(piece) > MAX_AUDIO:
                        capture.clear()
                        oversized = True
                    else:
                        capture.extend(piece)
                yield piece
            declared = response_headers.get("Content-Length")
            if owned and declared is not None and count != int(declared):
                update(record, status="audio_incomplete")
            elif owned and (oversized or not capture):
                update(record, status="skipped_size" if oversized else "audio_empty")
            elif owned:
                update(record, status="queued", audio_bytes=count)
                worker.submit(analyze, record, expected, bytes(capture), mime)
                owned = False  # worker owns the slot now
        except GeneratorExit:
            if owned:
                update(record, status="client_disconnected")
            raise
        except Exception:
            if owned:
                update(record, status="audio_incomplete")
            raise
        finally:
            cleanup()

    response = Response(chunks(), status=upstream.status, headers=response_headers)
    response.call_on_close(cleanup)
    return response

