import io
import json
import tempfile
import struct
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import proxy


class Reply(io.BytesIO):
    status = 200

    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Type": "audio/mpeg", "Content-Length": str(len(data))}


class InlineWorker:
    def submit(self, func, *args):
        func(*args)


class ProxyTests(unittest.TestCase):
    def test_literal_slash(self):
        self.assertTrue(proxy.compare("Use / between folders.", "Use slash between folders")["match"])
        self.assertTrue(proxy.compare("Use /", "Use forward slash")["match"])
        self.assertFalse(proxy.compare("Use /", "Use back slash")["match"])
        self.assertTrue(proxy.compare("foo/bar", "Foo/bar")["match"])
        self.assertFalse(proxy.compare("Use /", "Use backslash")["match"])
        self.assertEqual(proxy.compare("Use / here", "Use here")["edits"][0]["expected"], ["slash"])

    def test_pcm_and_streamed_wav(self):
        pcm = b"\x00\x00" * 8
        wav = proxy.audio_for_asr(pcm, "audio/l16")
        with wave.open(wav, "rb") as src:
            self.assertEqual(src.getframerate(), proxy.PCM_RATE)
            self.assertEqual(src.readframes(8), pcm)
        raw = bytearray(wav.getvalue())
        struct.pack_into("<I", raw, 4, 0xffffffff)
        struct.pack_into("<I", raw, 40, 0xffffffdb)
        with wave.open(proxy.audio_for_asr(bytes(raw), "audio/wav"), "rb") as src:
            self.assertEqual(src.getnframes(), 8)
            self.assertEqual(src.readframes(8), pcm)

    def test_log_one_terminal_row_even_if_http_report_evicted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports.jsonl"
            logger = proxy.report_logger(path)
            handler = logger.handlers[-1]
            try:
                with patch.object(proxy, "disk_log", logger):
                    record = {"id": "test", "original": "line one\nline two", "status": "capturing"}
                    proxy.update(record, status="queued")
                    self.assertFalse(path.exists())
                    proxy.update(record, status="done", transcript="line one line two", edits=[])
                    proxy.update(record, status="audio_incomplete")
                rows = path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(rows), 1)
                row = json.loads(rows[0])
                self.assertEqual(row["id"], "test")
                self.assertEqual(row["original"], "line one\nline two")
                self.assertEqual(row["status"], "done")
                self.assertIn("finished_at", row)
            finally:
                logger.removeHandler(handler)
                handler.close()

    def test_recreates_log_after_rename_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports.jsonl"
            archived = path.with_suffix(".saved")
            logger = proxy.report_logger(path)
            handler = logger.handlers[-1]
            try:
                logger.info("first")
                self.assertIsNone(handler.stream)
                path.rename(archived)
                logger.info("second")
                self.assertEqual(archived.read_text(encoding="utf-8"), "first\n")
                self.assertEqual(path.read_text(encoding="utf-8"), "second\n")
                path.unlink()
                logger.info("third")
                self.assertEqual(path.read_text(encoding="utf-8"), "third\n")
            finally:
                logger.removeHandler(handler)
                handler.close()

    def test_relay_preserves_client_audio_and_builds_report(self):
        fake_model = SimpleNamespace(transcribe=lambda *_args, **_kwargs: (
            [SimpleNamespace(start=0, end=1, text="Use slash.", avg_logprob=-0.1)], None))
        audio = b"unmodified-audio"
        with patch.object(proxy.opener, "open", return_value=Reply(audio)) as upstream, \
             patch.object(proxy, "model", fake_model), patch.object(proxy, "worker", InlineWorker()):
            with proxy.app.test_client() as client:
                resp = client.post("/v1/audio/speech", json={"input": "Use /", "stream": True},
                                   headers={"Authorization": "Bearer test"})
                self.assertEqual(resp.data, audio)
                self.assertEqual(upstream.call_args.args[0].get_header("Authorization"), "Bearer test")
                row = client.get(resp.headers["X-TTS-Debug-Report"]).json
                self.assertEqual(row["status"], "done")
                self.assertTrue(row["match"])
                self.assertEqual(row["original"], "Use /")
                self.assertEqual(row["transcript"], "Use slash.")
                self.assertNotIn("Bearer test", str(row))
                resp.close()


if __name__ == "__main__":
    unittest.main()

