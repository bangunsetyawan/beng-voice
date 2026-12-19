"""Unit & integration tests for Tahap 1A critical fixes (0 CCU, local only)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FINETUNE_DIR = BASE_DIR / "finetune"
WEBUI_DIR = BASE_DIR / "webui"
for _p in (str(FINETUNE_DIR), str(WEBUI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import infer_v2  # noqa: E402
import master_audio  # noqa: E402
import runner  # noqa: E402
import server  # noqa: E402
import text_normalizer as tn  # noqa: E402


class TestInferV2Hardening(unittest.TestCase):
    def test_model_path_required(self) -> None:
        with self.assertRaises(ValueError):
            infer_v2.validate_model_path({})
        with self.assertRaises(ValueError):
            infer_v2.validate_model_path({"model_path": "   "})
        p = infer_v2.validate_model_path({"model_path": "/content/drive/MyDrive/beng-voice/models/beng_t3_v3_1.safetensors"})
        self.assertEqual(p.name, "beng_t3_v3_1.safetensors")

    def test_load_t3_checkpoint_checked_fails_on_missing_keys(self) -> None:
        class _DummyT3:
            def __init__(self, missing, unexpected):
                self._missing = missing
                self._unexpected = unexpected

            def load_state_dict(self, sd, strict=False):
                return types.SimpleNamespace(missing_keys=self._missing, unexpected_keys=self._unexpected)

        with self.assertRaises(RuntimeError):
            infer_v2.load_t3_checkpoint_checked(_DummyT3([], []), {}, "empty.safetensors")

        with self.assertRaises(RuntimeError):
            infer_v2.load_t3_checkpoint_checked(_DummyT3(["text_emb.weight"], []), {"k": 1}, "broken.safetensors")

        info = infer_v2.load_t3_checkpoint_checked(_DummyT3([], []), {"k1": 1, "k2": 2}, "beng_t3_v3_1.safetensors")
        self.assertEqual(info["keys_loaded"], 2)
        self.assertEqual(info["missing_keys"], [])

    def test_eval_norm_with_lexicon_aliases(self) -> None:
        alias_map = tn.build_eval_alias_map()
        self.assertEqual(infer_v2.eval_norm("Éy Pi Ai", alias_map), infer_v2.eval_norm("API", alias_map))
        self.assertEqual(infer_v2.eval_norm("Si Pi Yu", alias_map), infer_v2.eval_norm("CPU", alias_map))
        self.assertEqual(infer_v2.eval_norm("Yutub", alias_map), infer_v2.eval_norm("YouTube", alias_map))
        self.assertEqual(infer_v2.eval_norm("É ai", alias_map), infer_v2.eval_norm("AI", alias_map))
        self.assertEqual(infer_v2.eval_norm("cénél", alias_map), infer_v2.eval_norm("channel", alias_map))

    def test_banned_hallucinations_respects_script_cta(self) -> None:
        ref_cta = infer_v2.eval_norm("Jangan lupa subscribe channel ini.")
        hyp_cta = infer_v2.eval_norm("Jangan lupa subscribe channel ini.")
        self.assertEqual(infer_v2.detect_banned_hallucinations(ref_cta, hyp_cta), [])

        ref_plain = infer_v2.eval_norm("Sistem jaringan berjalan stabil.")
        hyp_halluc = infer_v2.eval_norm("Sistem jaringan berjalan stabil. Jangan lupa subscribe.")
        flags = infer_v2.detect_banned_hallucinations(ref_plain, hyp_halluc)
        self.assertTrue(any("subscribe" in f for f in flags))

    def test_stable_chunk_seed_independent_of_position(self) -> None:
        s1 = infer_v2.stable_chunk_seed(1500, "Halo dunia.", "period", None, 0)
        s2 = infer_v2.stable_chunk_seed(1500, "Halo dunia.", "period", None, 0)
        s3 = infer_v2.stable_chunk_seed(1500, "Halo dunia.", "period", None, 1)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)


class TestUnifiedStylePauseAndMaxWords(unittest.TestCase):
    def setUp(self) -> None:
        presets_cfg = json.loads((FINETUNE_DIR / "voice_presets_v2.json").read_text(encoding="utf-8"))
        self.base_preset = presets_cfg["presets"]["narator_hidup_v31"]

    def test_style_blocks_preserve_active_ref(self) -> None:
        for style in ("narator", "tenang", "pelan", "tegas"):
            eff = tn.resolve_style_preset(self.base_preset, style)
            self.assertEqual(eff["ref"], self.base_preset["ref"])
        self.assertEqual(tn.resolve_style_preset(self.base_preset, "narator")["exaggeration"], self.base_preset["exaggeration"])
        self.assertLess(tn.resolve_style_preset(self.base_preset, "tenang")["exaggeration"], self.base_preset["exaggeration"])
        self.assertGreater(tn.resolve_style_preset(self.base_preset, "tegas")["exaggeration"], self.base_preset["exaggeration"])

    def test_single_pause_helper_consistent_with_runner_preview(self) -> None:
        script = "Kalimat pertama selesai. Apakah ini pertanyaan?\n\nParagraf kedua [jeda:0.5] selesai!"
        pv = runner.preview({"text": script, "preset": "narator_hidup_v31"})
        sections = runner.split_sections(script)
        recomputed: list[float] = []
        for s_idx, sec in enumerate(sections):
            chunks = tn.split_script_chunks(sec, preset=self.base_preset)
            for c_idx, ch in enumerate(chunks):
                active = tn.resolve_style_preset(self.base_preset, ch.get("style_override"))
                p = tn.resolve_chunk_pause(
                    ch,
                    active,
                    is_last_chunk_of_sec=(c_idx == len(chunks) - 1),
                    is_final_global_chunk=(s_idx == len(sections) - 1 and c_idx == len(chunks) - 1),
                )
                recomputed.append(p)
        self.assertEqual([c["pause_after_sec"] for c in pv["chunks"]], recomputed)

    def test_split_max_words_enforced_without_commas(self) -> None:
        long_sent = (
            "Ketika kita membangun infrastruktur jaringan sekolah dari awal sampai selesai "
            "dan memastikan setiap perangkat bisa bekerja stabil setiap hari tanpa gangguan "
            "karena konfigurasi dasarnya sudah dicek teliti oleh seluruh tim teknis."
        )
        self.assertGreater(len(long_sent.split()), 30)
        chunks = tn.split_script_chunks(long_sent)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(ch["word_count"], 20, f"Chunk terlalu panjang: {ch['tts_text']}")


class TestMasteringTwoPass(unittest.TestCase):
    def test_default_profile_and_two_pass_gates(self) -> None:
        cand_wav = BASE_DIR / "out_ui" / "20261219-164429_narasi" / "narasi_raw.wav"
        cand_mp3 = BASE_DIR / "out_test" / "tes_v3_1_narator_hidup_128k.mp3"
        src = cand_wav if cand_wav.exists() else cand_mp3
        if not src.exists():
            self.skipTest("Tidak ada berkas audio lokal untuk uji mastering")

        ff = master_audio.find_ffmpeg()
        with tempfile.TemporaryDirectory(prefix="bv_test_mst_") as td:
            out_mp3 = Path(td) / "out_master_128k.mp3"
            info = master_audio.apply_mastering(src, out_mp3, "master_dokumenter_dinamis", ff, return_info=True)
            self.assertTrue(info["two_pass_used"], "Two-pass loudnorm seharusnya aktif")
            self.assertTrue(out_mp3.exists() and out_mp3.stat().st_size > 1000)

            metrics = master_audio.measure_audio_metrics(out_mp3, ff)
            loud = master_audio.measure_loudness(out_mp3, ff)
            gates = master_audio.evaluate_master_gates(metrics, loud)
            self.assertTrue(gates["passed"], f"Gerbang mastering gagal: {gates['failures']} | loud={loud}")
            self.assertGreaterEqual(loud["integrated_lufs"], -15.0)
            self.assertLessEqual(loud["integrated_lufs"], -13.0)
            self.assertLessEqual(loud["true_peak_dbtp"], -1.0)
            self.assertEqual(metrics["overall"]["flat_factor"], 0.0)


class TestWebUISecurityAndRedaction(unittest.TestCase):
    def test_oauth_url_redaction(self) -> None:
        raw = "Please visit https://accounts.google.com/o/oauth2/auth?client_id=abc&code=secret123 now"
        red = runner.redact_oauth_url(raw)
        self.assertIn("https://accounts.google.com/o/oauth2/auth?[REDACTED]", red)
        self.assertNotIn("secret123", red)

    def test_server_origin_and_token_guards(self) -> None:
        token = "tes-token-rahasia-123"
        srv = server.create_server("127.0.0.1", 0, auth_token=token)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # 1. GET /api/init tanpa token -> 401
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/init", timeout=5)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()

            # 2. GET /api/init dengan X-Auth-Token -> 200
            req_ok = urllib.request.Request(f"{base}/api/init", headers={"X-Auth-Token": token})
            with urllib.request.urlopen(req_ok, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            # 3. POST dengan Origin tidak cocok -> 403
            req_csrf = urllib.request.Request(
                f"{base}/api/preview",
                data=b'{"text":"Halo dunia."}',
                headers={
                    "Content-Type": "application/json",
                    "X-Auth-Token": token,
                    "Origin": "http://evil.example",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_csrf:
                urllib.request.urlopen(req_csrf, timeout=5)
            self.assertEqual(ctx_csrf.exception.code, 403)
            ctx_csrf.exception.close()

            # 4. POST dengan Origin cocok + token valid -> 200
            req_post = urllib.request.Request(
                f"{base}/api/preview",
                data=b'{"text":"Halo dunia."}',
                headers={
                    "Content-Type": "application/json",
                    "X-Auth-Token": token,
                    "Origin": base,
                },
                method="POST",
            )
            with urllib.request.urlopen(req_post, timeout=5) as resp_p:
                self.assertEqual(resp_p.status, 200)
                body = json.loads(resp_p.read().decode("utf-8"))
                self.assertEqual(len(body["chunks"]), 1)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
