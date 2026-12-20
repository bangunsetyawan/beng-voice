"""Unit & integration tests for Simple Mode (4 neutral presets), Chunk Cache, Seam Check, and Warm Session Guards (0 CCU)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FINETUNE_DIR = BASE_DIR / "finetune"
WEBUI_DIR = BASE_DIR / "webui"
for _p in (str(FINETUNE_DIR), str(WEBUI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chunk_cache as cc  # noqa: E402
import colab_worker  # noqa: E402
import infer_v2  # noqa: E402
import runner  # noqa: E402
import server  # noqa: E402
import text_normalizer as tn  # noqa: E402


class TestSimplePresetsAndDefaults(unittest.TestCase):
    def test_default_model_unchanged_and_four_simple_presets_neutral(self) -> None:
        self.assertEqual(runner.DEFAULT_MODEL, "v3_1")
        cfg = json.loads((FINETUNE_DIR / "voice_presets_v2.json").read_text(encoding="utf-8"))
        presets = cfg["presets"]
        simple = {k: v for k, v in presets.items() if v.get("_simple")}
        self.assertEqual(
            set(simple.keys()),
            {"sederhana_narator_hidup", "sederhana_tenang", "sederhana_tegas", "sederhana_tanya_jawab"},
        )
        for k, v in simple.items():
            self.assertEqual(v["speed"], 1.0, f"{k} speed harus 1.0")
            self.assertEqual(v["pitch_semitone"], 0.0, f"{k} pitch harus 0.0")
        # Legacy 13 presets must remain intact
        legacy_expected = {
            "tenang_pelan", "narator_standar", "tegas_berenergi", "short_tiktok_padat",
            "narator_tegas_dinamis", "narator_santun_tegas", "narator_utama_v3",
            "narator_berwibawa_lega", "narator_hidup_v31", "narator_hidup_v4",
            "tegas_v4", "datar_informatif_v4", "tanya_jawab_v4",
        }
        self.assertTrue(legacy_expected.issubset(set(presets.keys())))
        self.assertEqual(presets["narator_hidup_v31"]["speed"], 0.98)
        self.assertEqual(presets["narator_hidup_v31"]["pitch_semitone"], 0.15)


class TestNormalizerDiffAndChunkCache(unittest.TestCase):
    def test_diff_normalized_words_marks_machine_changes(self) -> None:
        raw = "Paket melewati 8 hop dengan traceroute."
        norm = tn.normalize_for_tts(raw, for_training=False)
        diff = tn.diff_normalized_words(raw, norm)
        changed_texts = [t["text"].lower() for t in diff["tokens"] if t["changed"]]
        self.assertIn("delapan", changed_texts)
        self.assertTrue(any("trésrut" in w for w in changed_texts))
        # Unchanged words should not be marked changed
        unchanged = [t["text"].lower() for t in diff["tokens"] if not t["changed"]]
        self.assertIn("hop", unchanged)
        self.assertIn("dengan", unchanged)

    def test_chunk_cache_key_complete_and_position_independent(self) -> None:
        base_preset = {
            "exaggeration": 0.72, "cfg_weight": 0.48, "temperature": 0.74,
            "speed": 1.0, "pitch_semitone": 0.0,
            "pause_clause_sec": 0.38, "pause_colon_sec": 0.55,
            "pause_sentence_sec": 0.70, "pause_exclamation_sec": 0.78,
            "pause_question_sec": 0.85, "pause_paragraph_sec": 1.15,
        }
        k0 = cc.compute_chunk_cache_key(
            tts_text="Pagi hari terasa ringan.",
            punct_type="period",
            effective_preset=base_preset,
            ref_sha256="abc123",
            model_identity="beng_t3_v4.safetensors:1064843376",
            chunk_seed=1500,
        )
        # Identical call -> identical key
        k_same = cc.compute_chunk_cache_key(
            tts_text="Pagi hari terasa ringan.",
            punct_type="period",
            effective_preset=dict(base_preset),
            ref_sha256="abc123",
            model_identity="beng_t3_v4.safetensors:1064843376",
            chunk_seed=1500,
        )
        self.assertEqual(k0, k_same)

        # Changing any single component must invalidate key
        self.assertNotEqual(k0, cc.compute_chunk_cache_key("Pagi hari terasa cerah.", "period", base_preset, "abc123", "beng_t3_v4.safetensors:1064843376", 1500))
        self.assertNotEqual(k0, cc.compute_chunk_cache_key("Pagi hari terasa ringan.", "question", base_preset, "abc123", "beng_t3_v4.safetensors:1064843376", 1500))
        p_mod = dict(base_preset, exaggeration=0.65)
        self.assertNotEqual(k0, cc.compute_chunk_cache_key("Pagi hari terasa ringan.", "period", p_mod, "abc123", "beng_t3_v4.safetensors:1064843376", 1500))
        self.assertNotEqual(k0, cc.compute_chunk_cache_key("Pagi hari terasa ringan.", "period", base_preset, "def456", "beng_t3_v4.safetensors:1064843376", 1500))
        self.assertNotEqual(k0, cc.compute_chunk_cache_key("Pagi hari terasa ringan.", "period", base_preset, "abc123", "beng_t3_v3_1.safetensors:1064847864", 1500))
        self.assertNotEqual(k0, cc.compute_chunk_cache_key("Pagi hari terasa ringan.", "period", base_preset, "abc123", "beng_t3_v4.safetensors:1064843376", 1517))

    def test_seam_jump_detection(self) -> None:
        smooth = cc.evaluate_seam_jump({"p50_hz": 125.0, "rms_db": -18.0}, {"p50_hz": 130.0, "rms_db": -17.2})
        self.assertFalse(smooth["jump"])
        pitch_jump = cc.evaluate_seam_jump({"p50_hz": 120.0, "rms_db": -18.0}, {"p50_hz": 155.0, "rms_db": -18.0})
        self.assertTrue(pitch_jump["jump"])
        self.assertTrue(any("pitch_jump" in r for r in pitch_jump["reasons"]))
        rms_jump = cc.evaluate_seam_jump({"p50_hz": 125.0, "rms_db": -22.0}, {"p50_hz": 126.0, "rms_db": -16.0})
        self.assertTrue(rms_jump["jump"])
        self.assertTrue(any("rms_jump" in r for r in rms_jump["reasons"]))

    def test_cache_store_manifest_seed_bump(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bv_cc_") as td:
            store = cc.ChunkCacheStore(td)
            slot = cc.chunk_slot_id("Halo dunia.", "period")
            s1 = store.get_or_init_seed(slot, 1500, persist=True)
            self.assertEqual(s1, 1500)
            s2 = store.bump_seed(slot, 1500)
            self.assertNotEqual(s1, s2)
            self.assertEqual(store.get_or_init_seed(slot, 1500), s2)


class TestDrivemountDeadlineAndWarmSession(unittest.TestCase):
    def test_drivemount_deadline_is_300s(self) -> None:
        self.assertEqual(runner.DRIVEMOUNT_DEADLINE_SEC, 300)

    def test_warm_session_guards(self) -> None:
        ws = runner.WarmSessionManager(idle_timeout_sec=900, hard_limit_sec=3600)
        ws.active = True
        ws.started_ts = 1000.0
        ws.last_activity_ts = 1000.0
        self.assertIsNone(ws.check_guards(now_ts=1500.0))
        self.assertEqual(ws.check_guards(now_ts=1900.0), "idle_timeout")
        ws.touch_activity(now_ts=4500.0)
        self.assertEqual(ws.check_guards(now_ts=4600.0), "hard_limit")

    def test_webui_simple_mode_endpoints(self) -> None:
        srv = server.create_server("127.0.0.1", 0, auth_token=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/api/init", timeout=5) as resp:
                init_d = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(init_d["simple_presets"]), 4)
                self.assertEqual(init_d["default_model"], "v3_1")
                self.assertEqual(init_d["default_simple_preset"], "sederhana_narator_hidup")

            with urllib.request.urlopen(f"{base}/api/session/status", timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(st["active"])
                self.assertEqual(st["idle_timeout_sec"], 900)
                self.assertEqual(st["hard_limit_sec"], 3600)

            pv_body = json.dumps({"text": "Ada 8 server aktif.", "preset": "sederhana_narator_hidup"}).encode("utf-8")
            req = urllib.request.Request(f"{base}/api/preview", data=pv_body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                pv = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(pv["chunks"]), 1)
                self.assertTrue(pv["chunks"][0]["norm_changes"])
                self.assertIn("cache_key", pv["chunks"][0])
                self.assertIn("cache_summary", pv)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3)


class TestTempoGuardAndPartialAggregation(unittest.TestCase):
    def test_tempo_guard_accepts_word_1_0_at_150_wpm_without_retry(self) -> None:
        self.assertEqual(infer_v2.DEFAULT_MAX_WPM_AT_1X, 160.0)
        txt = "Hari yang baik itu bukan hari yang paling padat."
        # 9 words / 3.6 sec = 150.0 WPM; exact ASR match -> word_similarity == 1.0
        ev_default = infer_v2.classify_chunk_metrics(
            target_text=txt,
            hyp_text=txt,
            dur_sec=3.6,
            max_gap_sec=0.05,
            max_wpm=infer_v2.DEFAULT_MAX_WPM_AT_1X,
        )
        self.assertEqual(ev_default["word_similarity"], 1.0)
        self.assertEqual(ev_default["wpm"], 150.0)
        self.assertTrue(ev_default["is_clean"])
        self.assertTrue(infer_v2.should_accept_chunk_candidate(ev_default))
        self.assertEqual(ev_default["hallucination_flags"], [])
        self.assertEqual(ev_default["tempo_warnings"], [])

        # Even against old 136.6 WPM ceiling or above 160 WPM (180 WPM), word=1.0 must accept without retry
        ev_old_cap = infer_v2.classify_chunk_metrics(
            target_text=txt,
            hyp_text=txt,
            dur_sec=3.6,
            max_gap_sec=0.05,
            max_wpm=136.6,
        )
        self.assertTrue(ev_old_cap["is_clean"])
        self.assertTrue(infer_v2.should_accept_chunk_candidate(ev_old_cap))
        self.assertEqual(ev_old_cap["hallucination_flags"], [])
        self.assertTrue(any("rushed_speech:150.0wpm>136.6" in w for w in ev_old_cap["tempo_warnings"]))

        ev_over_160 = infer_v2.classify_chunk_metrics(
            target_text=txt,
            hyp_text=txt,
            dur_sec=3.0,  # 180.0 WPM > 160.0
            max_gap_sec=0.05,
            max_wpm=160.0,
        )
        self.assertTrue(ev_over_160["is_clean"])
        self.assertTrue(infer_v2.should_accept_chunk_candidate(ev_over_160))
        self.assertEqual(ev_over_160["hallucination_flags"], [])
        self.assertTrue(any("rushed_speech:180.0wpm>160.0" in w for w in ev_over_160["tempo_warnings"]))

        # When word accuracy fails (< 0.95) AND tempo > 160 WPM, rushed_speech stays a blocking flag
        ev_fail_word = infer_v2.classify_chunk_metrics(
            target_text=txt,
            hyp_text="Hari yang baik itu bukan hari yang paling salah.",
            dur_sec=3.1,  # 174.2 WPM > 160.0
            max_gap_sec=0.05,
            max_wpm=160.0,
        )
        self.assertLess(ev_fail_word["word_similarity"], infer_v2.NEEDS_REVIEW_WORD_THRESHOLD)
        self.assertFalse(ev_fail_word["is_clean"])
        self.assertFalse(infer_v2.should_accept_chunk_candidate(ev_fail_word))
        self.assertTrue(any("rushed_speech:" in f for f in ev_fail_word["hallucination_flags"]))

        # Hard blockers (internal_gap) still trigger retry even if word_similarity == 1.0
        ev_hard_gap = infer_v2.classify_chunk_metrics(
            target_text=txt,
            hyp_text=txt,
            dur_sec=4.5,
            max_gap_sec=0.70,
            max_wpm=160.0,
        )
        self.assertFalse(ev_hard_gap["is_clean"])
        self.assertFalse(infer_v2.should_accept_chunk_candidate(ev_hard_gap))
        self.assertTrue(any("internal_gap:" in f for f in ev_hard_gap["hallucination_flags"]))

    def test_partial_aggregation_and_fast_polling_constants(self) -> None:
        chunks = [
            {"tts_text": "Pagi hari terasa ringan.", "asr_text": "Pagi hari terasa ringan.", "p10_hz": 110.0, "p50_hz": 122.0, "p90_hz": 154.0},
            {"tts_text": "Udara segar masuk perlahan.", "asr_text": "Udara segar masuk perlahan.", "p10_hz": 108.0, "p50_hz": 124.0, "p90_hz": 160.0},
            {"tts_text": "Pikiran menjadi lebih jernih.", "asr_text": "Pikiran menjadi lebih jernih.", "p10_hz": 112.0, "p50_hz": 126.0, "p90_hz": 158.0},
        ]
        sec = colab_worker.aggregate_section_metrics_from_chunks(chunks, total_sec_dur_sec=6.0)
        self.assertEqual(sec["word_similarity"], 1.0)
        self.assertEqual(sec["char_similarity"], 1.0)
        self.assertEqual(sec["metrics_source"], "chunk_cache_aggregate")
        self.assertEqual(sec["duration_sec"], 6.0)
        self.assertEqual(sec["pitch"]["p50_hz"], 124.0)
        self.assertGreater(sec["pitch"]["range_semitone"], 5.0)
        self.assertLessEqual(colab_worker.POLL_INTERVAL_SEC, 0.2)

        script = runner.build_worker_submit_wait_script("job_test_1", {"job_id": "job_test_1", "mode": "render"})
        self.assertIn("enqueued_ts", script)
        self.assertIn("JOBSTAT=", script)
        self.assertIn("tmp.replace(dst)", script)


if __name__ == "__main__":
    unittest.main()
