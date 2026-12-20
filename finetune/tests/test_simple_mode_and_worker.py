"""Unit & integration tests for Simple Mode (4 neutral presets), Chunk Cache, Seam Check, and Warm Session Guards (0 CCU)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from unittest import mock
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


class TestWarmSessionIntegration(unittest.TestCase):
    def test_warm_session_preview_cache_sync_and_seed_bump(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bv_ws_pv_") as td:
            cache_dir = Path(td) / "chunk_cache"
            ws = runner.WarmSessionManager()
            model_id = "beng_t3_v3_1.safetensors:1064847864"
            ws.register_ready("bvwarm1", "v3_1", model_id, ccu_before=600.0)
            try:
                with mock.patch.object(runner, "CHUNK_CACHE_DIR", cache_dir):
                    text1 = "Kalimat pertama selesai. Kalimat kedua selesai."
                    pv1 = runner.preview(
                        {"text": text1, "preset": "sederhana_narator_hidup", "model": "v3_1"},
                        warm_session=ws,
                    )
                    self.assertEqual(len(pv1["chunks"]), 2)
                    self.assertTrue(all(not c["cached"] for c in pv1["chunks"]))

                    # Verify parity with colab_worker compute_chunk_cache_key (unrounded exag_used)
                    c0 = pv1["chunks"][0]
                    eff = pv1["effective_preset"]
                    active0 = tn.resolve_style_preset(eff, c0["style_override"])
                    exag_raw = min(
                        0.95,
                        max(0.20, float(active0["exaggeration"]) + (0.03 if c0["punct_type"] == "clause" else 0.0)),
                    )
                    expected_k0 = cc.compute_chunk_cache_key(
                        tts_text=c0["tts_text"],
                        punct_type=c0["punct_type"],
                        effective_preset=active0,
                        ref_sha256=cc.file_sha256(runner.BASE / active0["ref"]),
                        model_identity=model_id,
                        chunk_seed=c0["chunk_seed"],
                        style_override=c0["style_override"],
                        explicit_pause_sec=None,
                        is_last_chunk_of_sec=False,
                        is_final_global_chunk=False,
                        q_boost=pv1["q_boost"],
                        e_boost=pv1["e_boost"],
                        exag_used=exag_raw,
                    )
                    self.assertEqual(c0["cache_key"], expected_k0)

                    ws.record_job_completion("v3_1", model_id, [c["cache_key"] for c in pv1["chunks"]])
                    pv2 = runner.preview(
                        {"text": text1, "preset": "sederhana_narator_hidup", "model": "v3_1"},
                        warm_session=ws,
                    )
                    self.assertTrue(all(c["cached"] for c in pv2["chunks"]))

                    pv3 = runner.preview(
                        {"text": "Kalimat pertama selesai. Kalimat kedua berubah.", "preset": "sederhana_narator_hidup", "model": "v3_1"},
                        warm_session=ws,
                    )
                    self.assertTrue(pv3["chunks"][0]["cached"])
                    self.assertFalse(pv3["chunks"][1]["cached"])

                    store = cc.ChunkCacheStore(cache_dir)
                    store.bump_seed(c0["slot_id"], c0["chunk_seed"])
                    pv4 = runner.preview(
                        {"text": text1, "preset": "sederhana_narator_hidup", "model": "v3_1"},
                        warm_session=ws,
                    )
                    self.assertFalse(pv4["chunks"][0]["cached"])
                    self.assertTrue(pv4["chunks"][1]["cached"])
            finally:
                ws._stop_watchdog.set()

    def test_warm_session_busy_blocks_idle_timeout_not_hard_limit(self) -> None:
        ws = runner.WarmSessionManager(idle_timeout_sec=900, hard_limit_sec=3600)
        ws.active = True
        ws.started_ts = 1000.0
        ws.last_activity_ts = 1000.0
        ws.job_busy = True
        self.assertIsNone(ws.should_auto_stop(now_ts=2000.0))
        self.assertEqual(ws.should_auto_stop(now_ts=4600.0), "hard_limit")
        ws.job_busy = False
        self.assertEqual(ws.should_auto_stop(now_ts=2000.0), "idle_timeout")

    def test_worker_wait_scripts_and_model_swap_helper(self) -> None:
        w1 = runner.build_worker_wait_script("job_a", wait_slice_sec=5.0, poll_sec=0.15)
        w2 = runner.build_worker_submit_wait_script("job_a", {"job_id": "job_a"}, wait_slice_sec=5.0, poll_sec=0.15)
        for scr in (w1, w2):
            self.assertIn("WSTATE=", scr)
            self.assertIn("JOBSTAT=", scr)
            compile(scr, "<wait_script>", "exec")

        self.assertEqual(colab_worker.ETALING_PATH, Path("/content/etaling_lexicon.json"))
        cur = Path("/content/drive/MyDrive/beng-voice/models/beng_t3_v3_1.safetensors")
        self.assertIsNone(colab_worker.resolve_requested_model_path({"model_path": str(cur)}, cur))
        v4_str = "/content/drive/MyDrive/beng-voice/models/beng_t3_v4.safetensors"
        self.assertEqual(colab_worker.resolve_requested_model_path({"model_path": v4_str}, cur), Path(v4_str))

        tpl = (WEBUI_DIR / "remote" / "launch_worker.py").read_text(encoding="utf-8")
        for ph in ("__MODEL_PATH__", "__IDLE_TIMEOUT__", "__HARD_LIMIT__", "LAUNCHED_WORKER_PID="):
            self.assertIn(ph, tpl)
        rendered = (
            tpl.replace("__MODEL_PATH__", json.dumps(str(cur)))
            .replace("__IDLE_TIMEOUT__", "900")
            .replace("__HARD_LIMIT__", "3540")
        )
        compile(rendered, "<launch_worker>", "exec")

    def test_warm_job_reuse_and_session_stop_mocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bv_ws_job_") as td:
            root = Path(td)
            jobs_dir = root / "jobs"
            out_dir = root / "out_ui"
            cache_dir = root / "chunk_cache"
            ws = runner.WarmSessionManager()
            new_calls: list[list[str]] = []
            mount_calls = 0
            stop_calls = 0
            submitted_payloads: list[dict] = []
            last_report_json: dict = {}

            def fake_status() -> dict:
                return {
                    "sessions_text": "No active sessions found on server.",
                    "usage_text": "Current balance: 600.00 compute units\nUsage rate: 0.00/hr",
                    "no_sessions": True,
                    "rate_zero": True,
                    "balance": 600.0,
                    "checked_at": "2026-12-20 18:35:00",
                    "ok": True,
                }

            def fake_stop_all(log=None, attempts: int = 4) -> dict:
                nonlocal stop_calls
                stop_calls += 1
                return {**fake_status(), "verified": True, "attempt": 1}

            def fake_drivemount(_self) -> None:
                nonlocal mount_calls
                mount_calls += 1

            def fake_run_colab(args: list[str], timeout: float = 180, cancel_event=None) -> tuple[int, str]:
                nonlocal last_report_json
                cmd = args[0]
                if cmd == "new":
                    new_calls.append(args)
                    return 0, "Session created"
                if cmd == "upload":
                    return 0, "Uploaded"
                if cmd == "download":
                    remote_path, local_dst = args[3], Path(args[4])
                    local_dst.parent.mkdir(parents=True, exist_ok=True)
                    if remote_path.endswith(".json"):
                        local_dst.write_text(json.dumps(last_report_json), encoding="utf-8")
                    else:
                        local_dst.write_bytes(b"FAKEAUDIO" * 32)
                    return 0, "Downloaded"
                if cmd == "exec":
                    script_path = Path(args[args.index("-f") + 1])
                    name = script_path.name
                    if name == "gpu_check.py":
                        return 0, "GPU=Tesla T4, 15360 MiB"
                    if name == "extract_bundle.py":
                        return 0, "BUNDLE_OK"
                    if name == "verify_model.py":
                        return 0, "MODEL_OK size=1064847864 path=/content/drive/MyDrive/beng-voice/models/beng_t3_v3_1.safetensors"
                    if name == "launch_worker.py":
                        return 0, "LAUNCHED_WORKER_PID=4242"
                    if name == "check_worker.py":
                        return 0, "BVWORKER=" + json.dumps({
                            "pid": 4242,
                            "alive": True,
                            "state": {"status": "READY", "model_identity": "beng_t3_v3_1.safetensors:1064847864"},
                            "tail": ["WORKER_READY"],
                        })
                    if name == "submit_wait.py":
                        src = script_path.read_text(encoding="utf-8")
                        for ln in src.splitlines():
                            if ln.startswith("payload = json.loads("):
                                payload_str = json.loads(ln[len("payload = json.loads("):-1])
                                payload = json.loads(payload_str)
                                submitted_payloads.append(payload)
                                jid = payload["job_id"]
                                last_report_json = {
                                    "job_id": jid,
                                    "model_identity": "beng_t3_v3_1.safetensors:1064847864",
                                    "total_duration_sec": 3.5,
                                    "elapsed_sec": 2.4,
                                    "total_words": 6,
                                    "overall_wpm": 102.9,
                                    "overall_pitch": {"p50_hz": 120.0, "range_semitone": 4.2},
                                    "mean_chunk_word_similarity": 1.0,
                                    "mean_chunk_char_similarity": 1.0,
                                    "cache_hits": 1 if len(submitted_payloads) > 1 else 0,
                                    "cache_misses": 1,
                                    "sections": [{
                                        "section": 1,
                                        "chunks": [{
                                            "chunk_index": 1,
                                            "tts_text": "Halo dunia.",
                                            "asr_text": "Halo dunia.",
                                            "word_similarity": 1.0,
                                            "char_similarity": 1.0,
                                            "wpm": 102.9,
                                            "slot_id": cc.chunk_slot_id("Halo dunia.", "period"),
                                            "chunk_seed_base": 1500,
                                            "cache_key": f"ck_{len(submitted_payloads)}",
                                            "from_cache": len(submitted_payloads) > 1,
                                        }],
                                    }],
                                }
                                done = {
                                    "job_id": jid,
                                    "status": "DONE",
                                    "outputs": {
                                        "raw_wav": f"/content/out_worker/{jid}/raw.wav",
                                        "fast_mp3": f"/content/out_worker/{jid}/fast.mp3",
                                        "report_json": f"/content/out_worker/{jid}/rep.json",
                                    },
                                }
                                return 0, (
                                    'WSTATE={"status":"READY","chunks_done":1,"chunks_total":1}\n'
                                    'VM_WAIT_SEC=0.15\n'
                                    f"JOBSTAT={json.dumps(done)}"
                                )
                raise AssertionError(f"Unexpected colab args: {args}")

            with (
                mock.patch.object(runner, "JOBS_DIR", jobs_dir),
                mock.patch.object(runner, "OUT_DIR", out_dir),
                mock.patch.object(runner, "CHUNK_CACHE_DIR", cache_dir),
                mock.patch.object(runner, "colab_status", side_effect=fake_status),
                mock.patch.object(runner, "colab_stop_all_verified", side_effect=fake_stop_all),
                mock.patch.object(runner, "run_colab", side_effect=fake_run_colab),
                mock.patch.object(runner.Job, "_drivemount", fake_drivemount),
            ):
                base_params = {
                    "text": "Halo dunia.",
                    "basename": "tes_hangat",
                    "preset": "sederhana_narator_hidup",
                    "model": "v3_1",
                    "mastering": "none",
                    "keep_warm": True,
                    "idle_timeout_min": 15,
                }
                j1 = runner.Job(dict(base_params), dry_run=False, warm_session=ws)
                j1.run()
                self.assertEqual(j1.status, "done", j1.error)
                self.assertTrue(j1.session_kept_alive)
                self.assertFalse(j1.reused_warm_session)
                self.assertTrue(ws.active)
                self.assertEqual(ws.jobs_completed, 1)
                self.assertEqual(len(new_calls), 1)
                self.assertEqual(mount_calls, 1)
                self.assertEqual(stop_calls, 0)

                cc.ChunkCacheStore(cache_dir).bump_seed(cc.chunk_slot_id("Halo dunia.", "period"), 1500)
                j2 = runner.Job(dict(base_params, idle_timeout_min=30), dry_run=False, warm_session=ws)
                j2.run()
                self.assertEqual(j2.status, "done", j2.error)
                self.assertTrue(j2.reused_warm_session)
                self.assertTrue(j2.session_kept_alive)
                self.assertEqual(len(new_calls), 1)
                self.assertEqual(mount_calls, 1)
                self.assertEqual(ws.jobs_completed, 2)
                self.assertEqual(ws.idle_timeout_sec, 1800)
                self.assertEqual(stop_calls, 0)

                p2 = submitted_payloads[1]
                self.assertIn("manifest_seeds", p2)
                self.assertTrue(p2["manifest_seeds"])
                self.assertIn("lexicon_cfg", p2)
                self.assertIn("etaling_cfg", p2)

                res = ws.stop(reason="user", force_colab_stop=True)
                self.assertTrue(res["verified"])
                self.assertEqual(stop_calls, 1)
                self.assertFalse(ws.active)
                self.assertEqual(ws.vm_cached_keys, set())
                self.assertEqual(ws.last_stop_reason, "user")

    def test_server_session_stop_and_emergency_stop_reset_warm_session(self) -> None:
        srv = server.create_server("127.0.0.1", 0, auth_token=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        fake_stopped = {
            "verified": True,
            "no_sessions": True,
            "rate_zero": True,
            "balance": 600.0,
            "sessions_text": "No active sessions found on server.",
            "usage_text": "Usage rate: 0.00/hr",
            "checked_at": "2026-12-20 18:36:00",
            "ok": True,
        }
        try:
            base = f"http://127.0.0.1:{port}"
            with mock.patch.object(runner, "colab_stop_all_verified", return_value=fake_stopped):
                for ep in ("/api/session/stop", "/api/colab/stop"):
                    server.WARM_SESSION.active = True
                    server.WARM_SESSION.worker_ready = True
                    server.WARM_SESSION.session = "bvmock"
                    server.WARM_SESSION.vm_cached_keys = {"k1"}
                    req = urllib.request.Request(
                        f"{base}{ep}",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        body = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(body["verified"])
                    self.assertFalse(server.WARM_SESSION.active)
                    self.assertEqual(server.WARM_SESSION.vm_cached_keys, set())
        finally:
            server.WARM_SESSION._stop_watchdog.set()
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
