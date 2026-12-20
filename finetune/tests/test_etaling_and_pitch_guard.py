"""Unit tests for binary e-taling core lexicon, phonetic protection, homographs, and pitch guard (0 CCU)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FINETUNE_DIR = BASE_DIR / "finetune"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))

import infer_v2  # noqa: E402
import text_normalizer as tn  # noqa: E402


TEN_ETALING_SENTENCES: list[tuple[str, list[str], list[str]]] = [
    (
        "Elektron bergerak dari anoda menuju katoda melalui elektrolit.",
        ["éléktron", "bergerak", "éléktrolit"],
        ["bérgérak", "bérgerak"],
    ),
    (
        "Sistem ini bekerja paralel dengan dua sel sekaligus.",
        ["sistem", "bekerja", "paralél", "sél"],
        ["sistém", "békerja", "bekérja"],
    ),
    (
        "Prosesor ponsel mengendalikan arus pengisian secara bertahap.",
        ["prosésor", "ponsél", "mengendalikan"],
        ["mégendalikan", "mengéndalikan"],
    ),
    (
        "Setiap sore saya memeriksa merek dan kondisi baterai.",
        ["setiap", "soré", "memeriksa", "mérek"],
        ["sétiap", "mémériksa", "mérék"],
    ),
    (
        "Jeda tegangan membuat kabel terasa lebih lega.",
        ["jeda", "tegangan", "membuat", "kabel", "terasa", "lebih", "lega"],
        ["jéda", "tégangan", "kabél", "lébih", "léga"],
    ),
    (
        "Baterai tetap aman selama suhunya terjaga.",
        ["tetap", "selama", "terjaga"],
        ["tétap", "sélama", "térjaga"],
    ),
    (
        "Ketebalannya hanya beberapa milimeter saja.",
        ["ketebalannya", "beberapa", "miliméter"],
        ["kétébalannya", "béberapa"],
    ),
    (
        "Kerja sama kedua sel membuat pengisian lebih cepat.",
        ["kerja", "kedua", "sél", "lebih", "cepat"],
        ["kérja", "kédua", "cépat"],
    ),
    (
        "Rasanya lega ketika daya kembali penuh.",
        ["lega", "ketika", "kembali", "penuh"],
        ["léga", "kétika", "kémbali", "pénuh"],
    ),
    (
        "Lapisan kertas pemisah menjaga kedua elektroda tetap terpisah.",
        ["kertas", "pemisah", "éléktroda", "tetap", "terpisah"],
        ["kértas", "pémisah", "térpisah"],
    ),
]


class TestEtalingLexiconAndProtection(unittest.TestCase):
    def setUp(self) -> None:
        tn._ETALING_CACHE.clear()

    def test_etaling_lexicon_hygiene_and_binary_only(self) -> None:
        data = json.loads((FINETUNE_DIR / "etaling_lexicon.json").read_text(encoding="utf-8"))
        exact = data.get("exact_words") or {}
        homographs = data.get("homographs") or {}
        self.assertGreater(len(exact), 2500)
        self.assertLess(len(exact), 6000, "Kamus harus kamus inti, bukan 59k turunan")
        self.assertGreaterEqual(len(homographs), 25)
        self.assertLessEqual(len(homographs), 40)
        self.assertNotIn("sistem", exact, "sistem dipertahankan pepet sesuai audio latih v4")
        self.assertNotIn("per", exact, "per adalah homograf dengan default pepet")
        self.assertNotIn("popularitas", exact)
        for k, v in exact.items():
            self.assertIn("e", k, f"Entri tanpa 'e': {k}")
            self.assertNotEqual(k, v, f"Entri no-op k==v: {k}")
            for bad in ("è", "È", "ê", "Ê"):
                self.assertNotIn(bad, v, f"Diakritik non-biner pada {k} -> {v}")

    def test_ten_etaling_sentences_marked_correctly(self) -> None:
        for idx, (sent, must_have, must_not) in enumerate(TEN_ETALING_SENTENCES, 1):
            with self.subTest(sentence=idx):
                out = tn.normalize_for_tts(sent, for_training=False)
                for bad_ch in ("è", "È", "ê", "Ê"):
                    self.assertNotIn(bad_ch, out)
                low = out.lower()
                for tok in must_have:
                    self.assertIn(tok, low, f"Kalimat #{idx} kehilangan '{tok}': {out}")
                for bad in must_not:
                    self.assertNotIn(bad, low, f"Kalimat #{idx} salah menandai '{bad}': {out}")

    def test_pronunciation_lexicon_outputs_protected_from_etaling(self) -> None:
        txt = "Aplikasi open-source dan self-hosted berjalan di server, router, serta charger cepat."
        out = tn.normalize_for_tts(txt, for_training=False)
        low = out.lower()
        self.assertIn("open sors", low)
        self.assertIn("self hostid", low)
        self.assertIn("sérver", low)
        self.assertIn("ruter", low)
        self.assertIn("carjer", low)
        self.assertNotIn("opén", low)
        self.assertNotIn("sélf", low)
        self.assertNotIn("rutér", low)
        self.assertNotIn("carjér", low)

        # Indonesian reduplications in phrase_replacements must STILL receive e-taling
        redup = tn.normalize_for_tts("Langkahnya berbeda-beda dan jangan bertele-tele.", for_training=False)
        self.assertIn("berbéda béda", redup.lower())
        self.assertIn("bertélé télé", redup.lower())

        # ASR alias for charger -> carjer
        alias_map = tn.build_eval_alias_map()
        self.assertEqual(alias_map.get("carjer"), "charger")

    def test_homograph_layer1_layer2_and_preaudit_yellow(self) -> None:
        # Layer 2 context match (±2 words) -> resolved & green pre-audit
        cases_matched = [
            ("Siswa ikut apel pagi bersama.", "apél"),
            ("Saya makan buah apel manis.", "apel"),
            ("Kami duduk di teras rumah depan.", "téras"),
            ("Pejabat teras kementerian hadir.", "teras"),
            ("Kesehatan mental harus dijaga.", "méntal"),
            ("Bola langsung mental jauh.", "mental"),
            ("Tambahkan kecap manis secukupnya.", "kécap"),
            ("Kecepatan seratus megabit per detik.", "per"),
            ("Bengkel mengganti per suspensi motor.", "pér"),
            ("Kami berangkat ke Kota Serang kemarin.", "Sérang"),
        ]
        for sent, expected in cases_matched:
            with self.subTest(sent=sent):
                out = tn.normalize_for_tts(sent, for_training=False)
                self.assertIn(expected, out, f"Ekspektasi '{expected}' tidak ada di: {out}")
                audit = tn.audit_script(sent)
                self.assertEqual(audit["status"], "green", f"Seharusnya hijau untuk konteks cocok: {audit}")

        # Layer 1 fallback (no ±2 neighbor cue) -> default + yellow warning in pre-audit
        ambig_sent = "Saya sedang melihat teras itu sekarang."
        out_ambig = tn.normalize_for_tts(ambig_sent, for_training=False)
        self.assertIn("téras", out_ambig.lower())
        audit_ambig = tn.audit_script(ambig_sent)
        self.assertEqual(audit_ambig["status"], "yellow", f"Homograf tanpa konteks wajib kuning: {audit_ambig}")
        conv_ids = {c["id"] for c in audit_ambig["ambiguous_conventions"]}
        self.assertIn("homograph_teras", conv_ids)
        warn_codes = {w["code"] for w in audit_ambig["warnings"]}
        self.assertIn("ambiguous_homograph", warn_codes)

    def test_explicit_root_beats_clitic_and_clitics_work(self) -> None:
        out = tn.normalize_for_tts("Elektronnya bergerak dan mereknya jelas serta sorenya cerah.", for_training=False)
        low = out.lower()
        self.assertIn("éléktronnya", low)
        self.assertIn("méreknya", low)
        self.assertIn("sorénya", low)


class TestPresetKonten01AndPitchGuard(unittest.TestCase):
    def test_konten01_v4_derived_without_mutating_permanent_presets(self) -> None:
        cfg = json.loads((FINETUNE_DIR / "voice_presets_v2.json").read_text(encoding="utf-8"))
        presets = cfg["presets"]
        base = presets["datar_informatif_v4"]
        derived = presets["konten01_v4"]

        # Permanent preset untouched
        self.assertEqual(base["temperature"], 0.64)
        self.assertEqual(base["pause_clause_sec"], 0.28)
        self.assertEqual(base["pause_sentence_sec"], 0.58)
        self.assertEqual(base["pause_paragraph_sec"], 0.95)

        # Derived preset has exactly 3 parameter changes
        self.assertEqual(derived["temperature"], 0.50)
        self.assertEqual(derived["pause_clause_sec"], 0.38)
        self.assertEqual(derived["pause_sentence_sec"], 0.62)
        for same_key in (
            "ref", "exaggeration", "cfg_weight", "speed", "pitch_semitone",
            "pause_colon_sec", "pause_exclamation_sec", "pause_question_sec", "pause_paragraph_sec",
        ):
            self.assertEqual(derived[same_key], base[same_key], f"Field {same_key} seharusnya tetap sama")

        # Low-temp retry schedule must never raise temp above 0.50
        sched = infer_v2.build_retry_schedule(0.50, 0.58)
        self.assertEqual(len(sched), 5)
        for temp_v, _, _ in sched:
            self.assertLessEqual(temp_v, 0.50)

    def test_evaluate_pitch_guard_bounds(self) -> None:
        # First chunk (no history) never triggers
        pg0 = infer_v2.evaluate_pitch_guard(120.0, [])
        self.assertFalse(pg0["checked"])
        self.assertFalse(pg0["triggered"])

        # Within +/- 1.5 semitones of 120 Hz (~110.0 to ~130.8 Hz) -> no trigger
        pg_ok = infer_v2.evaluate_pitch_guard(128.0, [119.0, 120.0, 121.0], max_dev_st=1.5)
        self.assertTrue(pg_ok["checked"])
        self.assertFalse(pg_ok["triggered"])
        self.assertEqual(pg_ok["running_median_hz"], 120.0)

        # Above +1.5 st (135 Hz vs 120 Hz = +2.04 st) -> trigger
        pg_hi = infer_v2.evaluate_pitch_guard(135.0, [119.0, 120.0, 121.0], max_dev_st=1.5)
        self.assertTrue(pg_hi["triggered"])
        self.assertGreater(pg_hi["delta_st"], 1.5)

        # Below -1.5 st (105 Hz vs 120 Hz = -2.31 st) -> trigger
        pg_lo = infer_v2.evaluate_pitch_guard(105.0, [119.0, 120.0, 121.0], max_dev_st=1.5)
        self.assertTrue(pg_lo["triggered"])
        self.assertLess(pg_lo["delta_st"], -1.5)

    def test_synthesize_script_pitch_guard_retries_max3_and_reports(self) -> None:
        presets_cfg = json.loads((FINETUNE_DIR / "voice_presets_v2.json").read_text(encoding="utf-8"))

        class _FakeArr(list):
            def __mul__(self, other):
                return _FakeArr([0.1] * len(self))

        class _FakeNP:
            float32 = float

            @staticmethod
            def random_default_rng(_seed):
                return None

            @staticmethod
            def concatenate(parts):
                out = _FakeArr()
                for p in parts:
                    out.extend(p)
                return out

            @staticmethod
            def sqrt(x):
                return x ** 0.5

            @staticmethod
            def mean(arr):
                return 0.01

            @staticmethod
            def log10(x):
                import math
                return math.log10(x)

            class random:
                @staticmethod
                def default_rng(_seed):
                    return None

        # Chunk 1: anchor 120 Hz.
        # Chunk 2: initial 138 Hz (+2.42 st -> trigger), pg retry 1 -> 136 Hz, pg retry 2 -> 122 Hz (resolved, stop early!).
        # Chunk 3: initial 140 Hz (+2.66 st -> trigger), all 3 pg retries stay >1.5 st (137, 134, 135) -> max 3 retries, picks closest 134 Hz.
        pitch_seq = iter([
            120.0,                 # S1.C1 initial
            138.0, 136.0, 122.0,   # S1.C2 initial + 2 pg retries (resolves on retry 2)
            140.0, 137.0, 134.0, 135.0,  # S1.C3 initial + 3 pg retries (caps at 3, picks 134.0)
            122.0,                 # section pitch
            122.0,                 # full pitch
        ])

        def fake_measure_pitch(_arr, _sr):
            hz = next(pitch_seq)
            return {"duration_sec": 2.0, "p10_hz": hz - 10.0, "p50_hz": hz, "p90_hz": hz + 10.0, "range_semitone": 3.0}

        def fake_eval(_w, _arr, _sr, target_text, max_wpm=160.0, measure_pitch=False, alias_map=None):
            res = infer_v2.classify_chunk_metrics(target_text, target_text, 2.0, 0.05, max_wpm=max_wpm, alias_map=alias_map)
            res["pitch"] = fake_measure_pitch(_arr, _sr) if measure_pitch else {"duration_sec": 2.0, "p10_hz": None, "p50_hz": None, "p90_hz": None, "range_semitone": 0.0}
            return res

        with (
            mock.patch.object(infer_v2, "np", _FakeNP),
            mock.patch.object(infer_v2, "resolve_ref_path", return_value=Path("ref.wav")),
            mock.patch.object(infer_v2, "synth_raw", return_value=_FakeArr([0.1, 0.1])),
            mock.patch.object(infer_v2, "apply_prosody_arr", side_effect=lambda a, *args, **kw: (a, "identity")),
            mock.patch.object(infer_v2, "trim_chunk_edges", side_effect=lambda a, _sr: a),
            mock.patch.object(infer_v2, "make_pause_buffer", return_value=_FakeArr([0.0])),
            mock.patch.object(infer_v2, "measure_pitch_arr", side_effect=fake_measure_pitch),
            mock.patch.object(infer_v2, "evaluate_chunk_candidate", side_effect=fake_eval),
        ):
            _, summary = infer_v2.synthesize_script(
                model=None,
                whisper=None,
                sr=24000,
                sections=["Kalimat pertama selesai. Kalimat kedua selesai. Kalimat ketiga selesai."],
                preset_name="konten01_v4",
                presets_cfg=presets_cfg,
                use_rb=False,
                lexicon_path=FINETUNE_DIR / "pronunciation_lexicon.json",
                etaling_path=FINETUNE_DIR / "etaling_lexicon.json",
                pitch_guard_enabled=True,
                pitch_guard_max_st=1.5,
                pitch_guard_max_retries=3,
            )

        chunks = summary["sections"][0]["chunks"]
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["pitch_guard"]["retries_used"], 0)
        self.assertFalse(chunks[0]["pitch_guard"]["triggered"])

        self.assertTrue(chunks[1]["pitch_guard"]["triggered"])
        self.assertEqual(chunks[1]["pitch_guard"]["retries_used"], 2)
        self.assertTrue(chunks[1]["pitch_guard"]["resolved"])
        self.assertEqual(chunks[1]["p50_hz"], 122.0)

        self.assertTrue(chunks[2]["pitch_guard"]["triggered"])
        self.assertEqual(chunks[2]["pitch_guard"]["retries_used"], 3)
        self.assertFalse(chunks[2]["pitch_guard"]["resolved"])
        self.assertEqual(chunks[2]["p50_hz"], 134.0)

        self.assertEqual(summary["total_pitch_retries"], 5)
        self.assertEqual(len(summary["pitch_guard_triggered_chunks"]), 2)


if __name__ == "__main__":
    unittest.main()
