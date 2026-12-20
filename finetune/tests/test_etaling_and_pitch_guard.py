"""Unit tests for binary e-taling core lexicon, phonetic protection, homographs, and pitch guard (0 CCU)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FINETUNE_DIR = BASE_DIR / "finetune"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))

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


if __name__ == "__main__":
    unittest.main()
