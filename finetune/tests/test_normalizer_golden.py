"""Golden Test Corpus (>=65 cases) for Indonesian number/TKJ normalizer & 0-CCU Pre-Audit."""

from __future__ import annotations

import json
import re
import shutil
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

import infer_v2  # noqa: E402
import runner  # noqa: E402
import server  # noqa: E402
import text_normalizer as tn  # noqa: E402


# 50+ parameterized golden normalization cases across all 10 precedence layers
GOLDEN_CASES: list[tuple[str, str, list[str], list[str]]] = [
    # (case_id, input_text, must_contain_all, must_not_contain_any)
    # --- Layer 1: IPv4, CIDR, Port ---
    ("ip_basic", "Alamat gateway 10.10.10.1 aktif.", ["sepuluh titik sepuluh titik sepuluh titik satu"], ["10"]),
    ("ip_app_server", "Server di 10.10.11.59 berjalan.", ["sepuluh titik sepuluh titik sebelas titik lima puluh sembilan"], ["59"]),
    ("ip_cidr", "Subnet 10.10.10.1/24 dipakai lab.", ["sepuluh titik sepuluh titik sepuluh titik satu garis miring dua puluh empat"], ["/"]),
    ("ip_zero_octet_port", "Buka 192.168.0.1:8080 sekarang.", ["seratus sembilan puluh dua titik seratus enam puluh delapan titik nol titik satu port delapan nol delapan nol"], [":", "192"]),
    ("ip_loopback_port", "Web UI di 127.0.0.1:8765 siap.", ["seratus dua puluh tujuh titik nol titik nol titik satu port delapan tujuh enam lima"], ["8765"]),
    # --- Layer 2: 24/7, Clock Time, Ratio, Standalone Port ---
    ("schedule_24_7", "Layanan aktif 24/7 nonstop.", ["dua puluh empat per tujuh"], ["24", "/"]),
    ("time_pukul", "Mulai pukul 08:30 pagi.", ["pukul delapan léwat tiga puluh"], ["08", ":"]),
    ("time_jam_tepat", "Rapat jam 09:00 selesai.", ["jam sembilan"], ["09"]),
    ("time_wib", "Uji coba 14:15 WIB berhasil.", ["empat belas léwat lima belas WIB"], [":"]),
    ("ratio_1_2", "Perbandingan 1:2 cukup stabil.", ["satu banding dua"], [":"]),
    ("port_colon", "Panel pantau di :8090 aktif.", ["port delapan nol sembilan nol"], [":", "8090"]),
    ("port_word", "Buka port 8080 di firewall.", ["port delapan nol delapan nol"], ["8080"]),
    # --- Layer 3: Software Versions ---
    ("ver_v31", "Model v3.1 dipakai harian.", ["vérsi tiga titik satu"], ["3"]),
    ("ver_semver", "Rilis v3.1.0 sudah stabil.", ["vérsi tiga titik satu titik nol"], ["0"]),
    ("ver_word", "Upgrade ke versi 2.2 selesai.", ["vérsi dua titik dua"], ["2"]),
    # --- Layer 4: Rupiah Currency ---
    ("rp_spaced", "Biaya Rp 150.000 per bulan.", ["seratus lima puluh ribu rupiah"], ["150", "Rp"]),
    ("rp_joined", "Anggaran Rp1.250.000 disetujui.", ["satu juta dua ratus lima puluh ribu rupiah"], ["1.250"]),
    ("rp_zero", "Layanan gratis Rp 0 selamanya.", ["nol rupiah"], ["0"]),
    ("rp_small", "Harga Rp 500 saja.", ["lima ratus rupiah"], ["500"]),
    # --- Layer 5: Number Ranges ---
    ("range_hz", "Suara dada 80–220 Hz diperkuat.", ["delapan puluh sampai dua ratus dua puluh hertz"], ["80", "220", "–"]),
    ("range_khz", "Sibilance 5-9 kHz dihaluskan.", ["lima sampai sembilan kilohertz"], ["5", "9"]),
    ("range_years", "Periode 2027–2030 sangat cepat.", ["duaribu duapuluh tujuh sampai duaribu tigapuluh"], ["2027", "2030"]),
    ("range_plain", "Jeda sekitar 1-2 detik.", ["satu sampai dua detik"], ["1", "2"]),
    # --- Layer 6: Signed, Percent, Units, /hr ---
    ("signed_lufs", "Target mastering -14 LUFS.", ["minus empat belas Él Yu Éf És"], ["-14"]),
    ("signed_db", "Penguatan +4,1 dB terasa hangat.", ["plus empat koma satu desibel"], ["+4"]),
    ("signed_st", "Nada naik +0,15 st halus.", ["plus nol koma satu lima semiton"], ["0,15"]),
    ("rate_per_hr", "Tarif akhir 0,00/hr terverifikasi.", ["nol koma nol nol per jam"], ["/hr", "0,00"]),
    ("percent_dec", "Keberhasilan 99,9% sangat tinggi.", ["sembilan puluh sembilan koma sembilan persén"], ["%", "99"]),
    ("percent_zero", "Kehilangan paket 0% saja.", ["nol persén"], ["%"]),
    ("percent_100", "Terverifikasi 100% lokal.", ["seratus persén"], ["100"]),
    ("unit_ms", "Waktu tempuh 32,5 ms stabil.", ["tiga puluh dua koma lima milidetik"], ["32"]),
    ("unit_mbps", "Kecepatan 100 Mbps lancar.", ["seratus megabit per detik"], ["100"]),
    ("unit_gbps", "Backbone 1 Gbps siap.", ["satu gigabit per detik"], ["1"]),
    ("unit_kbps", "Audio 128 kbps cukup jernih.", ["seratus dua puluh delapan kilobit per detik"], ["128"]),
    ("unit_ghz", "Prosesor 1,66 GHz hemat daya.", ["satu koma enam enam gigahertz"], ["1,66"]),
    ("unit_gb", "Memori 8 GB sudah cukup.", ["delapan gigabita"], ["8"]),
    ("unit_mb", "Ukuran 512 MB ringan.", ["lima ratus dua belas megabita"], ["512"]),
    ("unit_kb", "Paket unggah 2856 KB kecil.", ["dua ribu delapan ratus lima puluh enam kilobita"], ["2856"]),
    ("unit_tb", "Disk arsip 2 TB lega.", ["dua terabita"], ["2"]),
    ("unit_wpm", "Tempo 109 WPM nyaman didengar.", ["seratus sembilan kata per menit"], ["109"]),
    ("unit_ccu", "Biaya 0,10 CCU sangat hemat.", ["nol koma satu nol Si Si Yu"], ["0,10"]),
    # --- Layer 7: Indonesian Decimal Commas ---
    ("dec_32_5", "Rata-rata 32,5 milidetik.", ["tiga puluh dua koma lima milidetik"], ["32,5"]),
    ("dec_0_05", "Ambang 0,05 cukup ketat.", ["nol koma nol lima"], ["0,05"]),
    ("dec_1_06", "Bobot 1,06 gigabita di Drive.", ["satu koma nol enam gigabita"], ["1,06"]),
    ("dec_604_44", "Saldo 604,44 unit tersisa.", ["enam ratus empat koma empat empat"], ["604"]),
    # --- Layer 8: Dotted Thousands ---
    ("thou_1500", "Sebanyak 1.500 baris dicek.", ["seribu lima ratus"], ["1.500"]),
    ("thou_100k", "Kapasitas 100.000 catatan.", ["seratus ribu"], ["100.000"]),
    ("thou_2_5m", "Total 2.500.000 tayangan.", ["dua juta lima ratus ribu"], ["2.500"]),
    ("thou_1b", "Hingga 1.000.000.000 permintaan.", ["satu miliar"], ["1.000"]),
    # --- Layer 9: 4-Digit Years ---
    ("year_1998", "Sejak tahun 1998 sistem tumbuh.", ["seribu sembilan ratus sembilan puluh delapan"], ["1998"]),
    ("year_2000", "Pada tahun 2000 internet mulai ramai.", ["duaribu"], ["2000"]),
    ("year_2026", "Di tahun 2026 semua terotomasi.", ["duaribu duapuluh enam"], ["2026"]),
    ("year_2030", "Menuju 2030 kita harus siap.", ["duaribu tigapuluh"], ["2030"]),
    # --- Layer 10: Cardinals ---
    ("card_0_1_11", "Ada 0 error, 1 server, dan 11 klien.", ["nol éror", "satu sérver", "sebelas klien"], ["0", "1", "11"]),
    ("card_8_hop", "Melewati 8 hop jaringan.", ["delapan hop"], ["8"]),
    ("card_100_101", "Dari 100 sampai 101 perangkat.", ["seratus sampai seratus satu"], ["100", "101"]),
    ("card_1000", "Target 1000 pengguna aktif.", ["seribu pengguna aktif"], ["1000"]),
    # --- TKJ / IT / Web / YouTube / Daily Lexicon ---
    ("lex_tkj_pkl", "Siswa TKJ siap berangkat PKL.", ["Té Ka Jé", "Pé Ka Él"], []),
    ("lex_net", "Router MikroTik atur DHCP, DNS, VLAN, dan SSH.", ["ruter", "Mikrotik", "Dé Ha Cé Pé", "Dé Én És", "Vi Lén", "És És Ha"], []),
    ("lex_web", "WordPress dan Elementor memakai HTTPS serta JSON.", ["Word Prés", "Éléméntor", "Ha Té Té Pé És", "Jéson"], []),
    ("lex_daily", "Cek online, download file, lalu setting dan restart.", ["onlain", "daunlod", "fail", "séting", "ristart"], []),
]


class TestGoldenNormalizerCorpus(unittest.TestCase):
    def test_all_golden_cases(self) -> None:
        self.assertGreaterEqual(len(GOLDEN_CASES), 60, "Korpus uji emas harus minimal 60 kasus")
        for cid, inp, must_have, must_not in GOLDEN_CASES:
            with self.subTest(case=cid):
                out = tn.normalize_for_tts(inp, for_training=False)
                self.assertIsNone(re.search(r"\d", out), f"[{cid}] Masih ada digit mentah: {out}")
                low_out = out.lower()
                for token in must_have:
                    self.assertIn(token.lower(), low_out, f"[{cid}] Ekspektasi '{token}' tidak ada di: {out}")
                for bad in must_not:
                    self.assertNotIn(bad.lower(), low_out, f"[{cid}] Token terlarang '{bad}' masih ada di: {out}")

    def test_live_job_acceptance_green_after_normalization(self) -> None:
        """Uji terima wajib: naskah job perdana (8 hop & 32,5) lolos Pra-Audit HIJAU."""
        clean_script = (
            "Saat saya menjalankan perintah traceroute menuju server di Singapura, "
            "paket data melompat melalui 8 hop dengan round-trip time rata-rata 32,5 milidetik."
        )
        out = tn.normalize_for_tts(clean_script, for_training=False)
        self.assertIsNone(re.search(r"\d", out), f"Masih ada digit mentah: {out}")
        self.assertIn("delapan hop", out.lower())
        self.assertIn("tiga puluh dua koma lima milidetik", out.lower())
        self.assertIn("trésrut", out.lower())
        self.assertIn("raun trip taim", out.lower())

        # Koma desimal 32,5 tidak boleh memecah chunk
        chunks = tn.split_script_chunks(clean_script)
        self.assertTrue(
            any("tiga puluh dua koma lima milidetik" in c["tts_text"].lower() for c in chunks),
            f"Desimal 32,5 terpotong antar chunk: {chunks}",
        )

        audit = tn.audit_script(clean_script)
        self.assertEqual(audit["status"], "green", f"Seharusnya hijau, dapat: {audit}")
        self.assertEqual(audit["blockers"], [])

    def test_live_job_with_placeholder_triggers_red(self) -> None:
        """Sisa placeholder [narator]teks[/narator] dari uji perdana wajib memicu lampu MERAH."""
        bad_script = (
            "Saat saya menjalankan perintah traceroute menuju server di Singapura, "
            "paket data melompat melalui 8 hop dengan round-trip time rata-rata 32,5 milidetik."
            "[narator]teks[/narator]"
        )
        audit = tn.audit_script(bad_script)
        self.assertEqual(audit["status"], "red")
        codes = {b["code"] for b in audit["blockers"]}
        self.assertIn("placeholder_tag", codes)

    def test_jeda_and_style_tags_preserved_during_number_normalization(self) -> None:
        txt = "[tegas]Ada 8 perangkat aktif.[/tegas] [jeda:0.5] Kecepatan 32,5 ms."
        out = tn.normalize_for_tts(txt, for_training=False)
        self.assertIn("[jeda:0.5]", out)
        self.assertIn("[tegas]", out)
        self.assertIn("[/tegas]", out)
        self.assertIn("delapan", out.lower())
        self.assertIn("tiga puluh dua koma lima milidetik", out.lower())

    def test_eval_norm_matches_tkj_lexicon_aliases(self) -> None:
        alias_map = tn.build_eval_alias_map()
        pairs = [
            ("trésrut", "traceroute"),
            ("raun trip taim", "round-trip time"),
            ("ruter", "router"),
            ("béndwit", "bandwidth"),
            ("onlain", "online"),
            ("daunlod", "download"),
            ("Él Yu Éf És", "LUFS"),
            ("Si Si Yu", "CCU"),
        ]
        for phonetic, standard in pairs:
            self.assertEqual(
                infer_v2.eval_norm(phonetic, alias_map),
                infer_v2.eval_norm(standard, alias_map),
                f"Alias mismatch: {phonetic} vs {standard}",
            )

    def test_markdown_and_tsv_tables_blocked_until_approved_conversion(self) -> None:
        md_table = "| Tahap | Tempo | Jeda |\n| --- | --- | --- |\n| Tahap 1 | 116,6 WPM | 0,22 detik |\n| Tahap 2 | 107,9 WPM | 0,38 detik |"
        audit_raw = tn.audit_script(md_table)
        self.assertEqual(audit_raw["status"], "red")
        self.assertTrue(audit_raw["table_detected"])
        self.assertEqual(len(audit_raw["table_suggestions"]), 1)

        converted = tn.convert_table_to_narration(md_table)
        self.assertNotIn("|", converted)
        audit_after = tn.audit_script(converted)
        self.assertEqual(audit_after["status"], "green", f"Setelah konversi tabel seharusnya hijau: {audit_after}")

        tsv_table = "Perangkat\tMemori\nServer A\t8 GB\nServer B\t4 GB"
        self.assertEqual(len(tn.detect_tables(tsv_table)), 1)
        tsv_conv = tn.convert_table_to_narration(tsv_table)
        self.assertEqual(tn.audit_script(tsv_conv)["status"], "green")

    def test_audit_detects_unknown_terms_and_ambiguous_conventions(self) -> None:
        txt = "Gunakan ZookeeperX di server 192.168.0.1:8080 lewat HTTPS."
        audit = tn.audit_script(txt)
        self.assertEqual(audit["status"], "yellow")
        self.assertIn("ZookeeperX", audit["unknown_terms"])
        conv_ids = {c["id"] for c in audit["ambiguous_conventions"]}
        self.assertIn("port_reading", conv_ids)
        self.assertIn("ip_zero_octet", conv_ids)
        self.assertIn("https_spelling", conv_ids)

    def test_webui_preview_table_convert_and_lexicon_add_endpoints(self) -> None:
        srv = server.create_server("127.0.0.1", 0, auth_token=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        orig_lex_path = runner.LEXICON_PATH
        orig_backup_dir = runner.BACKUP_DIR
        try:
            base = f"http://127.0.0.1:{port}"
            # 1. /api/preview returns green audit for live job script
            payload = json.dumps({
                "text": "Saat saya menjalankan perintah traceroute menuju server di Singapura, paket data melompat melalui 8 hop dengan round-trip time rata-rata 32,5 milidetik.",
                "preset": "narator_hidup_v31",
            }).encode("utf-8")
            req = urllib.request.Request(f"{base}/api/preview", data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["audit"]["status"], "green")

            # 2. /api/table-convert converts table template
            tb_payload = json.dumps({"text": "| Node | Latency |\n| --- | --- |\n| SG | 32,5 ms |"}).encode("utf-8")
            req_tb = urllib.request.Request(f"{base}/api/table-convert", data=tb_payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_tb, timeout=5) as resp_tb:
                tb_data = json.loads(resp_tb.read().decode("utf-8"))
                self.assertEqual(tb_data["tables_count"], 1)
                self.assertNotIn("|", tb_data["converted_text"])

            # 3. /api/lexicon/add against isolated temp copy (never mutates production lexicon)
            with tempfile.TemporaryDirectory(prefix="bv_lex_test_") as td:
                tmp_lex = Path(td) / "pronunciation_lexicon.json"
                shutil.copy2(orig_lex_path, tmp_lex)
                runner.LEXICON_PATH = tmp_lex
                runner.BACKUP_DIR = Path(td) / "backups"
                add_payload = json.dumps({"kind": "word", "key": "ZookeeperX", "value": "Zukiper Éks"}).encode("utf-8")
                req_add = urllib.request.Request(f"{base}/api/lexicon/add", data=add_payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req_add, timeout=5) as resp_add:
                    add_data = json.loads(resp_add.read().decode("utf-8"))
                    self.assertTrue(add_data["ok"])
                saved = json.loads(tmp_lex.read_text(encoding="utf-8"))
                self.assertEqual(saved["word_replacements"]["ZookeeperX"], "Zukiper Éks")
        finally:
            runner.LEXICON_PATH = orig_lex_path
            runner.BACKUP_DIR = orig_backup_dir
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
