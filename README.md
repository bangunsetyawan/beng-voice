# beng-voice

Pipeline kloning suara Text-to-Speech (TTS) Bahasa Indonesia untuk narasi konten YouTube, tutorial teknis, dan video esai berbasis **Chatterbox-TTS-Indonesian** (`grandhigh/Chatterbox-TTS-Indonesian`).

Dijalankan dengan prinsip hemat & *self-hosted*: orkestrasi lokal ringan di Windows (Python stdlib + FFmpeg lokal) dipadukan dengan GPU Google Colab T4 via `colab-cli`, tanpa menyimpan atau mengunduh bobot model `~1,06 GB` ke PC lokal.

---

## Ringkasan Evolusi Model

Seluruh checkpoint arsip tersimpan permanen di Google Drive (`/content/drive/MyDrive/beng-voice/models/`) dan tidak pernah ditimpa antar versi:

| Versi | Berkas Model (Drive) | Ringkasan Perubahan | Metrik Kunci Terverifikasi |
| :--- | :--- | :--- | :--- |
| **v1** | `beng_t3_v1.safetensors` | Fine-tune awal T3 (`11` rekaman / `138` klip, `18,82 mnt`) | 4 preset demo ASR `1.0000` |
| **v2** | `beng_t3_v2.safetensors` | Tambah blok fonetik `e`/`o` & intonasi (`12` rekaman / `202` klip, `28,15 mnt`) + `infer_v2.py` | Infer `v2.2`: `30/30` chunk `1.0000`, `107.9 WPM`, `6.40 st` |
| **v3** | `beng_t3_v3.safetensors` | Pemisahan eksplisit vokal `e` pepet (`/ə/`) vs `é` taling (`/e/`) via `etaling_lexicon.json` | `É ai`, `mémang`, `tergésér`, `éfisiénsi` = `1.0000` |
| **v3.1 (Default Aktif)** | `beng_t3_v3_1.safetensors` | Bedah token `é(402)`/`É(370)` *frozen-backbone* dari `v3` + preset `narator_hidup_v31` | Probe `tergeser` naik `0.7143 -> 0.9286`; sanity `e`-pepet identik bit-for-bit (`non_et_delta=0.0`); rentang nada `6.13 st` |
| **v4 (Baru — Uji Telinga)** | `beng_t3_v4.safetensors` | LoRA `r=24` dari `v3.1` (bekukan `é`/`É`, `20` rekaman / `377` klip, `52,70 mnt`) + 4 preset Blok A | Benchmark 30×3 (`90` klip): unggul di 6/6 kategori (`word_sim` `0.9237 -> 0.9384`, `spk_cos` tetap `0.9252`, `?` end-slope `+0.11 -> +0.76 st`, `é` LPC terjaga) |

Lihat catatan empiris lengkap di [`finetune/TUNING_FINDINGS_LOG.md`](finetune/TUNING_FINDINGS_LOG.md).

---

## Fitur Utama Saat Ini

1. **Web UI Lokal Satu-Klik (`webui/` & `beng-voice-ui.cmd`)**
   - Server HTTP lokal berbasis Python stdlib (`http://127.0.0.1:8765`, mendukung `--host 0.0.0.0` untuk akses mobile via Tailscale).
   - Editor naskah dengan toolbar sisip `[jeda:0.5]`, `[jeda:1.0]`, `[tenang]`, `[narator]`, `[tegas]` + **Pratinjau pemecahan (`0 CCU`)** dengan sorotan token `é`.
   - Kontrol penuh preset, model, referensi, slider prosodi (`exaggeration`, `cfg_weight`, `temperature`, `speed`, `pitch_semitone`), 6 slider jeda tanda baca, dan boost `?`/`!`.
   - Tab **Kamus Pelafalan** (edit langsung Kata/Singkatan, Frasa, dan E-taling `é` dengan backup otomatis & uji cepat) serta Tab **Riwayat**.
   - Orkestrasi otomatis Colab T4: nyalakan sesi → tampilkan URL OAuth Drive penuh di UI → verifikasi model di Drive (read-only) → render → unduh hasil → **auto-stop Colab ke `0.00/hr`** (plus tombol darurat) → mastering FFmpeg lokal.

2. **Mastering Broadcast Lokal (`0 CCU`, `finetune/master_audio.py`)**
   - Profil utama **`master_dokumenter_dinamis`**: target `-14 LUFS` (`LRA=10`), kompresi ringan (`ratio=2.2`), penguatan suara dada `80–220 Hz` (`+4,1 dB`), de-esser sibilance `5–9 kHz` (`-10,27 dB` peak), `flat_factor=0.0`, eksekusi ~3 detik di PC lokal.

3. **Kamus & Normalisasi Bahasa Indonesia**
   - [`finetune/text_normalizer.py`](finetune/text_normalizer.py): normalisasi kata ulang berhubung (`-`), tahun sambung `2000–2099`, tanda baca, pemecahan klausa seimbang, dan injeksi token `é`.
   - [`finetune/pronunciation_lexicon.json`](finetune/pronunciation_lexicon.json) & [`finetune/etaling_lexicon.json`](finetune/etaling_lexicon.json): kamus pelafalan istilah asing/singkatan (`AI -> É ai`, dst.) dan kamus e-taling `é`.
   - [`finetune/voice_presets_v2.json`](finetune/voice_presets_v2.json): kumpulan preset suara (utama: `narator_hidup_v31`).

---

## Cara Menjalankan Web UI Lokal

**Prasyarat lokal (Windows):**
- Python 3 (cukup stdlib, tanpa instalasi `torch`/`numpy` lokal)
- `ffmpeg` (mis. `C:\ffmpeg\bin\ffmpeg.exe`)
- `colab-cli` (`google-colab-cli`) sudah login akun Google Colab
- File audio referensi suara di folder lokal `bank/` (`ref-tegas.wav`, `ref-natural.wav`, `ref-narator.wav`, `ref-tenang.wav`) *(tidak disertakan di repositori Git demi privasi & ukuran)*

**Menjalankan:**
```powershell
# Klik ganda atau jalankan dari PowerShell:
.\beng-voice-ui.cmd

# Agar bisa dibuka dari HP (mis. via Tailscale):
.\beng-voice-ui.cmd --host 0.0.0.0 --port 8765
```

---

## Struktur Repositori

```text
beng-voice/
├── beng-voice-ui.cmd                  # Launcher klik-ganda Web UI lokal
├── LAPORAN.md                         # Laporan uji penerimaan awal Colab T4 & Chatterbox
├── webui/                             # Web UI lokal (stdlib HTTP server + UI responsif)
│   ├── server.py                      # REST API, static/Range audio server & shutdown hook
│   ├── runner.py                      # Orkestrator Colab, OAuth Drive, auto-stop & mastering
│   ├── remote/                        # Skrip helper yang dijalankan di VM Colab
│   └── static/                        # index.html, style.css, app.js
├── finetune/                          # Pipeline dataset, training v1-v4, inferensi & mastering
│   ├── infer_v2.py                    # Engine inferensi Colab (Whisper guard + rubberband DSP)
│   ├── infer_pipeline_v2.py           # Bootstrap venv312 & eksekutor inferensi di Colab
│   ├── text_normalizer.py             # Normalizer teks & pemecah klausa/jeda
│   ├── master_audio.py                # Engine mastering FFmpeg lokal (0 CCU)
│   ├── voice_presets_v2.json          # Definisi preset suara & path model Drive
│   ├── pronunciation_lexicon.json     # Kamus pelafalan kata/frasa & aturan tanda baca
│   ├── etaling_lexicon.json           # Kamus e-taling (é) Bahasa Indonesia
│   ├── ft_prepare_dataset*.py         # Pipeline persiapan dataset (v1-v4)
│   ├── ft_train_*.py                  # Pipeline training T3 (v1-v4) & frozen token surgery v3.1
│   ├── ft_eval_*.py                   # Skrip evaluasi objektif & turnamen checkpoint
│   ├── jobs/                          # Definisi job uji inferensi
│   ├── TUNING_FINDINGS_LOG.md         # Log master empiris v1-v4
│   ├── LAPORAN_FINETUNE.md            # Laporan fine-tuning v1
│   ├── LAPORAN_FINETUNE_V2.md         # Laporan fine-tuning v2
│   ├── naskah_rekam_finetune.md       # Naskah rekam v1 (Blok 1-5)
│   ├── naskah_rekam_v2_fonetik.md     # Naskah rekam v2 (Blok 6-8)
│   ├── naskah_rekam_v4_prosodi.md     # Naskah rekam v4 (Blok A + Blok 9-14)
│   └── PLAN_OPTIMASI_PIPELINE.md      # Roadmap optimasi normalizer, hemat Colab, v4 & skill
└── out*/                              # Manifest & laporan evaluasi JSON terverifikasi (tanpa audio biner)
```

---

## Dokumen & Rencana Lanjutan

- **Log Temuan & Kalibrasi Lengkap:** [`finetune/TUNING_FINDINGS_LOG.md`](finetune/TUNING_FINDINGS_LOG.md)
- **Draf Naskah Rekam Optimasi Suara v4 (Prosodi, `?`/`!`, Penekanan, Nada Datar & Istilah Sulit):** [`finetune/naskah_rekam_v4_prosodi.md`](finetune/naskah_rekam_v4_prosodi.md)
- **Roadmap Optimasi Pipeline & Hemat CCU Colab (Fase 1–4):** [`finetune/PLAN_OPTIMASI_PIPELINE.md`](finetune/PLAN_OPTIMASI_PIPELINE.md)

---

## Aturan Operasional Wajib

- **Jangan menimpa model lama:** arsip `.safetensors` (`v1`, `v2`, `v3`, `v3_1`, `v4`) di Google Drive bersifat permanen; model baru wajib memakai versi baru (mis. `beng_t3_v5.safetensors`).
- **Jangan unduh `.safetensors` ke PC lokal:** biarkan di Google Drive dan baca langsung saat sesi Colab berjalan.
- **Selalu matikan Colab setelah selesai:** pastikan `colab stop --all; colab sessions; colab usage` menunjukkan `No active sessions found on server.` dan `Usage rate: 0.00/hr`.
