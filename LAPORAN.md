# LAPORAN UJI PENERIMAAN — WIN-NOMENA COLAB GPU & CHATTERBOX-TTS-INDONESIAN

- **Tanggal:** 18 Desember 2026
- **Mesin eksekutor:** `WIN-NOMENA` (Windows 10, `uv 0.14.0`, `google-colab-cli 0.8.1`, `ffmpeg`)
- **Acuan SOP:** `BRIEF-WIN-NOMENA-COLAB.txt` (Mus, 18 Des 2026)
- **Status Akhir:** **LOLOS SEMUA UJI PENERIMAAN (1–4)**

---

## 1. Jalur & Uji Asap GPU (Penerimaan #1 & #2)

- **Jalur terpilih:** Jalur B (`google-colab-cli 0.8.1` via `uv`, binary `C:/Users/NOMENA/.local/bin/colab.exe`).
- **Uji asap GPU (`colab run --gpu T4 smoke_gpu.py`, durasi 24 dtk):**
  - Runtime host Colab: Python `3.13.18`, PyTorch `2.14.1+cu130`, `uv` `/usr/local/bin/uv`, `ffmpeg` `/usr/bin/ffmpeg`.
  - GPU: `Tesla T4` (`15360 MiB` / `14.56 GB` VRAM, driver `580.82.07`), `cuda_available: True`, matmul `1024×1024` sukses (`SELESAI_SEMUA`).
  - Runtime berhenti bersih (`No active sessions found on server`, `Usage rate: 0.00/hr`, `Active assignments: 0`).

---

## 2. Sintesis Chatterbox-TTS-Indonesian (Penerimaan #3)

- **Venv terisolasi di Colab:** Python `3.12.3` (`/content/venv312`), `torch 2.6.0+cu124`, `setuptools==80.9.0` (`pkg_resources_ok: True`), `resemble-perth` aktif (`PerthImplicitWatermarker`).
- **Model & bobot:** `ChatterboxTTS` (Apache-2.0) + checkpoint `grandhigh/Chatterbox-TTS-Indonesian` (`t3_cfg.safetensors` dimuat ke `model.t3`).
- **Parameter:** `exaggeration=0.5`, `cfg_weight=0.5`, `temperature=0.8`, jeda antar kalimat `0,35 dtk`.
- **Audio referensi:** `ref-universal.wav` dipotong langsung dari `C:/Users/NOMENA/Documents/Audacity/suarabeng2.wav` (`61,94–72,62 dtk`, durasi `10,68 dtk`, 44,1 kHz mono).
  - Transkrip referensi (ASR `faster-whisper large-v3-turbo`): *"Banyak orang langsung menilai hasil akhir tanpa melihat prosesnya. Padahal, jika kita periksa pelan-pelan, kita akan tahu di mana titik macetnya."*
  - Nada referensi (`librosa.pyin` 60–350 Hz): `p10 = 104,47 Hz`, `p50 = 117,94 Hz`, `p90 = 149,45 Hz`, **rentang `6,20 semitone`** (memenuhi syarat `>= 6 semitone`).

---

## 3. Hasil Gerbang Verifikasi ASR & Nada (Penerimaan #4)

Target gerbang: **kemiripan ASR `>= 0,85`** tiap kalimat dan **rentang nada `p10–p90 >= 5,0 semitone`** tiap kalimat.

| # | Durasi | Char Sim (ASR) | Word Sim (1-WER) | p10 / p50 / p90 (Hz) | Rentang Nada | Status |
|---|--------|----------------|------------------|----------------------|--------------|--------|
| 1 | 8,64 dtk | **1,0000** | **1,0000** | 106,29 / 120,00 / 146,89 | **5,60 st** | **LOLOS** |
| 2 | 9,92 dtk | **0,9962** | **0,9500** | 103,86 / 118,62 / 147,74 | **6,10 st** | **LOLOS** |
| 3 | 9,44 dtk | **1,0000** | **1,0000** | 102,67 / 120,00 / 142,38 | **5,66 st** | **LOLOS** |
| 4 | 10,96 dtk | **1,0000** | **1,0000** | 105,68 / 124,23 / 157,07 | **6,86 st** | **LOLOS** |

- **Teks target (4 kalimat universal, persona Nomena, sapaan "teman-teman"):**
  1. *"Halo teman-teman! Pernah nggak merasa hari berjalan begitu cepat, padahal banyak hal kecil yang belum sempat kita syukuri?"*
  2. *"Sebenarnya, perubahan besar dalam hidup jarang datang secara tiba-tiba; ia tumbuh dari kebiasaan sederhana yang kita jaga setiap hari."* (ASR menangkap *"sederhana"* sebagai *"senderhana"*, deviasi 1 huruf.)
  3. *"Ketika pikiran mulai terasa penuh, cobalah berhenti sejenak, tarik napas pelan, lalu fokus pada satu langkah paling penting di depan mata."*
  4. *"Kalau teman-teman punya cara sendiri untuk menjaga semangat tetap stabil, silakan tulis di kolom komentar, ya — sampai jumpa di pembahasan berikutnya!"*

---

## 4. Biaya CCU & Status Runtime

- **Saldo awal (`colab usage`):** `610,14 CCU`
- **Saldo akhir (`colab usage`):** `610,01 CCU`
- **Total biaya terukur (uji asap + setup venv + sintesis + ASR + unduh):** **`0,13 CCU`**
- **Status akhir runtime:** `No active sessions found on server`, `Usage rate: 0.00/hr`, `Active assignments: 0`.

---

## 5. Berkas Hasil Tersimpan Lokal

Lokasi folder: `c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/`

- `ref-universal.wav` (`942 KB`, 10,68 dtk)
- `out/gabungan_universal_64k.mp3` (`320.877 bytes` / ~313 KB, MP3 64 kbps mono 40,01 dtk — siap putar di HP Beng)
- `out/gabungan_universal.wav` (`1.920.524 bytes`, 40,01 dtk)
- `out/kalimat_01.wav` .. `out/kalimat_04.wav`
- `out/eval_results.json` (data mentah terukur lengkap)

---

## 6. Catatan Teknis & Sisa Masalah

- **Dua jebakan ekosistem Colab baru yang sudah tertangani di skrip:**
  1. `faster-whisper` gagal decode file via PyAV (`av.open(..., metadata_errors="ignore")`) → diselesaikan dengan memuat audio 16 kHz float32 lewat `librosa.load` langsung ke `whisper.transcribe(audio_16k)`.
  2. `ctranslate2` mencari `libcublas.so.12` sementara host Colab memakai CUDA 13 → diselesaikan dengan mengarahkan `LD_LIBRARY_PATH` ke `/content/venv312/lib/python3.12/site-packages/nvidia/*/lib`.
- **Sisa masalah:** Tidak ada blocker teknis. Tinggal **evaluasi telinga Beng** terhadap `out/gabungan_universal_64k.mp3` untuk memutuskan apakah kualitas timbre & intonasi Chatterbox-TTS-Indonesian sudah pas untuk dikunci sebagai mesin utama produksi.
