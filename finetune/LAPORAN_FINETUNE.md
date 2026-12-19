# Laporan Fine-Tuning Chatterbox-TTS-Indonesian (T3) — Suara Narator Beng (`v1`)

**Tanggal:** 18 Desember 2026  
**Hardware Colab:** Tesla T4 (`14.56 GB VRAM`, precision `bf16`)  
**Status Runtime Colab Saat Ini:** Dihentikan bersih (`No active sessions found`, `Usage rate: 0.00/hr`, `Active assignments: 0`)  
**Biaya Compute Units (Terukur):** `609.71` → **`609.11 CCU`** (**terpakai `0.60 CCU`** untuk seluruh persiapan dataset + training + evaluasi A/B + demo preset)

---

## 1. Ringkasan Dataset (`11` Rekaman Audacity → `138` Klip Bersih)
Seluruh 11 file WAV dari `C:\Users\NOMENA\Documents\Audacity\` dikonversi ke 16 kHz mono FLAC (`25.28 MB` total) dengan filter `highpass=f=70`, lalu dipotong dan ditranskripsi otomatis menggunakan `faster-whisper large-v3-turbo` (`language="id"`).

- **Total audio mentah:** `1.300,95 detik` (**21,68 menit**)
- **Lolos QC & masuk dataset:** **`138 klip`** (`1.128,92 detik` / **18,82 menit**)
- **Ditolak QC** *(terlalu pendek/lambat <65 WPM atau potongan tak lengkap)*: `8 klip`
- **Kecepatan bicara dataset (WPM):** min `66.9`, median `106.7`, maks `176.0` WPM

| Gaya | Sumber Rekaman | Klip Lolos | Total Durasi |
| :--- | :--- | ---: | ---: |
| `natural` | `bagian1`, `bagian4`, `bagian5`, `suarabeng-bonus`, `suarabeng-natual`, `suarabeng2`, `suarabeng` | 95 klip | `793.45 detik` (`13.22 mnt`) |
| `tenang` | `bagian2`, `suarabeng-tenang` | 23 klip | `165.48 detik` (`2.76 mnt`) |
| `tegas` | `bagian3`, `suarabeng-tegas` | 20 klip | `169.99 detik` (`2.83 mnt`) |

Tambahan referensi baru: [ref-narator.wav](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/bank/ref-narator.wav) (`10.25 detik`, 24 kHz mono dari `bagian1.wav`).

---

## 2. Proses & Kurva Fine-Tuning T3
- **Base model:** `ResembleAI/chatterbox` + bobot Indonesia `grandhigh/Chatterbox-TTS-Indonesian` (`t3_cfg.safetensors`)
- **Parameter dilatih:** `532.404.224` parameter T3 (`t3.cond_enc.emotion_adv_fc`, Voice Encoder, dan S3Gen dibekukan agar kontrol `exaggeration` tetap responsif)
- **Split terstratifikasi:** `124` klip train / `14` klip validasi (menggunakan *cross-utterance conditioning* antar klip berbeda agar tidak terjadi *speaker-prompt leakage*)
- **Hiperparameter:** `lr = 1e-5` (warmup 10% + cosine decay), `batch_size = 2 x grad_accum 4` (eff `8`), `early_stopping_patience = 3`
- **Total waktu training:** `639.45 detik` (~10,66 menit)

| Epoch | Train Speech Loss | Val Text Loss | Val Speech Loss | Catatan |
| :---: | :---: | :---: | :---: | :--- |
| **0 (Baseline)** | — | `2.2811` | `4.6735` | Sebelum fine-tuning |
| **1** | `4.5499` | `1.7704` | `4.2527` | Terbaik |
| **2** | `4.0957` | `1.7491` | `4.0467` | Terbaik |
| **3** | `3.8495` | `1.9469` | `3.9720` | Terbaik |
| **4** | `3.6913` | `2.1889` | **`3.9430`** | **Best Checkpoint (`beng_t3_v1`)** |
| **5** | `3.4979` | `2.1763` | `3.9456` | Tanpa peningkatan (1/3) |
| **6** | `3.2490` | `2.2117` | `4.0031` | Tanpa peningkatan (2/3) |
| **7** | `2.9831` | `2.2580` | `4.0536` | Early stopping (3/3) |

- **Lokasi Model Permanen (Google Drive):** `/content/drive/MyDrive/beng-voice/models/beng_t3_v1.safetensors` (`1.064.842.928` bytes / **1.064,8 MB**)
- **Backup Evaluasi & Dataset (Google Drive):** `/content/drive/MyDrive/beng-voice/dataset_v1/` & `/content/drive/MyDrive/beng-voice/eval_v1/`

---

## 3. Hasil Evaluasi A/B: Zero-Shot vs Fine-Tuned (`beng_t3_v1`)
Diuji pada 4 kalimat narator dokumenter baru yang belum pernah ada di rekaman training (menguji frasa cepat `"Pernah enggak ya"`, koma bertingkat, `?`, dan `!`), dengan seed yang sama persis (`401–404`).

| Segmen & Gaya | Zero-Shot (`char / word`) | Fine-Tuned (`char / word`) | Pitch Range ZS → FT | Catatan Pengujian Audio & ASR |
| :--- | :---: | :---: | :---: | :--- |
| **1. `narator`** (`"Pernah enggak ya..."`) | `1.0000 / 1.0000` | `0.9839 / 0.9444` | `4.19` → `4.15 st` | FT lebih cepat (`127.4` vs `113.9` WPM) & warna suara lebih menyatu ke `p50=113.9 Hz`. ASR membaca `"enggak ya"` sbg `"hingga ya"`. |
| **2. `tenang`** (`"Ketika ritme diturunkan..."`) | `0.9845 / 0.8889` | **`1.0000 / 1.0000`** | `2.72` → **`4.80 st`** | **ZS salah baca** `"ritme"` → `"ritmo"` & `"jernih"` → `"cernih"`; **FT 100% sempurna**, lebih hangat (`p50=106.9 Hz`) & dinamis. |
| **3. `tegas`** (`"Faktanya, tidak sesederhana itu!..."`) | `0.9881 / 0.8500` | **`0.9961 / 0.9000`** | `6.42` → `6.40 st` | **ZS meleset parah** di `"sesederhana"` (terdengar `"sederhana"`) & `"sehebat"` (`"sahabat"`); **FT melafalkan keduanya utuh & tegas**. |
| **4. `natural`** (`"Di sisi lain, kebiasaan kecil..."`) | `0.9825 / 0.9545` | **`0.9965 / 0.9545`** | `7.72` → `7.07 st` | **ZS salah ucap** `"sepele"` → `"seperti"`; **FT melafalkan `"sepele"` dengan jelas**. |

---

## 4. Demo Kontrol Kustom (Pitch / Tempo / Ekspresi)
Di Colab, `ffmpeg` sudah mendukung filter **`rubberband`** (`formant=preserved`) sehingga perubahan kecepatan (`atempo`/tempo) dan pergeseran nada (`semitone`) tidak merusak warna vokal Beng. Diuji pada kalimat baru dengan model `beng_t3_v1`:

> *"Pada akhirnya, kecepatan hanyalah sebuah alat. Yang jauh lebih menentukan adalah ketenangan untuk memilih arah yang tepat."*

| Preset | Parameter | WPM | p50 Pitch | Pitch Range | ASR (`char / word`) |
| :--- | :--- | ---: | ---: | :---: | :---: |
| **`tenang_pelan`** | `speed=0.94x`, `pitch=-0.5 st`, `exag=0.35`, `cfg=0.35` | `116.3` | `104.47 Hz` | `4.68 st` | **`1.0000 / 1.0000`** |
| **`narator_standar`** | `speed=1.00x`, `pitch=0.0 st`, `exag=0.50`, `cfg=0.50` | `119.7` | `113.26 Hz` | `5.20 st` | **`1.0000 / 1.0000`** |
| **`tegas_berenergi`** | `speed=1.04x`, `pitch=+0.5 st`, `exag=0.75`, `cfg=0.62` | `135.3` | `127.87 Hz` | `6.80 st` | **`1.0000 / 1.0000`** |
| **`short_tiktok_padat`** | `speed=1.10x`, `pitch=+0.5 st`, `exag=0.70`, `cfg=0.65` | `142.5` | `122.10 Hz` | `4.78 st` | **`1.0000 / 1.0000`** |

Konfigurasi preset tersimpan di [voice_presets.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/finetune/voice_presets.json).

---

## 5. Berkas Hasil Lokal (Siap Didengarkan)
Semua MP3 sudah dinormalisasi ke `-14 LUFS` standar YouTube:
- **Perbandingan Langsung Segmen demi Segmen (ZS lalu FT):** [ab_perbandingan_langsung_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/ab_perbandingan_langsung_64k.mp3)
- **Full Narasi Hasil Fine-Tuning (`beng_t3_v1`):** [ab_finetuned_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/ab_finetuned_64k.mp3)
- **Full Narasi Zero-Shot (Pembanding Lama):** [ab_zeroshot_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/ab_zeroshot_64k.mp3)
- **Demo 4 Preset Kontrol (Tenang → Narator → Tegas → TikTok/Shorts):** [custom_kontrol_demo_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/custom_kontrol_demo_64k.mp3)
- **Data Mentah JSON:** [dataset_summary.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/dataset_summary.json), [training_history.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/training_history.json), [ft_eval_results.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_eval/ft_eval_results.json)
