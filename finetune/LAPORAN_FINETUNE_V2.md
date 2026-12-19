# Laporan Fine-Tuning v2 — `beng_t3_v2.safetensors`

**Tanggal:** 19 Desember 2026 (00:10–00:45 WIB)  
**Lingkungan Training:** Google Colab **NVIDIA L4 (22,03 GB VRAM)**, presisi **`bf16`**, `batch_size=4 x grad_accum=2` (eff. batch `8`), `lr=6e-6 -> 5e-7`, `weight_decay=0.02`, `emotion_adv_fc` dibekukan.  
**Biaya Colab:** **`1,26 CCU`** (`609,11` → `607,85` CCU).  
**Status Sesi Akhir:** `No active sessions found on server`, `Usage rate: 0.00/hr`, `Active assignments: 0`.

---

## 1. Dataset Gabungan v2 (`12` File Audio)
- **Sumber:** 11 rekaman lama (`bagian1–5`, `suarabeng-bonus`, `suarabeng-tenang/natual/tegas`, `suarabeng`, `suarabeng2`) + rekaman baru kontinyu [bagian6-8.wav](file:///C:/Users/NOMENA/Documents/Audacity/bagian6-8.wav) (`710,75 dtk` / `11,85 mnt`).
- **Total Audio Mentah:** `33,53 menit` (`2.011,69 dtk`) → FLAC 16 kHz mono (`highpass=f=70`).
- **Hasil Segmentasi & Filter (`faster-whisper large-v3-turbo`):**
  - Lolos bersih: **`202 klip` (`28,15 menit` / `1.688,97 dtk`)**, `22 klip` ditolak.
  - Kontribusi `bagian6-8.flac`: **`68 klip` (`9,74 menit` / `584,31 dtk`)**.
  - Cakupan fonetik v2: `has_e_focus = 31 klip`, `has_o_focus = 38 klip`, `has_reduplication = 59 klip`, `has_question = 9 klip`.
  - Distribusi gaya (`style`): `natural = 145 klip (1.227,37 dtk)`, `tenang = 30 klip (231,63 dtk)`, `tegas = 20 klip (170,07 dtk)`, `tanya = 7 klip (59,90 dtk)`.
  - Split latih/validasi: `train = 182 klip` (+47 fokus boost/epoch = `229 klip efektif`), `val = 20 klip` (`7 klip` dari `bagian6-8.flac`).

---

## 2. Riwayat Training & Turnamen Pemilihan Checkpoint
Training berjalan dari checkpoint dasar Indonesia (`grandhigh/Chatterbox-TTS-Indonesian`, `532,4M` parameter T3) selama `248,72 detik` (berhenti otomatis pada Epoch 8 via *early stopping*, `patience=5`):

| Epoch | `val_loss_text` | `val_loss_speech` | `val_loss_total` | `val_score` (`vs + 0.5*vt`) | Kandidat |
|---:|---:|---:|---:|---:|---|
| 0 (Base) | `2,3223` | `4,6689` | `6,9912` | `5,8300` | Baseline |
| 2 | **`1,6661`** | `4,0019` | **`5,6680`** | `4,8349` | `best_total` |
| 3 | `1,8433` | `3,8835` | `5,7269` | **`4,8052`** | `best_score` |
| 5 | `2,0920` | **`3,7983`** | `5,8902` | `4,8443` | **`best_speech` (PEMENANG)** |

### Hasil Turnamen Fonetik Otomatis (6 Kalimat Uji Tersulit, 1 Percobaan Tanpa Retry)
| Kandidat | Epoch | Word Sim | Char Sim | Pitch Range | Tournament Score |
|---|---:|---:|---:|---:|---:|
| `best_score` | 3 | `0,9165` | `0,9793` | `5,39 st` | `0,9272` |
| `best_total` | 2 | `0,9553` | `0,9932` | `5,31 st` | `0,9558` |
| **`best_speech`** | **5** | **`0,9741`** | **`0,9980`** | **`5,82 st`** | **`0,9785` (Dipromosikan ke Drive)** |

Model `beng_t3_v2.safetensors` (`1.064.845.896 bytes`) dan manifest lengkap `beng_t3_v2_manifest.json` (`9.611 bytes`) tersimpan permanen di Google Drive (`/content/drive/MyDrive/beng-voice/models/`), sementara `beng_t3_v1.safetensors` (`1.064.842.928 bytes`) tetap utuh tidak tersentuh.

---

## 3. Evaluasi Head-to-Head (`v1` vs `v2`), Custom Preset & Narasi Panjang

### A. Perbandingan Langsung `v1` vs `v2` (Dengan `text_normalizer.py` + Kamus Pelafalan)
- Audio perbandingan: [v1_vs_v2_perbandingan_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/v1_vs_v2_perbandingan_64k.mp3) ([v1 saja](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/v1_only_64k.mp3) | [v2 saja](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/v2_only_64k.mp3))
- Rata-rata ASR (`word_similarity`): `v1 = 0,9833` (`char = 0,9994`) vs `v2 = 0,9653` (`char = 0,9968`).
  - **Catatan penting & jujur:** Kedua model pada tes ini sama-sama dibantu `text_normalizer.py` + `pronunciation_lexicon.json` baru + auto-retry hingga 3 kali. Pada `v2`, ke-6 kalimat disintesis pada **percobaan ke-1 (`attempt_used=1`)**, sedangkan `v1` membutuhkan retry (`2–3 kali`) di 4 dari 6 kalimat. Selisih `word_similarity` pada `v2` terjadi karena Whisper mendengar `"sepele"` sebagai `"sebele"` pada kalimat #2 & #5 serta `"apa pun"` ditranskrip `"apapun"` pada kalimat #4 (`char_similarity` v2 tetap `0,9917–1,0000`). **Penilaian akhir tetap di telinga Beng** saat mendengar kejernihan vokal `e`/`o` dan kelancaran intonasi di file perbandingan.

### B. 4 Custom Prosody Presets pada `beng_t3_v2` (`rubberband` formant-preserved)
Audio demo: [v2_custom_kontrol_demo_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/v2_custom_kontrol_demo_64k.mp3)
| Preset | Speed / Pitch | Exag / CFG | WPM | Median Pitch (`p50`) | Rentang Nada | ASR Word Sim |
|---|---|---|---:|---:|---:|---:|
| `tenang_pelan` | `0,94x` / `-0,5 st` | `0,35` / `0,35` | `116,8` | `105,07 Hz` | `3,04 st` | **`1,0000`** |
| `narator_standar` | `1,00x` / `0,0 st` | `0,50` / `0,50` | `115,3` | `114,58 Hz` | `4,70 st` | **`1,0000`** |
| `tegas_berenergi` | `1,04x` / `+0,5 st` | `0,75` / `0,62` | `117,8` | `130,86 Hz` | `6,70 st` | **`1,0000`** |
| `short_tiktok_padat` | `1,10x` / `+0,5 st` | `0,70` / `0,65` | `133,1` | `128,61 Hz` | `6,50 st` | **`1,0000`** |

### C. Tes Produksi Narasi Panjang Dokumenter (~2,7 Menit)
Audio penuh: [v2_narasi_panjang_64k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/v2_narasi_panjang_64k.mp3)  
Total **`161,94 detik` (`2,70 menit`)**, `280 kata`, tempo rata-rata **`103,7 WPM`**, rata-rata akurasi bagian **`0,9756`**:
1. **S1 (`narator_standar`):** `46,37s` (`107,4 WPM`), `word_similarity = 1,0000`, `pitch = 5,34 st`
2. **S2 (`tenang_pelan`):** `62,20s` (`93,6 WPM`), `word_similarity = 0,9381`, `pitch = 4,60 st` *(tercatat ada 1 halusinasi ekor `"Terima kasih telah menonton!"` di akhir salah satu chunk dan `"sebele"`/`"beriset"` di Whisper)*
3. **S3 (`tegas_berenergi`):** `26,69s` (`125,9 WPM`), `word_similarity = 0,9643`, `pitch = 6,80 st`
4. **S4 (`tenang_pelan`):** `24,13s` (`109,4 WPM`), `word_similarity = 1,0000`, `pitch = 4,60 st`

---

## 4. Berkas Kerja & Artefak Lokal
- Kamus pelafalan (bisa diedit kapan saja): [pronunciation_lexicon.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/finetune/pronunciation_lexicon.json)
- Normalizer & pemecah kalimat ekspresif: [text_normalizer.py](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/finetune/text_normalizer.py)
- Preset kontrol v2: [voice_presets_v2.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/finetune/voice_presets_v2.json)
- Manifest checkpoint & aturan v2: [beng_t3_v2_manifest.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/beng_t3_v2_manifest.json)
- Hasil evaluasi JSON lengkap: [ft_eval_v2_results.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_ft_v2/ft_eval_v2_results.json)
