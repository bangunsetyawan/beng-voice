# Log Master Temuan & Kalibrasi Suara Beng (`beng-voice`)

Dokumen ini merangkum seluruh data empiris terverifikasi sejak pengujian Zero-Shot pertama hingga penyempurnaan `v2.2` agar keputusan preset final berbasis angka nyata dan evaluasi telinga Beng.

---

## 1. Ringkasan Evolusi Model & Biaya CCU

| Tahap | Model / Engine | GPU | Data / Konfigurasi Kunci | Metrik ASR (`char / word`) | WPM / Nada (`p50`, range) | Biaya CCU |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| **Tahap 0 — Uji Penerimaan** | Zero-Shot `Chatterbox-TTS-Indonesian` | T4 | `ref-universal.wav` (`10.68s`), `exag=0.5, cfg=0.5, temp=0.8, pause=0.35s` | `0.9962–1.0000` / `0.9500–1.0000` | `p50=118.6–124.2 Hz`, `5.60–6.86 st` | `0.13` |
| **Tahap 0b — Uji A/B/C** | Zero-Shot (`ref-universal.wav`) | T4 | A tenang (`0.35/0.32/0.72`), B natural (`0.52/0.50/0.80`), C tegas (`0.75/0.62/0.85`) | A `0.9881/0.9787`, B `0.8007/0.9149` *(gagal)*, C `0.9966/0.9787` | `113.8 / 131.2 / 140.4 WPM`, `5.0–5.1 st` | — |
| **Tahap 0c — Bank 3 Ref** | Zero-Shot (`tenang/natural/tegas`) | T4 | 1 kalimat sama diuji pada 3 referensi berbeda | Semua `1.0000 / 1.0000` | `143.5–147.8 WPM`, `5.1 / 6.0 / 8.11 st` | — |
| **Fine-Tune v1** | `beng_t3_v1.safetensors` (`1.064,8 MB`) | T4 | `11` rekaman → `138` klip (`18.82 mnt`), best Epoch 4 (`val_speech=3.9430`) | Unggul vs ZS (`ritme`, `sesederhana`, `sepele`); 4 preset demo `1.0000/1.0000` | `116.3–142.5 WPM`, `4.68–6.80 st` | `0.60` |
| **Fine-Tune v2** | `beng_t3_v2.safetensors` (`1.064,8 MB`) | L4 | `12` rekaman (`+bagian6-8.wav`) → `202` klip (`28.15 mnt`), winner Epoch 5 (`val_speech=3.7983`, turnamen `0.9785`) | 4 preset demo `1.0000`; narasi panjang `2.70 mnt` avg `0.9756` | `103.7 WPM` (narasi panjang), `3.04–6.70 st` (preset) | `1.26` |
| **Infer v2.0** | `beng_t3_v2` + `infer_v2.py` | L4 | `narator_tegas_dinamis` (`0.62/0.58/0.75`, `speed=1.07`, `pause=0.28s/0.60s`) | Chunk `0.9940`, Sec `0.9900`, `retries=6`, `flags=0` | `117.2 WPM`, `p50=125.68 Hz`, `6.10 st` | — |
| **Infer v2.1** | `beng_t3_v2` + kalibrasi + trim | T4 | `narator_tegas_dinamis` (`0.64/0.62/0.68`, `speed=1.06`, `pauses 0.14–0.75s`) | **Chunk `1.0000` (`20/20`), Sec `1.0000`, `retries=6`, `flags=0`** | `116.6 WPM`, `p50=124.95 Hz`, `5.80 st` | `0.11` |
| **Infer v2.2 + Audisi** | `beng_t3_v2` + klausa + WPM guard | T4 | `AI -> E ai`, tahun sambung `2000–2099`, pecah klausa (`30` chunk / `10` clause), Audisi P1/P2/P3 | **Chunk `1.0000` (`30/30`), Sec `0.9961`, `retries=6`, `flags=1`** *(rushed S4.C5)* | `107.9 WPM`, `p50=126.40 Hz`, `6.40 st` | `0.39` |
| **Fine-Tune v3 (`e` vs `é`) + Render + Audisi** | `beng_t3_v3.safetensors` (`1.064,8 MB`) | T4 | Warm-start dari `v2`, warm-init **`é(402)`/`É(370)`**, `200` klip (`102` klip / `169` token `é`), winner Ep 1 `best_speech` (`val_s=3.5114`, score `0.9826`) | Main `chunk=0.9911`, `sec=0.9870`, `retries=17`, `flags=3` *(rushed)*; `É ai`, `mémang`, `tergésér`, `éfisiénsi` = `1.0` | `106.7 WPM`, `p50=125.68 Hz`, `6.14 st` | `1.08` |
| **Fine-Tune v3.1 (Bedah Token `é`/`É` Frozen) + Render Hidup** | `beng_t3_v3_1.safetensors` (`1.064,8 MB`) | T4 | Frozen-backbone dari `v3` (hanya baris `é(402)`/`É(370)` + delta ke `É`), `91` latih / `11` val `é`, winner `candB_from_pretrained_etaling` Ep 1 (`val_s=3.49766`, gain `+0.00501`, `L2=0.77498`, `non_et_delta=0.0`, `frozen_ok=true`) | `narator_hidup_v31`: `chunk=0.9821`, `sec=0.9659`, `retries=5`, `flags=0`; probe `tergeser/memang/sepele`: `v3 0.7143 → v3.1 0.9286`; `epepet_sanity`: identik (`4.2s`, `122.1 Hz`, `5.04 st`) | `96.7 WPM`, `p50=127.14 Hz`, `6.13 st` (`S1: 6.60 st`) | `1.21` |

Saldo Colab terverifikasi terakhir setelah **`beng_t3_v3_1`** (termasuk sesi CPU `003e4f` untuk retrieval): **`604.54 CCU`** (`Usage rate: 0.00/hr`, `Active assignments: 0`).

---

## 2. Baseline Suara Referensi (`bank/`)

| Berkas Referensi | Durasi | `p10 / p50 / p90` (Hz) | Rentang Nada | Karakter |
| :--- | ---: | :--- | ---: | :--- |
| `bank/ref-tenang.wav` | `11.30 dtk` | `99.75 / 108.15 / 134.70` | `5.20 st` | Reflektif, hangat, rendah |
| `bank/ref-natural.wav` | `10.40 dtk` | `104.47 / 119.65 / 148.59` | `6.10 st` | Seimbang, jernih, natural |
| `bank/ref-tegas.wav` | `10.60 dtk` | `106.91 / 124.23 / 160.18` | `7.00 st` | Berenergi, tegas, dinamis |
| `bank/ref-narator.wav` | `10.25 dtk` | *(baseline `bagian1.wav`)* | — | Narator dokumenter murni |

---

## 3. Aturan Emas Empiris yang Sudah Terbukti

1. **Pelafalan `AI`:** Berdasarkan evaluasi telinga Beng setelah v2.1, ejaan terbaik adalah **`"E ai"`** (bukan `"Ai"` yang dipilih otomatis Whisper/gap, dan bukan `"E I"`).
2. **Tahun 4 Digit (`2000–2099`):** Angka mentah (`2027`, `2030`) gagal parah di Chatterbox (`word=0.6667`, terbaca `"2022-an hingga 2200"`). Format sambung Indonesia (`duaribu duapuluh tujuh`, `duaribu tigapuluh`) menghilangkan jeda patah antara `2000` dan `30` sambil tetap `1.0000` di ASR (`gap=0.085s` vs `0.105s` pada format berjarak).
3. **Reduplikasi Indonesia:** Tanda hubung wajib diganti spasi saat inferensi (`terus-menerus` → `terus menerus`, `berulang-ulang` → `berulang ulang`, `pelan-pelan` → `pelan pelan`).
4. **Pemecahan Klausa Seimbang:** Kalimat panjang ber-koma/titik koma/titik dua (`>= 11` kata) harus dipecah dengan batas minimum `4` kata agar Chatterbox T3 tidak membaca lurus tanpa napas.
5. **Kontrol Sampling Stabil:** Menurunkan `temperature` ke **`0.64–0.66`** dan menaikkan `cfg_weight` ke **`0.62–0.65`** secara drastis menekan selip konsonan (`keahlian`, `rantai`) dibanding `temp=0.75–0.85`.
6. **Edge Trim Lembut & Dynamic WPM Guard:** Memotong hening mati di awal/akhir tiap chunk (`lead=0.03s`, `tail=0.07s`, fade cosine `10/20 ms`) membuat jeda tanda baca & `[jeda:X]` akurat secara matematis tanpa memotong konsonan akhir; guard `max_wpm = 138 * speed` mencegah chunk melaju terlalu cepat.
7. **DSP `rubberband` (`formant=preserved`):** Mengubah `speed` dan `pitch_semitone` tanpa membuat timbre suara Beng terdengar cempreng atau robotik.
8. **SOP Colab:** Gunakan `colab new --gpu T4` sebagai jalur paling stabil & hemat (`~0.11–0.20 CCU` per job), `colab exec --timeout 20` dengan retry 3x, selalu tampilkan URL OAuth penuh di chat saat `drivemount` meminta izin (untuk akses mobile Beng), dan selalu verifikasi `colab stop --all` + `0.00/hr` di akhir sesi.

---

## 4. Masalah yang Sudah Ditemukan & Ditutup

| # | Masalah yang Ditemukan | Dampak Terukur | Solusi yang Diterapkan | Status |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Halusinasi ekor pada narasi panjang v2 | `"Terima kasih telah menonton!"` muncul di akhir chunk S2 | Deteksi `BANNED_HALLUCINATIONS` + retry otomatis | **Ditutup** |
| 2 | Bug jeda seragam `0.28s` pada `infer_v2.py` v2.0 | Tanda `?` dan `!` terdengar datar seperti titik | `punct_type` eksplisit + `[jeda:X.XX]` + peta jeda per tanda baca | **Ditutup** |
| 3 | Jeda patah di tahun `2030` (`2000 ... 30`) & gagal angka mentah | Digit gagal `0.6667`; format spasi `gap=0.105s` | Format sambung + konverter generik `2000–2099` di `text_normalizer.py` | **Ditutup** |
| 4 | Selip konsonan (`keahlian`→`kealian`, `rantai`→`lantai`) | Menurunkan kejelasan di v2.0 (`0.9900`) | `temp` turun, `cfg` naik, 5-step Adaptive Consonant-Lock Retry → `1.0000` | **Ditutup** |
| 5 | Pelafalan `AI` keliru (`E I` lalu `Ai`) | Terdengar seperti *"ai"* bukan *"E ai"* | Dikunci `"AI": "E ai"` di kamus v2.2 & prioritas kalibrasi | **Ditutup (verifikasi v2.2)** |
| 6 | Koma dilewati tanpa jeda napas (`0` chunk `clause` di v2.1) | Celah internal cuma `0.075–0.125 dtk` di S1.C3/S3.C8/S4.C3 | Balanced clause splitting (`>=11` kata, min `4` kata) → `10` chunk `clause` | **Ditutup (verifikasi v2.2)** |
| 7 | Beberapa chunk ngebut (`143–168 WPM`) | S4.C3 tembus `168.1 WPM`, S1.C2 `143.4 WPM` | `speed` diturunkan + `max_wpm=138*speed` guard + scoring dekat `target_wpm` | **Ditutup (verifikasi v2.2)** |

---

## 5. Kandidat 3 Preset Final (Audisi Head-to-Head v2.2)

| Slot | Preset | Referensi | `exag / cfg / temp` | `speed / pitch` | Jeda (`koma / : / . / ! / ? / ¶`) | Karakter Target |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **P1** | `narator_tegas_dinamis` | `ref-tegas.wav` | `0.64 / 0.62 / 0.66` | `1.03x / +0.25 st` | `0.22 / 0.42 / 0.46 / 0.56 / 0.68 / 0.88` | Tegas, cepat, tetap lega |
| **P2** | `narator_santun_tegas` | `ref-natural.wav` | `0.60 / 0.65 / 0.65` | `1.00x / +0.15 st` | `0.24 / 0.46 / 0.50 / 0.58 / 0.70 / 0.90` | Hybrid santai–tegas paling seimbang |
| **P3** | `narator_berwibawa_lega` | `ref-narator.wav` | `0.56 / 0.64 / 0.64` | `0.98x / 0.00 st` | `0.26 / 0.48 / 0.54 / 0.62 / 0.74 / 0.95` | Dokumenter berwibawa, lega & jernih |

### Hasil Uji Colab v2.2 (Terverifikasi — Sesi T4 `97ffb2`, `0.39 CCU`)
- **Full Render (`tes_tantangan_2027_2030_v22_128k.mp3`, `1,851,693` bytes, `elapsed=336.23s`):**
  - Durasi **`115.66 dtk`** *(vs `107.05 dtk` di v2.1)*, `208` kata, tempo **`107.9 WPM`** *(vs `116.6 WPM` di v2.1)*, `p50=126.40 Hz` (`110.04–159.26 Hz`), rentang nada **`6.40 st`** *(vs `5.80 st` di v2.1)*.
  - Akurasi: **`mean_chunk_word_similarity=1.0000` (`30/30` chunk)**, `mean_section_word_similarity=0.9961` (`S1=1.0`, `S2=1.0`, `S3=0.9844` karena Whisper mendengar `"mengusah"` alih-alih `"menguasai"` saat transkripsi gabungan section meski chunk `S3.C10 = 1.0`, `S4=1.0`), `retries=6`, `flags=1` (`rushed_speech:152.2wpm>142.1` pada `S4.C5`).
  - Pelafalan **`"E ai"`** di `S3.C2` lolos **`1.0000`** pada percobaan ke-1 (`119.8 WPM`, `gap=0.01s`).
- **Audisi 3 Preset (`audisi_3preset_v22_128k.mp3`, `1,584,429` bytes, jeda antar preset `1.8s`):**

| Slot | Preset | Durasi | WPM | `p50` (Hz) | Range | Chunk Sim | Section Sim | Retries | Flags | Catatan Jujur |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **P1** | `narator_tegas_dinamis` | `29.25s` | `104.6` | `122.80` | `6.35 st` | `0.9821` | `0.9791` | `2` | `0` | Dinamis & tegas paling menonjol; `keahlian` → `kealian` di kalimat tanya (`S2.C2`) |
| **P2** | `narator_santun_tegas` | `32.10s` | `95.3` | `120.00` | `4.90 st` | `0.9821` | `0.9791` | `1` | `0` | Paling hemat retry (`1`); nada lebih tenang/rata; `keahlian` → `kealian` di `S2.C2` |
| **P3** | `narator_berwibawa_lega` | `34.01s` | `90.0` | `118.62` | `5.70 st` | `0.9821` | `0.9607` | `2` | `0` | Paling lega & berat; `keahlian` → `kealian` di `S2.C2`; Whisper menangkap 1 artefak `"go,"` di S1 concat |

- **Temuan Baru v2.2:** Pada kalimat tanya dengan boost `exaggeration +0.14`, kata `"keahlian"` di **ke-3 preset** ditranskrip `"kealian"` oleh Whisper (huruf `h` cenderung melunak saat nada naik), sedangkan pada kalimat pernyataan (`S4.C3` main render) terbaca bersih **`1.0000`**. Jika telinga Beng ikut mendengar `h`-nya hilang, solusi berikutnya bisa menurunkan sedikit `exaggeration_boost_question` atau menambah catatan ejaan halus / retry khusus untuk kata ber-`h` vokal tengah.

---

## 6. Hasil Training & Evaluasi `beng_t3_v3` (`e` Pepet vs `é` Taling — Sesi T4 `13d719`, `1.08 CCU`)

### A. Akar Masalah Tokenizer & Solusi v3
- Pemeriksaan langsung `tokenizer.json` Chatterbox (`704` token, `NORMALIZER: None`, identik antara `ResembleAI/chatterbox` & `grandhigh/Chatterbox-TTS-Indonesian`) membuktikan token BPE `me(80)`, `ge(112)`, `se(66)`, `te(136)` menarik kata e-taling (`memang`, `tergeser`) ke e-pepet (`/ə/`).
- Token bawaan **`é` (`402`)** dan **`É` (`370`)** dipakai via [etaling_lexicon.json](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/finetune/etaling_lexicon.json) untuk memisahkan vokal secara permanen tanpa rekam ulang (`102` klip, **`169` token `é`/`É` exact 1:1**).

### B. Kurva Training Warm-Start (`v2` → `v3`, `1234.72s`)
| Epoch | `val_loss_text` | `val_loss_speech` | `val_loss_total` | `val_score` | Catatan |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 0 (Base `v2` warm-init) | `0.44529` | `3.51282` | `3.95812` | `3.73547` | Baseline |
| **1** | `0.40862` | **`3.51137`** | `3.91999` | `3.71568` | **`best_speech` (PEMENANG Turnamen `0.9826`, `5.98 st`)** |
| 2 | **`0.39726`** | `3.51441` | **`3.91167`** | **`3.71304`** | `best_score` / `best_total` (`0.9762`, `5.49 st`) |
| 3–6 | `0.4212→0.5137` | `3.5470→3.8704` | `3.9682→4.3841` | `3.7576→4.1272` | Early stopping otomatis (`4/4`) |

Model tersimpan permanen di Drive: `/content/drive/MyDrive/beng-voice/models/beng_t3_v3.safetensors` (`1,064,848,224` bytes); `beng_t3_v1.safetensors` & `beng_t3_v2.safetensors` tetap utuh.

### C. Probe Kontras `e`/`é` & `AI` (`out_ft_v3/probe_etaling_ai_v3_128k.mp3`)
- `ai_E_ai` (`"É ai"`): `word=1.0000`, `4.24s`, `p50=131.62 Hz`, `7.10 st`
- `ai_Ey_Ai` (`"Éy Ai"`): `word=1.0000`, `4.20s`, `p50=122.45 Hz`, `5.28 st`
- `etaling_memang_tergeser`: `word=0.9375` (`mémang` & `tergésér` = `1.0`, **`sepélé` terdengar `"sepulih"`** di Whisper — perlu cek telinga Beng)
- `etaling_metode_energi`: `word=1.0000`, `7.88s`, `p50=120.00 Hz`, `6.56 st`

### D. Full Render `v3` (`narator_utama_v3`) & Audisi Hybrid P1+P2 vs P2
- **Full Render (`out_test/tes_tantangan_2027_2030_v3_128k.mp3`):** `117.00 dtk`, `106.7 WPM`, `p50=125.68 Hz`, **`6.14 st`**, `mean_chunk=0.9911`, `mean_section=0.9870` (`S1=1.0`, `S2=1.0`, `S3=0.9688` [`menguasai`→`mengusai`], `S4=0.9792` [`keahlian`→`kealian`]), `retries=17`, `flags=3` (semua `rushed_speech` ringan dengan teks `1.0`: S2.C2 `149.7`, S4.C5 `160.9`, S4.C6 `151.3`). Seluruh kata `É ai`, `mémang`, `tergésér`, `éfisiénsi` = `1.0000`.
- **Audisi `v3` (`out_test/audisi_v3_utama_vs_p2_128k.mp3`):**
  - **P1 `narator_utama_v3`** (`ref-tegas`, `0.62/0.66/0.62`, `1.01x`, `+0.20st`): `30.46s`, `100.5 WPM`, `p50=127.14 Hz`, **`5.63 st`**, `chunk=0.9821`, `sec=0.9791`, `retries=4`, **`flags=0`** *(S1=`1.0`, S2=`0.9583`)*.
  - **P2 `narator_santun_tegas`** (`ref-natural`, `0.60/0.66/0.62`, `1.00x`, `+0.15st`): `31.94s`, `95.8 WPM`, `p50=115.91 Hz`, `4.50 st`, `chunk=0.9821`, `sec=0.9607`, `retries=8`, `flags=2` *(S1=`0.9630` [`perlahan`→`berlahan`], S2=`0.9583`)*.
- **Catatan Jujur:** `narator_utama_v3` lebih unggul secara metrik (`flags=0`, `retries=4` vs `8`, rentang nada `5.63 st` vs `4.50 st`, `section=0.9791` vs `0.9607`). Evaluasi akhir tetap di telinga Beng untuk pelafalan `e`/`é`, `É ai` vs `Éy Ai`, dan pemilihan preset final.

---

## 7. Hasil Bedah Token `é`/`É` (`beng_t3_v3_1`) & Preset `narator_hidup_v31`

### A. Bukti Akar Masalah & Guardrail Frozen-Backbone (Sesi T4 `575154`, `1.21 CCU`)
- **Jarak Awal Embedding di `beng_t3_v3`:** `v3(é=402, e=18)` tercatat `L2=0.00062`, `cos=1.0` (nyaris identik dengan `e` pepet), sementara `pretrained(é, v3_e)` memiliki `L2=0.829124`, `cos=0.237333`.
- **Dataset & Split:** `91` klip latih `é`, `11` klip val `é`, `10` klip val non-`é`; total token `é(402)=168`, `É(370)=1` (karena `É < 10`, delta `é` otomatis ditransfer ke `É(370)` pada kedua kandidat).
- **Invarian Beku (`frozen_ok=true` di kedua kandidat):** `changed_frozen_params=[]`, `max_abs_diff_non_target_rows={"text_emb.weight": 0.0, "text_head.weight": 0.0}`, dan **`non_etaling_val_speech_abs_delta=0.0`** (`3.480819 → 3.480819`). Total durasi training `1709.34s` (T4 `14.56GB`, `bf16`, `bs=2x4`).

| Kandidat | Best Ep | `val_s` `é` | Gain vs `v3` | `L2(é, v3_e)` | `cos(é, v3_e)` | Turnamen (`word / char / st`) | Skor |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `v3_baseline` | — | `3.50267` | `0.00000` | `0.00062` | `1.00000` | `0.9881 / 0.9955 / 5.43 st` | `0.8758` |
| `candA_from_v3` | `18` | `3.49868` | `+0.00399` | `1.20631` | `0.45276` | `0.9407 / 0.9887 / 5.23 st` | `0.8490` |
| **`candB_from_pretrained_etaling`** *(Pemenang)* | **`1`** | **`3.49766`** | **`+0.00501`** | **`0.77498`** | **`0.37427`** | **`0.9753 / 0.9936 / 6.13 st`** | **`0.8841`** |

*(Pada pemenang `candB`, jarak `É(370)` vs `v3_E`: `L2=0.692641`, `cos=0.508151`; jarak `é` vs `pretrained_é`: `L2=0.25208`, `cos=0.929574`.)*

### B. Probe Kontras `v3` vs `v3.1` ([probe_etaling_v3_vs_v3_1_128k.mp3](file:///c:/Users/NOMENA/Documents/@NOMENA-PROJECT/beng-voice/out_test/probe_etaling_v3_vs_v3_1_128k.mp3), `43.89s`)
| Probe | `v3` (`word / char / dur / p50 / st`) | `v3.1` (`word / char / dur / p50 / st`) | Catatan ASR |
| :--- | :--- | :--- | :--- |
| `etaling_tergeser_memang_sepele` | `0.7143 / 0.9388 / 6.90s / 124.59 Hz / 5.90 st` | **`0.9286 / 0.9846 / 6.73s / 122.10 Hz / 5.49 st`** | `v3`: *"perlu hantar geser ... sepelai"* → `v3.1`: *"perlahan tergeser, tantangan memang berat ... sepelai"* |
| `etaling_metode_energi_ai` | `1.0000 / 1.0000 / 6.82s / 121.39 Hz / 8.07 st` | `1.0000 / 1.0000 / 7.84s / 123.87 Hz / 5.07 st` | Keduanya terbaca penuh `1.0` (termasuk `AI`) |
| `epepet_sanity_check` | `1.0000 / 1.0000 / 4.20s / 122.10 Hz / 5.04 st` | **`1.0000 / 1.0000 / 4.20s / 122.10 Hz / 5.04 st`** | **Identik bit-for-bit** — suara dasar & e-pepet tidak bergeser |

### C. Render `tes_v3_1_narator_hidup` vs Baseline `v3 P1 narator_utama_v3`
- **`tes_v3_1_narator_hidup_128k.mp3`** (`586,797 B`, `36.60s`, `59` kata, `elapsed=124.52s`): **`96.7 WPM`**, `p50=127.14 Hz` (`109.41–155.89 Hz`), **`range_semitone=6.13 st`** *(S1: `6.60 st`, S2: `5.70 st`)*, `mean_chunk=0.9821`, `mean_section=0.9659`, `retries=5`, **`total_hallucination_flags=0`**.
- **Perbandingan terhadap `v3 P1 narator_utama_v3`** (`30.46s`, `51` kata, `100.5 WPM`, `p50=127.14 Hz`, `range_semitone=5.63 st` [S1: `5.82 st`], `chunk=0.9821`, `sec=0.9791`, `retries=4`, `flags=0`): rentang nada naik **`+0.50 st`** secara keseluruhan (`+0.78 st` di Section 1), tempo lebih bernapas (`-3.8 WPM`), dan jeda koma `2027, hingga 2030,` memanjang dari `0.10s` ke **`0.155s`**.
- **Catatan Kejujuran:** Berkas audisi gabungan `audisi_v3_1_lama_vs_hidup_*` (`4` file) **tidak ada di Drive** karena sesi T4 `575154` berhenti setelah `tes_v3_1_narator_hidup` tersimpan (`05:06:05Z`). Selain itu:
  - Whisper masih menulis `sepélé` sebagai `"sepelai"` / `"sebelah"` (perlu cek telinga Beng di probe).
  - Pada kalimat turnamen ke-4, `É ai` ditranskrip `"EI"` oleh Whisper (`word_sim=0.9231`, di `tes_v3_1_narator_hidup` chunk S1.C2 tetap `1.0000` `"AI"`).
  - `keahlian` pada kalimat tanya S2.C2 (`exag=0.86`) tetap terdengar `"kealian"` (`0.8571`), sama seperti `v2.2`/`v3`.
  - Di S1 gabungan `tes_v3_1_narator_hidup`, `"merombak"` ditranskrip `"merombap"` (chunk S1.C2 sendiri `1.0000`).

### D. Mastering Lokal FFmpeg (`0 CCU`): Alasan Master A vs B Mirip & Hasil `master_dokumenter_dinamis`
- **Mengapa `v3` Master A vs B terdengar hampir sama:** Keduanya sama-sama menargetkan `-14 LUFS`, sehingga selisih akhir hanya **`0.60 dB` RMS** (`-16.04` vs `-15.44 dB`), **`1.08 dB` body** (`80–220 Hz`), **`0.31 dB` presence** (`2–5 kHz`), dan **`0.26 dB` sibilance peak** (`5–9 kHz`).
- **Hasil `master_dokumenter_dinamis` pada `tes_v3_1_narator_hidup_128k.mp3` (`586,797 B`, `36.60s`):**

| Metrik | RAW `v3.1` | `master_dokumenter_dinamis` | Delta |
| :--- | ---: | ---: | ---: |
| Overall Peak / RMS (dB) | `-1.82` / `-17.75` | `-1.81` / **`-16.07`** | `+0.01` / **`+1.68 dB`** |
| Crest factor / Flat factor | `6.26` / `0.0` | **`5.17`** / **`0.0`** | `-1.09` *(lebih lega dari B `4.85`)* |
| Body `80–220 Hz` RMS (dB) | `-26.62` | **`-22.52`** | **`+4.10 dB`** |
| Lowmid `220–500 Hz` RMS (dB) | `-21.99` | `-20.12` | `+1.87 dB` |
| Mid `500–2 kHz` RMS (dB) | `-22.10` | `-20.94` | `+1.16 dB` |
| Pres `2–5 kHz` RMS (dB) | `-28.77` | `-30.12` | `-1.35 dB` |
| Sib `5–9 kHz` Peak / RMS (dB) | `-4.24` / `-30.81` | **`-14.51`** / **`-35.98`** | **`-10.27 dB`** / **`-5.17 dB`** |
| Air `>9 kHz` RMS (dB) | `-38.32` | `-44.64` | `-6.32 dB` |

*(Probe hasil mastering `probe_etaling_v3_vs_v3_1_master_dinamis_128k.mp3`: `703,149 B`, `43.89s`, peak `-1.77 dB`, RMS `-16.61 dB`, crest `5.52`, `flat_factor=0.0`, sib peak `-13.72 dB`.)*

### E. Arsip Model Utuh di Google Drive (`beng-voice/models/`)
| Berkas Model | Ukuran (Bytes) | Status |
| :--- | ---: | :---: |
| `beng_t3_v1.safetensors` | `1,064,842,928` | Utuh |
| `beng_t3_v2.safetensors` | `1,064,845,896` | Utuh |
| `beng_t3_v3.safetensors` | `1,064,848,224` | Utuh |
| `beng_t3_v3_1.safetensors` | `1,064,847,864` | **Baru & Terverifikasi** |

---

## 8. Hasil Training & Evaluasi `beng_t3_v4` (LoRA `r=24` dari `v3.1`, Frozen `é`/`É`, 20 Rekaman)

### A. Dataset `v4` (`20` Berkas, `60.62` Menit Raw → `377` Klip / `52.70` Menit Terverifikasi)
- **Komposisi:** `12` rekaman lama (`v1–v3`) + `8` rekaman baru (`bagian9`–`bagian14`, termasuk `13a/13b/13c`, duplikat `agian10.wav` diabaikan; `5` klip referensi Blok A disimpan terpisah di `bank/` agar 0% bocor ke training).
- **Kualitas & Pembersihan Otomatis:** `169` klip baru (`23.87` menit), `6` retake otomatis dibuang, `21` klip ditolak filter WPM/durasi, `416` token `é`/`É` (`204` klip, naik ~2.5× dari `v3`), `30` klip `?`, dan **`11` klip `!`** (dipulihkan deterministik dari naskah verbatim Blok 11 & 14 karena Whisper Bahasa Indonesia selalu menulis `.` alih-alih `!`).
- **Prosodi Kontinu F0-Only (0% RMS):** kalibrasi rentang F0 `p10=6.315 st` .. `p90=10.109 st` dipetakan kontinu ke `emotion_val` (tanpa pengaruh volume).

### B. Kurva Training LoRA `v4` (T4 `14.56 GB`, `bf16`, `211` Layer LoRA = `17.18M` / `3.13%` Param, `1041.81s`)
- **Invarian Beku:** `text_emb` & `text_head` dibekukan penuh (`LR=0`, `max_abs_diff = 0.0`, **`L2(é=402, e=18) = 0.774972`** identik bit-for-bit dengan `v3.1`).
- **Split Zero-Leakage:** `train=312` (`focus=230`), `val_all=57` (`36` klip dari berkas sumber penuh `bagian4` + `suarabeng-bonus`, `21` klip ekor kontigu `bagian9`–`14`, `8` klip buffer dibuang). `loss_opt = loss_speech + 0.15 * loss_text` + `10%` non-speaker CFG dropout.

| Eval Point | `train_loss_speech` | `val_all_speech` | `val_v4_speech` | Catatan |
| ---: | ---: | ---: | ---: | :--- |
| `0.0` (`v3.1` base) | — | `3.91595` | `4.05884` | Baseline `v3.1` |
| `0.5` | `3.72507` | `3.87932` | `3.96935` | `BEST_ALL \| BEST_V4` |
| `1.0` | `3.69496` | `3.85711` | `3.93946` | `BEST_ALL \| BEST_V4` |
| `1.5` | `3.58076` | **`3.84848`** | **`3.90944`** | `cand_best_v4_speech` (turnamen `0.8590`) |
| **`2.0`** | `3.46967` | `3.85599` | `3.93118` | **`cand_mid_ep` — PEMENANG Turnamen (`0.8828`)** |
| `2.5–3.5` | `3.317→3.042` | `3.885→3.974` | `3.961→4.064` | Early stopping otomatis (`4/4`) |

### C. Benchmark Head-to-Head 30 Kalimat Baru × 3 Seed (`90` Klip per Model, `v3.1` vs `v4`)
| Kategori (`15` klip/kat) | `v3.1` `word_sim` | `v4` `word_sim` | Delta | `v3.1` `spk_cos` | `v4` `spk_cos` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `mengalir_jeda` | `0.9272` | **`0.9453`** | `+0.0181` | `0.9480` | `0.9417` |
| `tanya_huruf_h` (`?`) | `0.9565` | **`0.9616`** | `+0.0051` | `0.9193` | `0.9211` |
| `seru_penekanan` (`!`) | `0.9241` | **`0.9331`** | `+0.0090` | `0.9054` | `0.9100` |
| `datar_angka_ip` | `0.8857` | **`0.8994`** | `+0.0137` | `0.9073` | `0.9093` |
| `kontras_etaling` (`é`/`e`) | `0.9526` | **`0.9720`** | `+0.0194` | `0.9423` | `0.9413` |
| `tkj_tutorial` | `0.8963` | **`0.9191`** | `+0.0228` | `0.9289` | `0.9280` |
| **Agregat (`90` klip)** | `0.9237` | **`0.9384`** | **`+0.0147`** | **`0.9252`** | **`0.9252`** |

- **Char Similarity (90 klip):** `0.9782` → **`0.9842`** (`+0.0060`).
- **Intonasi Tanya `?` (`question_f0_end_slope_st`):** `+0.11 st` → **`+0.76 st`** (kenaikan nada akhir jauh lebih jelas).
- **Formant LPC `é` vs `e`:** `v4` menjaga pemisahan akustik `é` (`F1=515.2 / F2=1753.7 Hz`) vs `e` pepet (`F1=649.2 / F2=1507.9 Hz`), dengan akurasi probe `é` naik `0.8182` → **`0.9091`** (`e`-pepet tetap `1.000`). Pada audisi A/B, kata `sepélé` yang dulu terdengar `"sepelai"` di `v3.1` kini terbaca bersih **`"sepele"` (`1.000`)** di `v4`.
- **Biaya Colab T4 & Status:** Saldo `604.44` → **`602.06 CCU`** (total sesi `2.38 CCU`, termasuk 2 percobaan mount awal; Colab terverifikasi `No active sessions` & `Usage rate: 0.00/hr`).
- **Arsip 5 Model Utuh di Google Drive (`beng-voice/models/`):** `v1` (`1,064,842,928 B`), `v2` (`1,064,845,896 B`), `v3` (`1,064,848,224 B`), `v3_1` (`1,064,847,864 B`), dan **`beng_t3_v4.safetensors` (`1,064,843,376 B`)**.
