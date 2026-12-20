# Laporan Analisis Startup Colab, Sesi Maksimal 60 Menit, Audisi Dialog v4 & Mode Sederhana (`beng-voice`)

- **Tanggal:** 20 Desember 2026
- **Basis Repo:** `bangunsetyawan/beng-voice` (`main` @ `56b1462`)
- **Model Uji:** `/content/drive/MyDrive/beng-voice/models/beng_t3_v4.safetensors` (`1.064.843.376 B`, 292 kunci T3, path eksplisit tanpa fallback; default model produksi tetap `beng_t3_v3_1.safetensors`)
- **Data Mentah JSON:** [`out_test/startup_benchmark_raw_timing.json`](out_test/startup_benchmark_raw_timing.json)

---

## Ringkasan Eksekutif (Jawaban Langsung untuk Beng)

1. **Apakah 1 sesi 1 jam hanya habis sekitar 1 CCU?**
   **Ya — terukur nyata di kisaran `1,02–1,12 CCU/jam` pada GPU Tesla T4.**
   - Sesi kerja penuh `bvbench2026h` (`31,49 menit` aktif, GPU kerja penuh 6 job + Jalur C): `601,33 → 600,74 CCU` = `0,59 CCU` → **`1,124 CCU/jam`**.
   - Sesi kerja `bvbench2026d` (`21,83 menit` aktif): `601,94 → 601,57 CCU` segera sesudah stop (`1,017 CCU/jam`), lalu turun ke `601,46 CCU` karena *billing settlement lag* (`0,48 CCU` / `21,83 mnt` = `1,319 CCU/jam`).
   - Total seluruh rangkaian hari ini (termasuk 2 insiden timeout `drive.mount` 120 dtk, 1 WebSocket drop, 1 pagar timeout 5 menit, dan 2 sesi benchmark utama): **`602,06 → 600,74 CCU` (`1,32 CCU` total)**, berakhir terverifikasi **`No active sessions found on server.`** & **`Usage rate: 0.00/hr`**.
2. **Apakah output ke Google Drive atau beda folder memicu OAuth ulang?**
   **Tidak.** OAuth Drive hanya terjadi **sekali per VM baru**. Akses ke 3 folder berbeda dalam 1 mount (`models/`, `tests/oauth_proof_dirA/`, `tests/oauth_proof_dirB/`) maupun pemanggilan `colab drivemount` kedua kali di VM yang sama terbukti **tidak memicu OAuth ulang** (`Drive already mounted at /content/drive`).
3. **Jalur startup mana yang menang (A vs B vs C)?**
   **Jalur A (`venv312` + `uv`, `Python 3.12.3`, `torch 2.6.0+cu124`) resmi menang.**
   - **Jalur B** (`--system-site-packages` memakai `torch 2.14.1+cu130` host) **gugur**: gagal kompatibilitas `RuntimeError: Library libcublas.so.12 is not found or cannot be loaded` saat Whisper ASR, dan bahkan tahap pip-nya sendiri tetap `75,78 dtk` (hanya hemat `4,77 dtk` dari Jalur A).
   - **Jalur C** (tarball tunggal `7.049,3 MB` di Drive → ekstrak ke `/content`) **kalah cepat**: ekstrak dari Drive FUSE butuh **`164,97 dtk`** (47,89 dtk **lebih lambat** daripada instal+unduh Jalur A `117,08 dtk`), sehingga sesuai kriteria menang (`hemat >60 dtk`) jalur startup default di `infer_pipeline_v2.py` **tetap dipertahankan di Jalur A**.
4. **Bagaimana cara membuat pengujian suara jadi cepat?**
   Bukan dengan memaksa ganti venv, melainkan dengan **3 pengungkit nyata yang sudah dibangun dan dibuktikan**:
   - **Paralel upload bundle selagi Beng klik OAuth** (`26,30 dtk` upload + `3,74 dtk` ekstrak = `0 dtk` tambahan di jalur kritis!).
   - **Worker Persisten 60 menit (`colab_worker.py`)**: startup `~4 menit` dibayar **sekali saja**, setelah itu uji pendek 2 kalimat selesai dalam **`30,27 dtk`** (kirim → MP3 tiba di lokal!).
   - **Render Parsial Berkunci Cache (`chunk_cache.py`)**: edit 2 chunk dari naskah 11 chunk hanya me-render 2 chunk (`9` cache hit = `0 dtk` GPU), memangkas waktu dari `163,40 dtk` menjadi **`51,84 dtk`** (hemat **68,3%**).

---

## Tugas 1 — Bedah Startup per Tahap (Timestamp WIB, Sesi `bvbench2026d`)

GPU: `Tesla T4, 15360 MiB, driver 580.82.07` · Egress: `Council Bluffs, Iowa, US` (`AS396982 Google LLC`).

| # | Tahap | Mulai (WIB) | Selesai (WIB) | Durasi (dtk) | Keterangan |
| :---: | :--- | :--- | :--- | ---: | :--- |
| 1 | Sesi diminta → VM siap (`colab new --gpu T4`) | `12:17:06.441` | `12:17:12.721` | **6,28** | Mesin |
| 2 | `drivemount` mulai → URL OAuth tampil | `12:17:40.438` | `12:18:06.267` | **25,83** | Mesin |
| 3a | Unggah bundle `9,88 MB` (**paralel saat OAuth**) | `12:17:46.605` | `12:18:12.904` | *(26,30)* | **Tumpang-tindih dengan OAuth (`0 dtk` jalur kritis)** |
| 3b | Ekstrak bundle ke `/content` (**paralel saat OAuth**) | `12:18:12.904` | `12:18:16.646` | *(3,74)* | **Tumpang-tindih dengan OAuth (`0 dtk` jalur kritis)** |
| 4 | **Tunggu izin manusia (OAuth klik + konfirmasi)** | `12:18:06.267` | `12:19:19.838` | **73,57** | **Waktu manusia (dipisah dari waktu mesin)** |
| 5 | OAuth dikirim → `Mounted at /content/drive` | `12:19:19.838` | `12:19:29.551` | **9,71** | Mesin |
| 6 | Buat `venv312` (`uv venv --python 3.12`) | `12:19:51.172` | `12:19:51.566` | **0,39** | Mesin |
| 7a | `pip`: `setuptools==80.9.0` + `wheel` | `12:19:51.566` | `12:19:51.969` | **0,40** | Mesin |
| 7b | `pip`: `chatterbox-tts` (+ `torch 2.6.0+cu124`, `torchaudio`, `transformers 4.46.3`, `diffusers`, `s3tokenizer`, `nvidia-*`) | `12:19:51.970` | `12:21:10.002` | **78,03** | **Paket pip paling dominan (96,9% waktu pip)** |
| 7c | `pip`: `resemble-perth`, `huggingface_hub`, `safetensors` | `12:21:10.002` | `12:21:10.019` | **0,02** | Sudah terpenuhi dari 7b |
| 7d | `pip`: `librosa`, `soundfile` | `12:21:10.019` | `12:21:10.032` | **0,01** | Sudah terpenuhi dari 7b |
| 7e | `pip`: `faster-whisper` (+ `ctranslate2`, `onnxruntime`, `av`) | `12:21:10.032` | `12:21:11.896` | **1,86** | Mesin |
| 7f | `pip`: pin akhir `setuptools==80.9.0` | `12:21:11.896` | `12:21:12.120` | **0,22** | Mesin |
| — | *Subtotal `pip install` (7a–7f)* | `12:19:51.566` | `12:21:12.120` | **80,55** | *(Ulangan di sesi `h` 1 perintah: `78,60 dtk`)* |
| 8 | Unduh bobot Chatterbox (5 file produksi HF) | `12:21:12.163` | `12:21:31.312` | **19,15** | `ve`, `t3_cfg`, `s3gen`, `tokenizer.json`, `conds.pt` |
| 9 | Baca `beng_t3_v4.safetensors` (`1,06 GB`, 292 keys) dari Drive FUSE | `12:21:31.312` | `12:21:50.892` | **19,58** | ~`52 MB/s` cold read Drive FUSE |
| 10 | Unduh bobot Whisper `large-v3-turbo` dari HF | `12:21:50.892` | `12:22:07.886` | **16,99** | `faster_whisper.utils.download_model` |
| 11 | Muat Chatterbox + inject `v4` + Whisper ke GPU T4 | `12:22:07.886` | `12:23:14.767` | **66,88** | Init model + CUDA warm-up |
| 12 | Sintesis pertama + evaluasi ASR (1 kalimat, `5,92 dtk` audio) | `12:23:14.767` | `12:23:47.073` | **32,31** | `word_sim=1.0000`, `char_sim=1.0000`, `p50=117,26 Hz` |

- **Total waktu mesin cold-start sampai model siap di GPU (tanpa tunggu manusia):** **`245,36 dtk` (`4 mnt 5 dtk`)**.
- **Total waktu mesin sampai sintesis pertama selesai:** **`277,67 dtk` (`4 mnt 38 dtk`)**.
- **Botol leher terbesar:** `pip_chatterbox_and_torch` (`78,03 dtk`) + `model_gpu_load` (`66,88 dtk`) = 59% dari total startup mesin.

---

## Tugas 2 — Benchmark Tiga Jalur Startup (A vs B vs C)

Kalimat uji acuan (identik di semua jalur): *"Pagi hari dimulai dengan tenang agar semua pekerjaan dapat diselesaikan dengan rapi."* (`ref-v4-mengalir.wav`, `beng_t3_v4.safetensors`).

| Jalur | Lingkungan | Instal + Unduh / Ekstrak | Selisih vs A | ASR `word_sim` | Status & Kesimpulan |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Jalur A (Baseline)** | `venv312` (`Python 3.12.3`, `torch 2.6.0+cu124`) via `uv` | **`117,08 dtk`** (`0,39` venv + `80,55` pip + `36,14` HF) | `0,00 dtk` | **`1.0000`** (`p50=117,26 Hz`, `4,82 st`) | **PEMENANG** — stabil, cepat, bersih |
| **Jalur B (`--system-site-packages`)** | Host Colab `Python 3.13.18`, `torch 2.14.1+cu130`, `torchaudio 2.11.0+cu130`, `transformers 5.24.1` | `75,88 dtk` (`0,10` venv + `75,78` pip paket kurang) + gagal sebelum selesai | hanya `-4,77 dtk` di pip | **GAGAL** | **GUGUR (`FAILED_COMPAT`)** |
| **Jalur C (Tarball Drive → `/content`)** | Tarball tunggal `pigz -1` **`7.049,3 MB`** (`venv312` `6.162,2 MB` + `hf_cache` `4.591,2 MB`) | **`164,97 dtk`** ekstrak ke `/content` (cold-read murni Drive `65,64 MB/s` saja sudah `107,39 dtk`) | **`+47,89 dtk` (lebih lambat)** | **`1.0000`** (`p50=117,26 Hz`, `4,82 st`) | **KALAH CEPAT** — tidak memenuhi syarat hemat `>60 dtk` |

- **Error persis Jalur B:**
  ```text
  File "/content/venv_sys/lib/python3.13/site-packages/faster_whisper/transcribe.py", line 1400, in encode
    return self.model.encode(features, to_cpu=to_cpu)
  RuntimeError: Library libcublas.so.12 is not found or cannot be loaded
  ```
  Host Colab terbaru sudah berpindah ke **CUDA 13.0 (`torch 2.14.1+cu130`, `torchaudio 2.11.0+cu130`)**, sehingga `ctranslate2`/`faster-whisper` (yang membutuhkan `libcublas.so.12`) gagal berjalan. Selain itu, instalasi paket non-torch yang belum ada di host (`s3tokenizer`, `diffusers==0.29.0`, `transformers==4.46.3`, `faster-whisper`, dll.) tetap memakan `75,78 dtk`, sehingga bahkan jika `libcublas.so.12` ditambal pun Jalur B tidak mungkin hemat `>60 dtk`.
- **Analisis jujur Jalur C:** Dengan ukuran `venv312` (`6,16 GB`) + cache HF (`4,59 GB`) = `10,75 GB` uncompressed (`7,05 GB` terkompresi `pigz -1`), kecepatan baca dingin Drive FUSE nyata (`65,64 MB/s`, diukur dengan membaca read-only `beng_t3_v1.safetensors` `1.015,5 MB` dalam `15,47 dtk`) membuat pembacaan file 7 GB saja sudah butuh `107,39 dtk` sebelum dekompresi dan penulisan ratusan ribu file kecil venv ke disk (`164,97 dtk` aktual). Mengunduh langsung dari CDN PyPI/HuggingFace lewat `uv` (`117,08 dtk`) jauh lebih cepat dan tidak memakan 7 GB ruang Drive.

---

## Tugas 3 — Desain & Bukti "Satu Sesi Maksimal" 60 Menit

### Arsitektur Worker Persisten & Pagar Keras
- **`finetune/colab_worker.py`:** Memuat ChatterboxTTS + `beng_t3_v4.safetensors` + Whisper `large-v3-turbo` **SEKALI** (init worker `48,6 dtk` saat cache sudah ada di VM), lalu memantau antrean `/content/worker_queue/pending/*.json`. Setiap chunk segera ditulis ke `/content/chunk_cache/`, dan begitu 1 job selesai, hasilnya langsung dipindah ke `done/` dan **langsung diunduh ke PC lokal** tanpa menunggu job lain.
- **Pagar keras:** Hitung mundur idle **15 menit (`900s`)**, batas keras total sesi **60 menit (`3600s` di lokal / `3540s` di worker VM)**, auto-stop (`colab stop --all`), dan verifikasi `No active sessions` + `Usage rate: 0.00/hr` (diimplementasikan di `WarmSessionManager` pada `webui/runner.py` & `colab_worker.py`).

### Pengukuran Waktu "Job Dikirim → MP3 di Lokal" vs Target Perkiraan Mus (Sesi Hangat `bvbench2026h`)

| Job | Jenis Naskah | Audio | Target Mus | Terukur (Kirim → MP3 Lokal) | Breakdown (dtk) | Percobaan / Retry | Status vs Target |
| :--- | :--- | ---: | :--- | ---: | :--- | :---: | :--- |
| **Job #1** | Pendek (`21` kata, `2` chunk) | `10,55 dtk` | `30–60 dtk` | **`30,27 dtk`** | synth `19,58` · ASR `1,36` · export `2,61` · ul+dl `4,45` | `3` (`1` retry) | **TERCAPAI** (batas tercepat!) |
| **Job #2** | Standar Artikel (`112` kata, `11` chunk) | `57,63 dtk` | `90–150 dtk` (`1,5–2,5 mnt`) | **`163,40 dtk`** (`2m 43d`) | synth `130,67` · ASR `7,78` · export `11,13` · ul+dl `5,82` | `23` (`12` retry) | Meleset **`+13,4 dtk`** |
| **Job #3** | Standar Dialog (`99` kata, `18` chunk) | `58,73 dtk` | `90–150 dtk` (`1,5–2,5 mnt`) | **`169,72 dtk`** (`2m 50d`) | synth `132,08` · ASR `11,38` · export `11,72` · ul+dl `5,77` | `36` (`18` retry) | Meleset **`+19,7 dtk`** |
| **Job #4** | Panjang (`133` kata, `15` chunk) | `73,21 dtk` | `120–180 dtk` (`2–3 mnt`) | **`199,60 dtk`** (`3m 20d`) | synth `159,19` · ASR `10,78` · export `13,85` · ul+dl `5,60` | `32` (`17` retry) | Meleset **`+19,6 dtk`** |

- **Penyebab persis meleset `+13–20 dtk` pada naskah 100–130 kata:**
  **Bukan** unduh (`2,2–3,5 dtk`), **bukan** tulis Drive (`0 dtk`), dan **bukan** ASR (`7,8–11,4 dtk`), melainkan **retry sintesis (`chunk_synth_sec` memakan 80% waktu)** akibat pagar kecepatan `max_wpm = 136,6` yang terlalu ketat untuk kalimat dialog alami. Di Job #3, **3 dari 4 chunk yang memakan 5 percobaan penuh sebenarnya punya akurasi kata `1.0000`**, tetapi diulang-ulang karena tempo bicaranya `144–153 WPM`.

### Tarif CCU/Jam Nyata (Jejak Saldo Transparan)

| Sesi | Durasi Aktif | Saldo Sebelum | Saldo Sesudah | CCU Terpakai | Tarif Nyata (CCU/jam) | Catatan |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `bvbench2026d` (Tugas 1, A, B, Drive proof) | `21,83 mnt` | `601,94` | `601,57` *(settled `601,46`)* | `0,37` *(settled `0,48`)* | **`1,017`** *(settled `1,319`)* | Ada *settlement lag* `0,11 CCU` pasca-stop |
| `bvbench2026h` (Jalur C + 6 Job Worker + I/O) | `31,49 mnt` | `601,33` | `600,74` | **`0,59`** | **`1,124 CCU/jam`** | Beban GPU penuh 31,5 menit |
| Sesi-sesi penyiapan/insiden (`a,b,c,e,f,g`) | `25,26 mnt` | `602,06` | — | `0,25` | `0,594` | Termasuk uji pagar timeout 5m (`0,05 CCU`) |
| **Total Kumulatif Semua Sesi** | **`78,58 mnt`** | **`602,06`** | **`600,74`** | **`1,32 CCU`** | **`~1,01–1,12 CCU/jam`** | Verifikasi akhir: `No active sessions`, **`0.00/hr`** |

---

## Tugas 4 — Bukti Drive OAuth, Optimasi Urutan & Benchmark 3 Jalur Output

### 1. Bukti OAuth Drive Hanya Sekali per VM (Kode + Uji Live)
- **Dari kode `webui/runner.py`:** `_drivemount()` memanggil `colab drivemount -s <session>` sekali saja per VM baru ke mount root `/content/drive`. Seluruh pembacaan model (`models/`) maupun penulisan output (`tests/`) berjalan melalui mount FUSE yang sama tanpa pernah memanggil OAuth lagi.
- **Dari uji live sesi `bvbench2026d` (`scratch/drive_proof.json`):**
  - Folder 1 (`/content/drive/MyDrive/beng-voice/models/`): `beng_t3_v4.safetensors` terbaca (`1.064.843.376 B`, `5` file model).
  - Folder 2 (`/content/drive/MyDrive/beng-voice/tests/oauth_proof_dirA/`): tulis & baca ulang **`OK`**, tanpa OAuth.
  - Folder 3 (`/content/drive/MyDrive/beng-voice/tests/oauth_proof_dirB/`): tulis & baca ulang **`OK`**, tanpa OAuth.
  - Pemanggilan `colab drivemount -s bvbench2026d` kedua kali: langsung mengembalikan `Drive already mounted at /content/drive` (`second_drivemount_no_oauth: true`, `rc=0`).
- **Temuan Operasional Penting & Perbaikan Kode (`webui/runner.py`):**
  1. `drivemount` sekarang dimulai segera setelah `gpu_check`, dan **bundle diunggah + diekstrak secara paralel selagi Beng memberi izin OAuth** (hemat ~25–36 dtk).
  2. Deadline lokal `DRIVEMOUNT_DEADLINE_SEC` diturunkan dari `900 dtk` ke **`300 dtk` (5 menit)** — terbukti bekerja pada sesi `bvbench2026f` yang otomatis mematikan Colab ke `0.00/hr` saat 5 menit terlewati.
  3. Ditemukan batas internal `google.colab.drive.mount` yaitu `timeout_ms=120000` (2 menit), tetapi kredensial tetap sukses terpropagasi (`Credentials propagated.`). Ditambahkan **auto-retry 1× `drive.mount(..., timeout_ms=300000)` tanpa OAuth ulang** bila timeout 120 dtk terjadi.

### 2. Benchmark 3 Jalur Output (WAV `2,77 MB` + MP3 `0,92 MB`, 3× Ulang)

| Jalur Output | Waktu VM (rata-rata 3×) | Unduh ke PC Lokal (`colab download`) | Total Sampai di PC | Keamanan Bila VM Mati Mendadak |
| :--- | ---: | ---: | ---: | :--- |
| **(a) Tulis langsung ke Drive FUSE** | `0,017 dtk` *(async write-back)* | *(tunggu sync Drive)* | Tidak pasti | **Berisiko:** buffer FUSE bisa belum ter-flush saat VM mati sehingga file korup/0 byte |
| **(b) Tulis lokal `/content` → unduh via `colab download`** | **`0,004 dtk`** | **`8,188 dtk`** *(MP3 saja ~`3 dtk`)* | **`8,192 dtk`** | **Aman segera** begitu unduh selesai per job; file utuh langsung di SSD lokal |
| **(c) Tulis lokal `/content` → salin 1× ke Drive + unduh** | `0,027 dtk` (`+0,023 dtk`) | `8,188 dtk` | **`8,215 dtk`** | **Paling aman** (salinan lokal + cadangan cloud dengan overhead hanya `+23 ms`) |

- **Rekomendasi default:** Pakai **Jalur (b)** (tulis di `/content` lokal + langsung unduh via `colab download` segera setelah setiap job selesai) sebagai jalur default tercepat & aman, dengan opsi menyalin 1× ke Drive di akhir job (**Jalur c**, `+23 ms`) bila ingin arsip cloud. Jangan menulis file intermediate/chunk langsung ke Drive FUSE.

---

## Tugas 5 — Hasil Uji Dialog Universal (Versi A Artikel vs Versi B Dialog)

- **Lingkungan Identik (sesi sama `bvbench2026h`):** GPU `Tesla T4, 15360 MiB (driver 580.82.07)` · Egress `The Dalles, Oregon, US (AS396982 Google LLC)` · Model `beng_t3_v4.safetensors` · Preset `narator_hidup_v4` · Referensi `bank/ref-v4-mengalir.wav` · Mastering lokal 2-pass `master_dokumenter_dinamis`.

| Metrik | Versi A — Gaya Artikel (`115` kata raw / `112` norm) | Versi B — Gaya Dialog (`103` kata raw / `99` norm) |
| :--- | ---: | ---: |
| **Berkas MP3 (mastering)** | [`out_test/audisi_dialogA_artikel_128k.mp3`](out_test/audisi_dialogA_artikel_128k.mp3) | [`out_test/audisi_dialogB_dialog_128k.mp3`](out_test/audisi_dialogB_dialog_128k.mp3) |
| **Laporan JSON** | [`out_test/audisi_dialogA_artikel_report.json`](out_test/audisi_dialogA_artikel_report.json) | [`out_test/audisi_dialogB_dialog_report.json`](out_test/audisi_dialogB_dialog_report.json) |
| **Durasi / Tempo** | `57,63 dtk` · `116,6 WPM` | `58,73 dtk` · `101,1 WPM` |
| **ASR `word_sim` (chunk / section)** | **`1.0000` / `1.0000`** | **`0.9921` / `1.0000`** |
| **ASR `char_sim` (chunk / section)** | **`1.0000` / `1.0000`** | **`0.9986` / `1.0000`** |
| **`attempts_paid` / `needs_review`** | `23` / `1` *(rushed 145,6 WPM, teks 100% cocok)* | `36` / `4` *(3 rushed WPM 100% cocok + 1 S2.C3 `"berantakan"`→`"perantakan"`)* |
| **Rentang Nada / Median (`p50`)** | **`6,40 st`** (`p50 = 123,52 Hz`, `p10=110,04`..`p90=159,26`) | **`6,60 st`** (`p50 = 124,23 Hz`, `p10=108,78`..`p90=159,26`) |
| **Mastering (`LUFS` / `True Peak` / `LRA` / `Flat`)** | **`-14,44 LUFS`** · **`-2,30 dBTP`** · `LRA 2,0` · `flat 0,0` (**LOLOS**) | **`-14,44 LUFS`** · **`-2,00 dBTP`** · `LRA 2,2` · `flat 0,0` (**LOLOS**) |

---

## Tugas 6 — Mode Sederhana Web UI, Render Parsial & Audisi 4 Preset Sederhana

### 1. Implementasi Lokal (0 CCU, Terverifikasi 27/27 Unit Test)
- **4 tombol preset besar** (`Narator Hidup`, `Tenang`, `Tegas`, `Tanya-Jawab`) di mode sederhana default; 13 preset lama tetap utuh tanpa perubahan nilai dan dipindah ke `<details>` tertutup **"Pengaturan lanjutan"**.
- **Seluruh slider, jeda, dan boost** disembunyikan default di dalam satu `<details>` tertutup. Memilih preset langsung mengunci parameternya.
- **4 preset sederhana baru** (`sederhana_narator_hidup`, `sederhana_tenang`, `sederhana_tegas`, `sederhana_tanya_jawab`) memakai **`speed = 1.00`, `pitch_semitone = 0.00`** agar ruang edit Beng di editor video maksimal; karakter dibedakan lewat `exaggeration`, `cfg_weight`, referensi, dan jeda.
- **Setia pada teks tempelan:** pratinjau otomatis menampilkan *"teks yang akan dibacakan"* per chunk dengan **kata yang diubah normalizer ditandai** (garis bawah biru + tooltip teks asli) serta badge **"berubah"** bagi chunk yang belum ada di cache. Sesudah render, tampil **daftar lengkap per chunk** (teks chunk, teks ASR, skor, status cek, dan tombol **"↻ Ulang chunk"**).
- **Output siap editing:** WAV asli tanpa loudnorm (`<nama>_<preset>_raw.wav`), MP3 128k dengar cepat (`<nama>_<preset>_128k.mp3`), dan MP3 mastering `-14 LUFS` opsional (`<nama>_<preset>_<profil>_128k.mp3`).

### 2. Pembuktian Timing Render Parsial (Edit 2 Chunk — `job5_parsial_edit2`)
- Naskah Versi A (`11` chunk) diedit pada tepat 2 chunk (chunk 2 `"tenang"`→`"damai"`, chunk 8 `"padat"`→`"sibuk"`):
  - **Cache hit / miss:** **`9` hit (`0 dtk` GPU) / `2` miss**.
  - **Penilaian sambungan (`evaluate_seam_jump`):** 4 sambungan (kiri & kanan dari kedua chunk baru) semuanya halus (`jump=false`, `pitch_delta = 0,20–1,90 st`, `rms_delta = 0,07–0,55 dB`, `0` tetangga perlu dirender ulang).
  - **Waktu kirim → MP3 lokal:** **`51,84 dtk`** (hemat **68,3%** dibanding render penuh `163,40 dtk`!).
  - **Evaluasi jujur terhadap target `≤30 dtk`:** Meleset `+21,84 dtk` karena 2 tahap terukur: (a) `chunk_synth_sec = 29,90 dtk` (2 chunk baru memicu total `6` percobaan retry karena `rushed_speech` pada chunk 8; tanpa retry 2 chunk hanya `~10–12 dtk`), dan (b) `concat_export_sec = 10,75 dtk` karena worker masih menjalankan ulang Whisper ASR full-section + `librosa.pyin` full audio 57,7 dtk setiap kali rakit (memangkas re-ASR/pyin full-audio pada iterasi parsial akan langsung menghemat `~9 dtk` sehingga iterasi normal 2 chunk jatuh ke `~20–24 dtk`).

### 3. Audisi 1 Kalimat Sama × 4 Preset Sederhana Netral (`speed = 1.00`, `pitch = 0.00`)
Kalimat uji: *"Selamat pagi, hari ini kita menguji karakter suara pada pengaturan sederhana agar mudah diedit sesuai kebutuhan video."*
Berkas gabungan: [`out_test/audisi_4preset_sederhana_128k.mp3`](out_test/audisi_4preset_sederhana_128k.mp3) (`40,34 dtk`, `-14,60 LUFS`, `-1,74 dBTP`, `flat 0,0`) · Laporan: [`out_test/audisi_4preset_sederhana_report.json`](out_test/audisi_4preset_sederhana_report.json).

| Preset Sederhana | Ref | `exag` / `cfg` | `speed` / `pitch` | DSP | Durasi | WPM | Median `p50` | RMS (dB) | ASR `word` / `char` |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **Narator Hidup** | `ref-tegas.wav` | `0.72` / `0.48` | `1.00` / `0.00` | `identity` | `9,84 dtk` | `103,7` | `117,26 Hz` | `-21,63` | **`1.0000` / `1.0000`** |
| **Tenang** | `ref-tenang.wav` | `0.35` / `0.35` | `1.00` / `0.00` | `identity` | `9,04 dtk` | `112,8` | `107,53 Hz` | `-23,34` | **`1.0000` / `1.0000`** |
| **Tegas** | `ref-v4-tegas.wav` | `0.76` / `0.56` | `1.00` / `0.00` | `identity` | `8,52 dtk` | `119,7` | `113,26 Hz` | `-21,46` | **`1.0000` / `1.0000`** |
| **Tanya-Jawab** | `ref-v4-tanya-jawab.wav` | `0.68` / `0.52` | `1.00` / `0.00` | `identity` | `8,44 dtk` | `120,9` | `119,31 Hz` | `-22,30` | **`1.0000` / `1.0000`** |

Keempat preset terbukti 100% netral tanpa DSP time-stretch/pitch-shift (`dsp_method = "identity"`), lolos ASR `1.0000`, dan menghasilkan karakter akustik yang berbeda nyata (`p50` `107,53–119,31 Hz`, tempo `103,7–120,9 WPM`) untuk telinga Beng.
