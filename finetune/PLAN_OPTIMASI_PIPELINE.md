# Rencana Tersimpan — Optimasi Pipeline `beng-voice` (Normalizer, Alur 0 CCU, Hemat Colab & Suara v4)

Dokumen ini menyimpan seluruh rencana peningkatan yang disepakati setelah uji live perdana Web UI (`20261219-164429_narasi`, `0.10 CCU`, saldo tersisa `604.44 CCU`) dan disinkronkan penuh dengan hasil **audit kode & arsitektur dari Mus (Muse AI)** pada commit `28e8068` (19 Des 2026).

---

## Ringkasan Masalah yang Ditemukan (Uji Perdana + Audit Kode Terverifikasi)

### A. Masalah Uji Perdana
1. **Digit & desimal mentah belum dieja:** di `finetune/text_normalizer.py`, baru tahun `2000–2099` yang otomatis dikonversi. Akibatnya `8 hop` terdengar `"ad-hoc"` dan `32,5` terdengar `"38"` meski di-retry 5x penuh.
2. **Istilah teknis TKJ/IT belum masuk kamus:** `traceroute`, `server`, `round-trip time`, `hop`, dll. belum ada di `finetune/pronunciation_lexicon.json`, memicu retry tambahan.
3. **Startup Colab dominan di sesi pendek:** dari total `6 mnt 21 dtk`, ~`4,5 menit` habis di nyalakan VM baru + OAuth Drive + instal ulang `venv312` + download ulang bobot dasar Chatterbox & Whisper `large-v3-turbo` dari Hugging Face; render aktual 3 chunk + mastering lokalnya sendiri cepat (~`1–1,5 menit`).
4. **Satu kalimat salah = render ulang semua:** audio per chunk belum disimpan terpisah, sehingga perbaikan kecil pada 1 kalimat saat ini mengharuskan render ulang satu naskah utuh.

### B. 8 Temuan Kode Kritis (Hasil Audit Mus — Terverifikasi Lokal)
1. **Fallback senyap ke model `v2` & `strict=False` tanpa verifikasi kunci:** `infer_v2.py:24` masih memakai default `beng_t3_v2.safetensors`, dan `load_state_dict(..., strict=False)` di `infer_v2.py:722` menyembunyikan kunci hilang. **Perbaikan:** `model_path` wajib eksplisit + cetak basename/jumlah kunci + gagal keras bila ada `missing_keys`.
2. **Loop retry mahal & metrik tidak jujur:** syarat early-stop `word >= 0.999 and char >= 0.99` (`infer_v2.py:585`) memaksa hampir tiap chunk membayar 5x sintesis + 5x Whisper beam5 + 5x `librosa.pyin` (padahal `pyin` tidak masuk kunci seleksi di `:564-570`); `word_similarity` rendah tidak menjadi flag (`is_clean` hanya cek `len(flags) == 0` di `:311`) sehingga chunk rusak tetap lolos tanpa status `needs_review`; `total_retries` menghitung `best_attempt - 1` (`:589`), bukan jumlah percobaan yang benar-benar terbayar.
3. **`eval_norm` menghukum respelling kamus & `"subscribe"` substring di banned list:** `eval_norm` (`infer_v2.py:95-108`) belum menyamakan alias kamus (`Éy Pi Ai` vs `api`, `Si Pi Yu` vs `cpu`, dll.) dan `BANNED_HALLUCINATIONS` (`:30-36`) mem-flag `"subscribe"` meski memang bagian dari CTA sah di naskah.
4. **`split_max_words` tidak dibaca kode Python:** `split_max_words: 26` di `pronunciation_lexicon.json:104` tidak pernah dibaca; kalimat panjang tanpa `,`, `;`, `:` tidak pernah dipecah (`text_normalizer.py:238`).
5. **Blok gaya `[narator]`/`[tegas]`/`[tenang]` menimpa preset + `ref` utuh:** `STYLE_TO_PRESET` (`infer_v2.py:51-56`) melempar `[narator]` ke `narator_standar` (`ref-narator.wav`), memicu lompatan timbre mendadak di tengah naskah `narator_hidup_v31`. **Perbaikan:** ubah menjadi delta (`exag`/`speed`/`pitch`/jeda) di atas preset & `ref` aktif.
6. **3 salinan logika jeda yang divergen:** `recommended_pause` di `text_normalizer.py:312` diabaikan `infer_v2.py`, sementara `webui/runner.py:375-395` menduplikasinya lagi. **Perbaikan:** satu helper bersama `resolve_chunk_pause` untuk ketiganya.
7. **Mastering double single-pass `loudnorm` & default CLI lama:** `master_audio.py:341` masih default `masterA_jernih_padat`, dan baik jalur CLI MP3 (`infer_v2.py:317` + master) maupun `webui/runner.py:906` + `apply_mastering` menjalankan `loudnorm` satu-pass dua kali. **Perbaikan:** default `master_dokumenter_dinamis`, kirim WAV mentah tanpa `loudnorm` → **two-pass `loudnorm`** lokal + gerbang LUFS (`-14 ± 1`), True Peak (`<= -1.0 dBTP`), dan `flat_factor == 0.0` tertulis.
8. **Keamanan Web UI `--host 0.0.0.0` & URL OAuth di disk:** tanpa token, `--host 0.0.0.0` membuka render (bakar CCU), edit kamus, dan stop Colab ke seluruh LAN; selain itu URL OAuth penuh tertulis di `runner.log` dan `state.json`. **Perbaikan:** token wajib untuk akses non-loopback + cek `Origin`/`Host` untuk semua `POST` + redaksi query OAuth saat menulis ke disk.

---

## Urutan Eksekusi Revisi (Disepakati Beng + Mus)

### Tahap 0 (`0 CCU` — Dokumen & Naskah Rekam v4)
- Sinkronkan seluruh hasil audit ke dokumen ini (`finetune/PLAN_OPTIMASI_PIPELINE.md`).
- Revisi [naskah_rekam_v4_prosodi.md](naskah_rekam_v4_prosodi.md):
  - Pangkas **Blok A** ke `25–30` kata (`~12–15 dtk`) + tambah klip **A4 tanya-jawab** (`ref-v4-tanya-jawab.wav`) + instruksi **5 dtk room tone**.
  - Lengkapi **Blok 12** agar seluruh kata target `é` (`energi`, `berbeda`, `pendek`, `selesai`, `E ai`, dst.) benar-benar terucap utuh + 6–8 kalimat kontras `é` awal/tengah/akhir + baca baris tabel, tanggal/jam, IP beroktet nol & port.
  - Pecah **Blok 13** (sebelumnya `544` kata di akhir sesi) menjadi **13A (Jaringan/TKJ)**, **13B (Web/Konten/AI)**, **13C (Artikulasi/Konsonan Gugus/Angka)** dengan aturan baca **verbatim** & jadwal 2 sesi segar.
  - Tambah **Blok 14 (`bagian14.wav`)**: kalimat imperatif tutorial (*"klik menu..., masukkan..., tekan Enter"*), kosakata harian (`online/download/setting/restart/login/password`), dan pembuka/penutup video natural.

### Tahap 1A (`0 CCU` — Perbaikan Kritis Kode)
- `finetune/text_normalizer.py`: satu helper bersama `resolve_chunk_pause`, `resolve_style_preset` (delta tanpa ganti `ref`), `split_max_words=20` aktif memecah kalimat panjang di kata penghubung alami, dan `build_eval_alias_map`.
- `finetune/infer_v2.py`: `model_path` wajib + gagal keras bila `missing_keys > 0`; `eval_norm` memakai alias kamus; `BANNED_HALLUCINATIONS` sadar konteks naskah; `pyin` hanya di kandidat pemenang; retry jujur (`attempts_paid`/`total_retries_paid`) + status `needs_review` (`word < 0.95`); seed deterministik per chunk berbasis hash isi (persiapan render parsial).
- `finetune/master_audio.py`: default `master_dokumenter_dinamis`, two-pass `loudnorm` sejati dari WAV mentah, gerbang LUFS/True-Peak/`flat_factor` tertulis; hapus double `loudnorm` di `webui/runner.py`.
- `webui/server.py` & `webui/runner.py`: cek `Origin`/`Host` pada semua `POST`, token autentikasi wajib untuk akses non-loopback (`--token` / auto-generate), dan redaksi URL OAuth sebelum ditulis ke `runner.log`/`state.json`.

### Tahap 1B (`0 CCU` — Korpus Uji Emas, Normalizer Angka/TKJ & Pra-Audit Web UI)
- **Korpus Uji Emas (`finetune/tests/test_normalizer_golden.py`, `>= 60` kasus):** termasuk uji terima wajib naskah job perdana (`8 hop`, `32,5 milidetik`, `traceroute`, `round-trip time`, `server`) yang harus lolos **lampu hijau** setelah normalisasi (0 digit mentah), sementara sisa placeholder `[narator]teks[/narator]` memicu **lampu merah**.
- **Normalizer Angka & Satuan Presedensi Ketat (`finetune/text_normalizer.py`):**
  1. IPv4 + CIDR + Port (`10.10.10.1/24`, `192.168.0.1:8080`)
  2. Rasio/jadwal/jam (`24/7`, `1:2`, `08:30 WIB`)
  3. Versi perangkat lunak (`v3.1`, `v3.1.0`)
  4. Mata uang Rupiah (`Rp 150.000`, `Rp1.250.000`)
  5. Rentang angka & satuan (`80–220 Hz`, `2027–2030`)
  6. Angka bertanda (`-14 LUFS`, `+4,1 dB`), persen (`99,9%`), dan satuan (`ms`, `Hz/kHz/MHz/GHz`, `Mbps/Gbps/kbps`, `KB/MB/GB/TB`, `dB`, `st`, `WPM`, `CCU`)
  7. Desimal koma Indonesia (`32,5`, `0,05`) **sebelum** pemecahan koma klausa
  8. Ribuan bertitik Indonesia (`1.500`, `100.000`, `1.250.000`)
  9. Tahun 4 digit (`1900–2099`)
  10. Kardinal bulat umum (`0` s.d. miliaran)
- **Kamus TKJ/IT/Web/YouTube/Harian (`finetune/pronunciation_lexicon.json`):** ekspansi kosakata teknis + `asr_aliases` + daftar `ambiguous_conventions`.
- **Konverter Tabel Ber-Templat dengan Persetujuan Beng:** tabel Markdown/tab ditandai sebagai **blocker merah** di Pra-Audit (tidak dikonversi diam-diam agar tidak mengarang narasi editorial); Web UI menampilkan draf templat per baris untuk disetujui Beng sebelum mengganti teks.
- **Pra-Audit Web UI (`0 CCU`) & Auto-Refresh Colab Pill:** lampu 🔴/🟡/🟢, tombol 1-klik `+ Simpan ke Kamus` untuk istilah asing baru, estimasi durasi & CCU, konfirmasi sadar bila masih ada blocker merah sebelum Render Colab, serta auto-refresh pil status Colab di topbar saat job berjalan.

### Tahap 2 (Colab — Perintah Terpisah Beng: Instrumentasi & Benchmark)
- Tambahkan timestamp per tahap (nyala VM, unggah, OAuth, venv, unduh HF, muat model FUSE) lalu jalankan **1 sesi benchmark** membandingkan:
  1. Jalur terbukti `venv312` (`Python 3.12.3` + `torch 2.6.0+cu124`).
  2. Eksperimen **`venv` Python `3.13` dengan `--system-site-packages`** memakai `torch 2.14.1+cu130` bawaan host Colab (penyimpangan sadar dari pin resmi `chatterbox-tts` yang mem-pin `torch==2.6.0` & `transformers==4.46.3`): pasang `chatterbox-tts --no-deps`, kunci `transformers==4.46.3` di venv, sediakan `libcublas.so.12` untuk `faster-whisper`/`ctranslate2`. **Syarat wajib:** harus lolos gerbang ASR & rentang nada yang sama persis dengan `venv312`; bila gagal, tetap pakai jalur terbukti `venv312`.
  3. Prefetch unduh HF paralel dengan instal venv, plus evaluasi apakah arsip tunggal Drive benar-benar hemat `>60` detik.
- Kurangi deadline `drivemount` dari `900s` ke `~300s` dan mulai `drivemount` segera setelah sesi aktif.

### Tahap 3 (Colab — Perintah Terpisah Beng: Worker Persisten, Persistensi Chunk & Batch)
- **Worker persisten di VM:** muat Chatterbox + `beng_t3_v3_1` + Whisper **1x**, baca antrean job, tulis WAV mentah per chunk + manifest segera, unduh bertahap per naskah, lalu `colab stop --all` + verifikasi `0.00/hr`.
- **Batch Queue:** 1x start VM, 1x OAuth, 1x muat model untuk beberapa naskah yang sudah lampu hijau di Pra-Audit.
- **Cache arsip tunggal Drive** (hanya bila Tahap 2 membuktikan hemat `>60` dtk & ruang Drive cukup ~4–5 GB): arsip tunggal diekstrak ke `/content/` (JANGAN menjalankan venv/HF langsung di FUSE Drive), kunci arsip wajib memuat versi + `sha256`.
- **Orkestrator cadangan Mus:** VM Mus memiliki `colab-cli` akun yang sama (`bangun164`, saldo CCU bersama) sehingga bisa menjadi cadangan saat WIN-NOMENA mati — dengan aturan keras **maksimal 1 orkestrator pada satu waktu**.

### Tahap 4 (Colab — Perintah Terpisah Beng: Render Parsial & Mode Studio Berpagar)
- **Render Parsial Berkunci Cache:** simpan WAV mentah tiap chunk sebelum jeda (jeda dibangkitkan ulang lokal 0 CCU saat rakit FFmpeg). Kunci cache wajib mencakup: `tts_text` akhir, `punct_type`, `exag_delta`, `explicit_pause`, `style`, seluruh parameter preset, hash file referensi, identitas model, versi jadwal retry, **seed stabil per chunk** (bukan indeks posisi), serta bendera `is_final_global_chunk` (`closing_mult 0.95`) & `is_last_chunk_of_sec`.
- **Penilaian Sambungan:** saat render ulang 1 chunk, pilih kandidat yang `p50`/RMS-nya paling dekat dengan median tetangga (atau opsi render chunk + 2 tetangga).
- **Mode Studio Berpagar:** berbasis worker persisten yang sama, dengan pagar ketat: timer idle terlihat `15` menit, batas keras sesi `±45` menit, unduh otomatis tiap render, cek sesi yatim saat UI dinyalakan, dan **tanpa** ping keep-alive palsu.

### Tahap 5 (Paralel Kapan Saja — `0 CCU` Training: Blok A & Parameter Inferensi)
- Uji 4 klip referensi baru dari Blok A (`ref-v4-mengalir.wav`, `ref-v4-tegas.wav`, `ref-v4-datar.wav`, `ref-v4-tanya-jawab.wav`) langsung pada `beng_t3_v3_1.safetensors`.
- Verifikasi di runtime apakah `model.generate()` versi terpasang menerima `repetition_penalty`, `min_p`, `top_p`, `t3_speech_cond_prompt_len`; uji **1 variabel per eksperimen** (`repetition_penalty` mulai dari `1.0–1.1` karena token speech wajar berulang).

### Tahap 6 (`0 CCU` — Custom Skill Lokal `indonesian-voice-cloning`)
- Bungkus SOP empiris `beng-voice` (`v1`–`v4`) ke `~/.gemini/config/skills/indonesian-voice-cloning/SKILL.md` (riset Marketplace & GitHub terverifikasi: belum ada skill publik khusus fine-tuning klon suara Bahasa Indonesia native).

### Tahap 7 (Colab — Perintah Terpisah Beng: Training `beng_t3_v4.safetensors`)
Syarat sebelum training dimulai: rekaman **Blok 9–14** selesai + **test set evaluasi baru siap**:
- **Evaluasi baru (wajib sebelum training):**
  - Split held-out **per berkas sumber** (bukan acak per klip dari 12 berkas sama agar tidak bocor).
  - Test set `>= 30` kalimat x `3` seed (tidak memakai ulang 6 kalimat turnamen v2 yang terkontaminasi).
  - Metrik objektif berlapis: **formant F1/F2 `é` vs `e`** (karena Whisper menormalisasi `é -> e`), **ECAPA speaker cosine**, **kemiringan F0 akhir kalimat `?`**, ground truth dari naskah verbatim Blok 9–14, serta **A/B buta telinga Beng**.
- **Arsitektur Training `beng_t3_v4.safetensors` (file baru, arsip `v1`–`v3_1` utuh):**
  - **Jalur utama: LoRA (`r=16–32`) berangkat dari `beng_t3_v3_1.safetensors`** (mengingat `v3` full-train mengkolapskan `é` ke `L2=0.00062` dan pemenang selalu di epoch awal); evaluasi tiap `0.5` epoch, maks `6–8` epoch.
  - **Perlindungan `é`/`É`:** bekukan baris `é(402)`/`É(370)` (`LR=0`) selama training v4 + ukur `L2(é, e)` dan probe `é` di tiap kandidat (kolaps = gugur atau jalankan resep bedah v3.1 sebagai penutup).
  - **Continuous Prosody Conditioning:** hitung skalar hanya dari **rentang F0 persentil** klip Beng (keluarkan RMS agar slider `exaggeration` tidak berubah jadi kenop volume; `emotion_adv_fc` tetap beku; verifikasi respons monoton slider).
  - **CFG Conditioning Dropout (`10%`):** drop sebagian emotion/cond prompt, **JANGAN** drop speaker embedding (menghindari pengenceran identitas suara).
  - **Bobot Loss:** `loss_text` di kisaran `0.10–0.25` (dibanding `0.05` di v3.1 / `1.0` di v3) dengan fokus utama pada `loss_speech`.
  - **Silero VAD + Transkrip Terkoreksi:** pakai transkrip manual terkoreksi untuk Blok 12–13 dan simpan penanda penekanan Blok 11 secara manual.
  - **S3Gen (`beng_s3gen_v4.safetensors`):** diparkir terakhir; hanya dicoba bila metrik speaker cosine membuktikan tekstur mikro masih kurang.

---

## Keputusan Telinga Beng (Ambiguitas Pelafalan yang Diparkir)

Hal-hal berikut **tidak ditebak diam-diam** — normalizer memberikan default sementara yang konsisten dan menandainya secara transparan di Pra-Audit agar Beng dapat mengunci preferensi akhirnya di tab **Kamus Pelafalan**:

| Pola / Istilah | Default Sementara di Normalizer / Kamus | Alternatif yang Perlu Keputusan Telinga Beng |
| :--- | :--- | :--- |
| Port angka (`:8090`, `:8080`) | `port delapan nol sembilan nol` (digit-per-digit untuk port 4 digit) | `port delapan ribu sembilan puluh` |
| IP beroktet nol (`192.168.0.1`) | `... titik nol titik satu` | `... titik kosong titik satu` |
| `HTTPS` | `Ha Té Té Pé És` | `Éyc Ti Ti Pi És` |
| `SSH` | `És És Ha` | `És És Éyc` |
| `VLAN` | `Vi Lén` | `Fi Lan` |
| `router` | `ruter` | `rauter` |
| `cache` | `kés` | `céce` / `kasy` |
| `WiFi` | `Wai Fai` | `Wi Fi` |
