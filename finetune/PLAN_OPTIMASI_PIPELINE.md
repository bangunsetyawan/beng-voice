# Rencana Tersimpan — Optimasi Pipeline `beng-voice` (Normalizer, Alur 0 CCU, Hemat Colab & Suara v4)

Dokumen ini menyimpan seluruh rencana peningkatan yang disepakati setelah uji live perdana Web UI (`20261219-164429_narasi`, `0.10 CCU`, saldo tersisa `604.44 CCU`) agar bisa langsung dieksekusi bertahap kapan pun Beng siap.

---

## Ringkasan Masalah yang Ditemukan di Uji Perdana
1. **Digit & desimal mentah belum dieja:** di `finetune/text_normalizer.py`, baru tahun `2000–2099` yang otomatis dikonversi. Akibatnya `8 hop` terdengar `"ad-hoc"` dan `32,5` terdengar `"38"` meski di-retry 5x penuh.
2. **Istilah teknis TKJ/IT belum masuk kamus:** `traceroute`, `server`, `round-trip time`, `hop`, dll. belum ada di `finetune/pronunciation_lexicon.json`, memicu retry tambahan.
3. **Startup Colab dominan di sesi pendek:** dari total `6 mnt 21 dtk`, ~`4,5 menit` habis di nyalakan VM baru + OAuth Drive + instal ulang `venv312` + download ulang bobot dasar Chatterbox & Whisper `large-v3-turbo` dari Hugging Face; render aktual 3 chunk + mastering lokalnya sendiri cepat (~`1–1,5 menit`).
4. **Satu kalimat salah = render ulang semua:** audio per chunk belum disimpan terpisah, sehingga perbaikan kecil pada 1 kalimat saat ini mengharuskan render ulang satu naskah utuh.

---

## Fase 1 — Matangkan Naskah 100% di Lokal (`0 CCU`, Prioritas Utama)
Prinsip: **jangan pernah membakar CCU sebelum naskah 100% matang dan bersih di lokal.**

### 1.1 Upgrade `finetune/text_normalizer.py` (Normalizer Bahasa Indonesia Lengkap)
- **Angka bulat umum (`0` s.d. miliaran) & ribuan bertitik:** `8` → `delapan`, `150` → `seratus lima puluh`, `1.500` → `seribu lima ratus`, `100.000` → `seratus ribu`. Tahun `1900–2099` tetap mempertahankan format tahun sambung (`duaribu duapuluh tujuh`).
- **Desimal koma Indonesia:** `32,5` → `tiga puluh dua koma lima`, `0,05` → `nol koma nol lima`, diproses **sebelum** pemecahan koma klausa agar koma desimal tidak salah menjadi jeda napas.
- **Angka & pola teknis (TKJ / jaringan / spesifikasi):**
  - Alamat IP: `10.10.10.1` → `sepuluh titik sepuluh titik sepuluh titik satu`
  - Port & CIDR: `:8090`, `/24` → ejaan bersih yang disepakati
  - Rentang angka & satuan: `80–220 Hz`, `32,5 ms`, `100 Mbps`, `1,66 GHz`, `8 GB`, `12,5%`, `Rp 150.000`, `-14 LUFS`, `+4,1 dB`
- **Konverter Tabel Otomatis:** mendeteksi tabel Markdown (`| Kolom A | Kolom B |`) atau hasil salin-tempel Excel/tab dan mengubahnya menjadi kalimat narasi berjeda rapi per baris (tidak membacakan simbol `| --- |`).
- **Proteksi chunk terlalu pendek:** deteksi dan peringatan bila ada tag/potongan `<= 2` kata (seperti sisa `[narator]teks[/narator]`).

### 1.2 Perkaya `finetune/pronunciation_lexicon.json`
- Tambahkan kosakata teknis yang sering dipakai Beng (jaringan/TKJ/server/AI/YouTube): `traceroute`, `round-trip time`, `server`, `router`, `hop`, `latency`, `bandwidth`, `firewall`, `MikroTik`, `DHCP`, `DNS`, `VLAN`, `SSH`, `Linux`, `Docker`, `Windows`, `WiFi`, `Ethernet`, `SSD`, `RAM`, `NVMe`, `IP`, `TCP`, `UDP`, `HTTP`, `HTTPS`, `URL`, `CLI`, dll.
- Semua tetap dapat diedit/diuji langsung dari tab **Kamus Pelafalan** di Web UI.

### 1.3 Upgrade "Uji Kering" → **Pra-Audit Naskah (`0 CCU`) + Draf Dengar Lokal (Opsional)**
- **Lampu Audit Pra-Render di Web UI (instan, `0 CCU`):**
  - 🔴 **Blokir / Peringatan Keras:** masih ada digit mentah, simbol aneh (`|`, `/`, `@`, `#`), atau placeholder `[narator]teks[/narator]`.
  - 🟡 **Cek Kamus:** daftar kata berbahasa Inggris / singkatan kapital yang belum tercatat di kamus → tombol 1-klik untuk langsung menambahkan ke tab Kamus.
  - 🟡 **Cek Ritme:** tandai chunk terlalu pendek (`<= 2` kata) atau terlalu panjang (`> 26` kata tanpa koma).
  - 🟢 **Pratinjau Final:** tampilkan teks exact yang akan dibaca T3 (dengan highlight `é`), jumlah chunk, jeda tiap chunk, estimasi durasi, dan estimasi CCU sebelum tombol Render ditekan.
- **Opsional — Draf Audio Lokal Gratis (`0 CCU`):**
  - Putar pratinjau cepat naskah memakai TTS lokal ringan (Windows SAPI bawaan atau Piper TTS offline di CPU — 100% gratis, 0 CCU) khusus untuk mengecek **alur kalimat, ejaan angka/istilah, dan jeda** sebelum finalisasi ke Colab.

---

## Fase 2 — Optimasi Colab (Pangkas Startup, Kurangi OAuth & Hemat CCU)

### 2.1 Strategi Utama: "Matangkan di Lokal → Render Batch Sekali Jalan"
- Kumpulkan 1–5 naskah/segmen yang sudah **lampu hijau** di Pra-Audit (`0 CCU`) ke **Antrean Batch (Queue)** Web UI.
- Colab menyala **1x**, OAuth **1x**, muat model ke VRAM **1x**, merender semua naskah berurutan tanpa menutup Python, mengunduh semua hasil, lalu langsung `colab stop --all` + verifikasi `0.00/hr`.
- **Dampak terukur:** 3 naskah terpisah butuh ~`18 menit` (`~0.30 CCU`, 3x OAuth) → dalam 1 batch hanya ~`6,5 menit` (`~0.11 CCU`, 1x OAuth, hemat >60%).

### 2.2 Cache Arsip Tunggal di Google Drive (`/content/drive/MyDrive/beng-voice/cache/`)
- Saat ini setiap VM baru mengunduh ulang paket Python (`venv312`) + bobot dasar Chatterbox + Whisper `large-v3-turbo` (~3–4 GB dari Hugging Face).
- Rencana: simpan arsip tunggal (`hf_cache.tar` dan/atau `venv312.tar.zst`) di Google Drive lalu ekstrak cepat ke SSD lokal VM `/content/` (menghindari baca ribuan file kecil langsung lewat FUSE Drive yang lambat).
- **Syarat sebelum diaktifkan:** cek sisa kuota penyimpanan Google Drive Beng terlebih dahulu (butuh ruang kosong ~4–5 GB).

### 2.3 Mode Sesi Studio (Keep-Alive dengan Auto-Idle Shutdown)
- Untuk sesi revisi aktif (dengar hasil → ubah 1–2 kalimat/parameter → render lagi):
  - Worker kecil di Colab menjaga `beng_t3_v3_1` + Whisper tetap **standby di VRAM T4** sehingga render ke-2 dst cukup **~15–45 detik** tanpa OAuth ulang.
  - Tarif T4 sangat ringan (`~1,1–1,2 CCU/jam`), namun tetap dilindungi **timer auto-mati otomatis** (mis. 15–20 menit idle → otomatis `colab stop --all` + verifikasi `0.00/hr`), **auto-refresh pil status Colab** di topbar Web UI, dan auto-stop saat server Web UI ditutup.

### 2.4 Simpan Chunk Terpisah + **Render Parsial & Re-Assemble Lokal (`0 CCU`)**
- Simpan file `.wav` per chunk + `chunks_manifest.json` di `out_ui/<job>/chunks/`.
- Manfaat besar:
  - **Ubah jeda antar kalimat / ganti profil mastering:** cukup sambung ulang lokal pakai FFmpeg (**`0 CCU`, <3 detik**).
  - **Perbaiki 1 kalimat yang nadanya meleset dari 30 chunk:** cukup render ulang **1 chunk itu saja** (~10 detik di Colab) lalu gabungkan ulang lokal dengan 29 chunk lainnya.

### 2.5 Opsi Mode Render Dua Tingkat
- **Mode Final (default):** verifikasi Whisper `large-v3-turbo` + auto-retry (akurasi maksimal).
- **Mode Draf Cepat (opsional):** 1 pass atau Whisper ringan (`small`/nonaktif) saat hanya ingin cek cepat warna intonasi/tempo — memangkas waktu GPU & CCU hingga 2–3x.

---

## Fase 3 — Optimasi Suara Beng & Upgrade Arsitektur Fine-Tuning `v4`
Acuan naskah tersimpan di `finetune/naskah_rekam_v4_prosodi.md` (termasuk **Blok A** + **Blok 9–13**).

### 3.1 Tahap Cepat (`0 CCU` training)
- Rekam **Blok A** (3 klip referensi 12–15 detik: `ref-v4-mengalir.wav`, `ref-v4-tegas.wav`, `ref-v4-datar.wav`) → bersihkan lokal & taruh di `bank/` → langsung uji pada `beng_t3_v3_1.safetensors`.

### 3.2 Parameter Inferensi Tambahan (Belum Diekspos di `infer_v2.py` / Web UI)
Saat ini `synth_raw()` di `finetune/infer_v2.py` baru memakai `exaggeration`, `cfg_weight`, dan `temperature`. Untuk kontrol artikulasi dan prosodi yang lebih presisi (terutama pada istilah serapan & konsonan gugus), tambahkan dukungan parameter bawaan Chatterbox T3 berikut ke `voice_presets_v2.json`, `infer_v2.py`, dan Web UI (di bagian *Parameter Lanjutan*):
- **`repetition_penalty` (`1.10–1.50`):** mencegah pengulangan suku kata / gagap pada kata panjang & istilah asing.
- **`min_p` (`0.02–0.15`) & `top_p` (`0.85–1.00`):** memangkas token liar/selip konsonan tanpa membekukan dinamika intonasi (lebih halus daripada menurunkan `temperature` secara agresif).
- **`t3_speech_cond_prompt_len`:** uji variasi panjang prompt conditioning referensi untuk keseimbangan kemiripan warna suara vs fleksibilitas intonasi.

### 3.3 Upgrade Pipeline Training `v4` (`beng_t3_v4.safetensors` — File Baru, Arsip Lama Utuh)
Gabungkan **Blok 9–13** (`~16–18 menit`) dengan 12 rekaman lama (`~28 menit` → total **`~44–46 menit`** audio bersih) dengan 6 peningkatan di atas `ft_train_t3_v3.py`:
1. **Continuous Acoustic Prosody Conditioning:** ganti `EMOTION_MAP` 4 angka statis (`0.35 / 0.50 / 0.62 / 0.74`) dengan skor `emotion_val` kontinu per klip yang dihitung langsung dari **rentang F0 (semitone) + energi RMS + tanda baca (`?`/`!`)** tiap klip asli Beng, sehingga kontrol `exaggeration` saat inferensi memetakan dinamika suara Beng secara halus.
2. **CFG Conditioning Dropout (`10%`):** acak drop conditioning saat training agar kontrol `cfg_weight` saat inferensi jauh lebih responsif dan bersih.
3. **Differential / Layer-wise LR + Speech-Focused Loss:** beri bobot loss lebih tinggi pada `speech_logits` (mis. `0.25 * loss_text + 1.0 * loss_speech`) dan pisahkan LR untuk `text_emb`/`text_head` agar jarak embedding `é`/`É` hasil bedah `v3.1` tetap terjaga tajam.
4. **Silero VAD + Oversampling Fonem Sulit (`ft_prepare_dataset_v4.py`):** potong hening ujung presisi tanpa merusak jeda internal, perluas `PHONETIC_INITIAL_PROMPT` Whisper dengan kosakata Blok 9–13, dan tambahkan tag fokus `has_hard_cluster` (`kh/sy/ny/h-tengah/gugus konsonan`), `has_acronym`, dan `has_numeric_spoken`.
5. **Turnamen Kandidat Full T3 vs LoRA (rank 32/64):** mengadaptasi praktik `gokhaneraslan/chatterbox-finetuning`, adu hasil Full T3 (layer-wise LR) melawan LoRA T3 di evaluasi objektif (Whisper word/char sim + pitch range + probe `e`/`é` + probe serapan/angka).
6. **Eksperimen Opsional Decoder `S3Gen`:** bila setelah T3 `v4` kemiripan tekstur vokal mikro masih ingin dinaikkan, uji adaptasi ringan S3Gen CFM decoder dan simpan terpisah sebagai `beng_s3gen_v4.safetensors` *(tanpa mengubah file lama)*.

---

## Fase 4 — Riset Skill GitHub & Custom Skill Native Bahasa Indonesia
### 4.1 Hasil Penelusuran Nyata (Terverifikasi)
- **Agent Marketplace:** `0` plugin/skill tersedia untuk TTS / voice cloning / Chatterbox.
- **GitHub Agent Skills (`SKILL.md`):** yang ada di publik baru sebatas wrapper zero-shot inferensi berbahasa Inggris/umum — **belum ada skill publik yang khusus menangani fine-tuning klon suara Bahasa Indonesia native**:
  - `oyi77/1ai-skills` (`voice-chatterbox-tts`) — wrapper CLI inferensi Chatterbox + Whisper word-level timing.
  - `beatra-ai/ai-voice-cloning-skill` — workflow voice cloning zero-shot umum.
  - `kedbin/chatterbox-skills` — otomasi voiceover Chatterbox Turbo.
  - `SamurAIGPT/open-ai-voice-agent` (`agents/voice-cloning/SKILL.md`) — blueprint umum narasi/dubbing.
- **GitHub Fine-Tuning Toolkits (acuan teknis untuk diadaptasi ke `v4`):**
  - `gokhaneraslan/chatterbox-finetuning` — toolkit fine-tuning Chatterbox (LoRA/full, Silero VAD, smart vocab extension, dukungan `s3gen`).
  - `grandhigh/Chatterbox-TTS-Indonesian` — checkpoint dasar Bahasa Indonesia yang menjadi fondasi `beng-voice`.

### 4.2 Rencana Membuat Custom Skill Lokal Permanen (`indonesian-voice-cloning`)
- Karena ilmu empiris `beng-voice` (`v1`–`v3.1`: pemisahan token `é`/`É`, frozen token surgery, WPM guard, adaptive consonant-lock retry, normalisasi angka/singkatan Indonesia, mastering lokal FFmpeg, dan SOP Colab anti-bocor CCU) justru lebih lengkap daripada skill publik yang ada, kita dapat membungkusnya menjadi **Custom Skill standar `SKILL.md`** lokal (mis. `~/.gemini/config/skills/indonesian-voice-cloning/SKILL.md`).
- Manfaatnya: setiap sesi baru di masa depan (termasuk untuk proyek suara lain atau versi `v4`+) langsung mewarisi protokol training, evaluasi, dan inferensi klon suara Bahasa Indonesia native tanpa harus mengulang riset atau menjelaskan aturan dari awal.

---

## Urutan Eksekusi yang Disarankan Nanti
1. **Fase 1 (0 CCU):** Normalizer lengkap (angka/desimal/IP/satuan/tabel) + kamus TKJ + Pra-Audit Naskah Web UI + auto-refresh topbar Colab.
2. **Fase 3.1 (0 CCU training) & 3.2:** Uji 3 klip referensi baru dari Blok A (`naskah_rekam_v4_prosodi.md`) + buka parameter `top_p`, `min_p`, `repetition_penalty` di `infer_v2.py` & Web UI.
3. **Fase 2:** Batch Queue + Simpan Chunk / Render Parsial + Mode Sesi Studio (auto-idle stop) + opsi cache HF/venv di Drive.
4. **Fase 4 (0 CCU):** Bangun custom skill lokal `indonesian-voice-cloning` (`SKILL.md`).
5. **Fase 3.3:** Fine-tune `beng_t3_v4.safetensors` setelah rekaman Blok 9–13 selesai.
