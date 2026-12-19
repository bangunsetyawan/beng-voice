# Naskah Rekam Optimasi Suara v4 — Gaya Bicara, Jeda, Intonasi (`?` / `!`), Penekanan, Nada Datar, TKJ & Tutorial

**Tujuan:** Memperkaya data suara Beng pada aspek **prosodi, gaya bicara alami, istilah teknis TKJ/YouTube, dan gaya imperatif tutorial** yang masih tipis atau kosong (`has_exclamation = 0` di `v3`) pada rekaman lama (`bagian1`–`bagian8`):
1. **4 Klip Referensi Baru (Blok A, tepat `25–30` kata = `~12–15 detik` per klip):** Bisa langsung dites ke `bank/` pada model `beng_t3_v3_1.safetensors` tanpa training ulang (`0 CCU` training).
2. **8 Berkas Latih Terukur (Blok 9–14, termasuk 13A/13B/13C):** Dirancang untuk direkam dalam **2 sesi segar** agar suara tetap prima dari awal sampai akhir, lalu digabung dengan rekaman lama jika membuat **`beng_t3_v4.safetensors`** *(file versi baru, tidak menimpa `v1`–`v3_1`)*.

**Setup Rekam & Jadwal 2 Sesi (Total Waktu Nyata ~45–75 Menit Termasuk Napas & Ulang):**
- Aplikasi: Audacity, **44.1 kHz Mono WAV**, simpan di `C:\Users\NOMENA\Documents\Audacity\` (salin ke `finetune/raw/` saat siap diproses).
- **Wajib rekam `5 detik` hening ruangan (*room tone*)** di awal atau akhir sesi (`roomtone-v4.wav`) dengan posisi mic & kipas identik agar lantai noise konsisten.
- **Sesi 1 (Suara Paling Segar — Artikulasi Berat & Referensi):**
  - Blok A (`ref-v4-mengalir.wav`, `ref-v4-tegas.wav`, `ref-v4-datar.wav`, `ref-v4-tanya-jawab.wav`)
  - Blok 13A (`bagian13a.wav`), Blok 13B (`bagian13b.wav`), Blok 13C (`bagian13c.wav`) — **WAJIB BACA VERBATIM** (persis teks, jangan diparafrase) agar transkrip ground truth cocok 1:1.
- **Sesi 2 (Prosodi, Gaya Narasi, Nada Datar & Tutorial):**
  - Blok 9 (`bagian9.wav`), Blok 10 (`bagian10.wav`), Blok 11 (`bagian11.wav`), Blok 12 (`bagian12.wav`), Blok 14 (`bagian14.wav`).
- **Catatan Penting Transkripsi & Penekanan:**
  - Untuk **Blok 12 & 13A–13C**, naskah ini sekaligus menjadi **transkrip manual terkoreksi** (jangan hanya mengandalkan Whisper, karena Whisper bisa salah menuliskan `"E ai"` atau singkatan TKJ).
  - Untuk **Blok 11**, daftar kata yang **dicetak tebal** disimpan manual bersama naskah ini (karena Whisper otomatis membuang penanda cetak tebal).
  - Untuk Blok 9–11 & 14: baca seperti berbicara langsung ke audiens di video — santai, mantap, natural. Jika salah ucap, diam 1–2 detik lalu ulangi kalimat itu dari awal.

---

## BLOK A — 4 Klip Referensi Utama (`bank/`, `25–30` kata = `~12–15` detik per klip)
*(Rekam paling bersih dan paling mewakili gaya suara yang Beng inginkan. Jarak mic stabil, tidak ada suara kipas/klik mouse. Beri hening 0,5 detik di awal dan akhir setiap klip.)*

### A1. Referensi Narator Mengalir (`ref-v4-mengalir.wav`)
*(Gaya utama harian: hangat, hidup, bernapas di koma, nada naik-turun natural.)*

Banyak orang mengira pekerjaan teknis itu selalu soal teori rumit. Padahal di lapangan, masalah yang sering bikin macet justru datang dari hal kecil yang terlewat di awal.

### A2. Referensi Tegas & Penekanan (`ref-v4-tegas.wav`)
*(Gaya pembongkaran poin penting: mantap, bertenaga, artikulasi tajam, tidak teriak tapi tegas.)*

Jangan sampai tertukar antara sekadar sibuk dan benar-benar beres! Kuncinya sederhana: bereskan fondasinya dulu, cek satu per satu dengan teliti, baru kita naikkan kecepatannya secara bertahap.

### A3. Referensi Datar Informatif (`ref-v4-datar.wav`)
*(Gaya penjelasan langkah, spesifikasi, dan data: tempo stabil, nada rata dan jernih, konsisten.)*

Pada pengujian pertama, waktu respon tercatat tiga puluh dua koma lima milidetik lewat delapan lompatan. Setelah jalur dirapikan, rata-ratanya turun menjadi sembilan belas koma dua milidetik.

### A4. Referensi Tanya-Jawab (`ref-v4-tanya-jawab.wav`)
*(Gaya interaktif: nada tanya naik bersih di akhir kalimat pertama, lalu turun mantap saat menjawab.)*

Pernah enggak kepikiran, kenapa pengaturan yang kelihatannya sepele sering menentukan stabil tidaknya sebuah sistem? Jawabannya sederhana: karena detail kecil itulah yang menjaga alur kerja tetap bersih setiap hari.

---

## BLOK 9 (`bagian9.wav`) — Gaya Bicara Mengalir, Transisi, Elipsis, Kutipan & Jeda (~3,5 menit)
*(Fokus: cara Beng berhenti di koma, daftar beruntun, titik dua, kalimat pendek pemukul 1–3 kata, elipsis `...`, kutipan langsung, dan jeda antar paragraf.)*

Begini logikanya. Ketika kita membangun sebuah sistem dari nol, entah itu jaringan sekolah, aplikasi layanan, atau alur produksi konten, bagian tersulitnya jarang ada di teknologi. Bagian tersulitnya hampir selalu ada di kebiasaan kerja kita sendiri.

Tunggu dulu. Coba kita mundur selangkah dan lihat polanya secara jujur.

Biasanya, kita langsung terburu-buru masuk ke eksekusi. Buka alat, pasang ini, ubah itu, lalu berharap semuanya langsung jalan mulus. Hasilnya? Kadang memang jalan di hari pertama, tapi begitu dipakai rutin... muncul masalah kecil yang bikin kita harus bongkar ulang dari awal.

Sering sekali saya mendengar orang bilang, "Yang penting jalan dulu, nanti belakangan baru dirapikan." Nah, di sinilah bedanya cara kerja yang tenang dan cara kerja yang grasa-grusu.

Kalau kita membiasakan diri berhenti sejenak sebelum mulai, ada tiga hal yang otomatis ikut rapi: pertama, tujuan akhirnya jelas; kedua, batas masalahnya terukur; dan ketiga, langkah cadangannya sudah disiapkan sejak sebelum gangguan muncul. Sederhana. Tidak perlu teori yang melangit, tapi efeknya langsung terasa di hasil kerja.

Sekarang coba perhatikan cara kita menyusun penjelasan. Saat menyampaikan daftar panjang seperti alat ukur, kabel, catu daya, dan cadangan komponen, jangan dibaca lurus dalam satu tarikan napas. Beri ruang tipis di setiap koma, lalu turunkan nada sedikit di kata terakhir sebagai tanda bahwa daftarnya selesai.

Hal yang sama berlaku saat kita masuk ke inti pembahasan. Gunakan jeda yang sedikit lebih panjang sebelum membuka jawaban, misalnya seperti ini: intinya cuma satu... pastikan setiap tahap bisa diuji sebelum lanjut ke tahap berikutnya.

Jangan salah. Jeda bukan tanda ragu-ragu. Justru sebaliknya, jeda yang pas membuat kalimat kita terdengar lebih berwibawa, lebih mudah dicerna, dan memberi waktu bagi pendengar untuk ikut berpikir bersama kita.

Jadi mulai sekarang, biasakan memberi ruang napas di setiap perpindahan gagasan. Pelan saat membuka konteks, mantap saat masuk ke poin inti, lalu beri jeda penuh sebelum berpindah ke bagian selanjutnya.

---

## BLOK 10 (`bagian10.wav`) — Spektrum Intonasi Tanda Tanya (`?`), Pertanyaan Pilihan & Artikulasi `h` (~3,5 menit)
*(Fokus: bedakan tanya pendek pemicu, tanya retoris, tanya panjang berklausa, pertanyaan pilihan, dan tanya langsung dijawab. Perhatikan kejelasan huruf `h` pada kata **keahlian, perhatian, memahami, berhasil, kebutuhan, perlahan** saat nada naik di ujung `?`.)*

Pernah enggak kepikiran, kenapa dua orang dengan alat yang persis sama bisa menghasilkan kualitas kerja yang jauh berbeda? Aneh, kan? Padahal panduannya sama, waktunya sama, bahkan bahannya pun tidak jauh beda.

Terus, sebenarnya apa yang bikin beda?

Apakah karena keahlian teknisnya semata? Atau justru karena perhatian terhadap detail kecil yang sering dianggap remeh? Coba kita tanyakan ke diri sendiri: selama ini, apakah kita benar-benar memahami cara kerja alat yang kita pakai, atau hanya hafal urutan tombolnya saja?

Masuk akal, bukan?

Kalau dihadapkan pada dua pilihan, kita mau ambil jalur yang serba cepat tapi rapuh, atau jalur yang sedikit lebih pelan tapi stabil untuk jangka panjang? Apakah butuh biaya tambahan untuk merapikan alur kerja sejak awal? Sama sekali tidak. Yang dibutuhkan cuma disiplin memeriksa sebelum lanjut.

Kalau pondasinya saja belum kokoh, kira-kira sampai kapan sebuah sistem bisa bertahan tanpa error? Dan seandainya besok muncul kebutuhan baru yang lebih berat, apakah cara kerja lama masih cukup untuk mengejarnya?

Nah, coba lihat dari sisi lain. Kenapa banyak proyek yang awalnya penuh semangat, eh, di tengah jalan malah berhenti begitu saja? Apakah targetnya terlalu tinggi? Atau perencanaannya sejak awal memang kurang realistis?

Jangan-jangan, kita sendiri yang terlalu sering pindah haluan sebelum satu langkah benar-benar berhasil?

Bagaimana cara memastikan langkah kita sudah di jalur yang tepat? Gampang saja: tanyakan tiga hal setiap kali selesai mengerjakan sesuatu. Pertama, apa yang barusan berjalan mulus? Kedua, bagian mana yang paling banyak membuang waktu? Dan ketiga, perubahan kecil apa yang bisa kita terapkan besok supaya hasilnya makin bersih?

Kalau kita terbiasa mengajukan pertanyaan yang tepat, bukankah jawabannya jadi jauh lebih mudah ditemukan? Dan bukankah keahlian sejati memang tumbuh perlahan dari kebiasaan mengevaluasi hasil kerja sendiri?

---

## BLOK 11 (`bagian11.wav`) — Tanda Seru (`!`), Pembuka/Penutup & Penekanan Kata (~3,5 menit)
*(Fokus: kontras energi — jangan datar terus dan jangan teriak terus. Tekankan kata yang **dicetak tebal** dengan bobot suara alami dan jeda mikro. Catatan: daftar kata tebal di bawah ini disimpan manual sebagai label penekanan v4.)*

Halo teman-teman, selamat datang kembali! Hari ini kita bakal membongkar satu masalah klasik yang sering bikin pekerjaan teknis berputar di tempat!

Hati-hati di bagian ini! Banyak orang terpeleset justru saat mereka merasa pekerjaannya sudah hampir selesai.

Ingat baik-baik: **bukan** seberapa cepat kita memulai yang paling menentukan, **tapi** seberapa rapi kita menutup detail terakhirnya! Percuma prosesnya terlihat canggih kalau hasil akhirnya masih bocor di sana-sini!

Perhatikan perbedaannya. Kalau ada dua pilihan, jangan **langsung** mengambil yang paling ramai dibicarakan orang. Uji dulu di kondisi nyata! Lihat datanya, rasakan sendiri performanya, baru ambil keputusan!

Satu hal lagi yang sering dilupakan: jangan pernah meremehkan cadangan! Sekali saja berkas utama rusak tanpa salinan, pekerjaan berhari-hari bisa lenyap dalam hitungan detik! Itu bukan menakut-nakuti, itu kejadian nyata yang sudah terlalu sering terjadi di lapangan!

Nah, sekarang tarik napas sebentar. Turunkan temponya lagi.

Penekanan tidak selalu harus disampaikan dengan suara keras. Kadang, justru saat suara kita tenang lalu menekan **satu** kata kunci, pesannya jauh lebih menancap. Misalnya begini: alat ini **memang** gratis, tapi nilainya bukan di harga nol rupiahnya — nilainya ada di **kendali penuh** yang tetap berada di tangan kita sendiri!

Persis di titik inilah bedanya terlihat! Orang yang asal pakai akan panik begitu layanan berubah aturan. Sementara orang yang paham sistemnya tetap tenang, karena ia tahu **persis** bagian mana yang harus disentuh!

Jadi pegang satu prinsip ini: **rapi** di persiapan, **hemat** di sumber daya, dan **tuntas** di pengujian! Terima kasih sudah menyimak sampai selesai — sampai ketemu di pembahasan berikutnya!

---

## BLOK 12 (`bagian12.wav`) — Nada Datar Informatif, Data Tabel, Tanggal/Jam, IP/Port & Kontras `e`/`é` (~4 menit)
*(Fokus: nada datar, jernih, stabil seperti membaca spesifikasi, baris tabel, dan dokumentasi. **Wajib baca verbatim** sebagai ground truth. Ucapkan vokal `e` taling `/e/` secara jelas pada: **sepele, memang, tergeser, metode, energi, efektif, paket, teknis, referensi, estimasi, berbeda, pendek, selesai, E ai, era, efek, sore, ide, kode** — bedakan tajam dari `e` pepet `/ə/` pada **terus menerus, sederhana, sementara, bekerja, berjalan, perlahan**.)*

Sekarang kita masuk ke bagian data dan perbandingan teknis. Di bagian ini, kita baca secara datar, runtut, dan jelas agar setiap angkanya mudah ditangkap.

Pada catatan pengukuran tanggal sembilan belas Desember dua ribu dua puluh enam pukul delapan lewat tiga puluh menit, terdapat tiga perangkat utama yang diuji dalam kondisi beban normal. Perangkat pertama bekerja dengan prosesor empat inti berkecepatan tiga koma tujuh gigahertz dan memori delapan gigabita. Perangkat kedua memakai prosesor dua inti dengan memori empat gigabita serta penyimpanan seratus dua puluh delapan gigabita. Sementara perangkat ketiga berjalan hemat daya dengan memori dua gigabita, khusus untuk pemantauan terus menerus selama dua puluh empat jam.

Untuk jalur jaringan lokal, alamat tujuan utama berada di sepuluh titik sepuluh titik sepuluh titik satu, dengan alamat server aplikasi di sepuluh titik sepuluh titik sebelas titik lima puluh sembilan. Sementara untuk layanan uji coba lokal di jaringan rumah, alamatnya seratus sembilan puluh dua titik seratus enam puluh delapan titik nol titik satu pada port delapan nol delapan nol, dan panel pantau berjalan di port delapan nol sembilan nol. Saat perintah pengujian dijalankan, paket data melewati delapan titik lompatan dengan waktu tempuh rata-rata tiga puluh dua koma lima milidetik, dan tingkat kehilangan paket nol persen.

Berikutnya, mari kita baca ringkasan baris tabel perbandingan hasil uji suara dari tiga tahap pengembangan. Baris pertama, tahap satu: durasi seratus delapan detik, tempo seratus enam belas koma enam kata per menit, dan status selesai diuji. Baris kedua, tahap dua: tempo seratus tujuh koma sembilan kata per menit, jeda koma nol koma dua dua detik, dan jeda kalimat nol koma empat enam detik. Baris ketiga, tahap tiga: jeda koma nol koma tiga delapan detik, jeda kalimat nol koma tujuh nol detik, dan jeda antar paragraf satu koma satu lima detik.

Sekarang kita latih pembedaan bunyi huruf vokal secara khusus. Di era otomatisasi dan E ai saat ini, metode kerja yang efektif memang jauh lebih menghemat energi daripada sekadar bekerja keras terus menerus. Dua cara yang terlihat sederhana bisa memberi efek yang sangat berbeda pada hasil akhirnya. Dalam waktu yang relatif pendek, kebiasaan lama perlahan tergeser oleh sistem baru yang lebih rapi. Hal yang dulu tampak sepele — seperti memilih referensi suara, menyusun kode, dan menghitung estimasi jeda — ternyata menentukan apakah sebuah ide bisa selesai tepat waktu atau justru mandek di sore hari. Sementara sistem berjalan otomatis di latar belakang, kita tetap memegang kendali penuh atas setiap parameter teknis yang kita pakai.

Sebagai penutup bagian teknis: setiap pembaruan konfigurasi wajib dicatat lengkap bersama tanggal, nilai parameter, dan hasil verifikasinya. Pastikan tidak ada berkas arsip lama yang tertimpa, semua proses tambahan sudah dimatikan hingga nol koma nol nol per jam, dan hasil akhirnya sudah dicek langsung sebelum digunakan untuk produksi.

---

## BLOK 13A (`bagian13a.wav`) — Jaringan, Server & TKJ/PKL (*Wajib Verbatim*, ~1,5 menit)
*(Rekam di Sesi 1 saat suara paling segar. Baca persis kata per kata, ucapkan singkatan & istilah jaringan persis seperti kebiasaan bicara Beng di kelas dan tutorial.)*

Di kelas praktik TKJ maupun saat mendampingi siswa PKL di lapangan, tantangan terbesarnya bukan cuma menghafal teori, melainkan benar-benar menguasai struktur dan arsitektur sistem secara praktis. Banyak hal yang kelihatannya sepele, padahal kalau konfigurasi dasarnya meleset sedikit saja, efeknya bisa merambat seperti rantai ke seluruh jaringan.

Ambil contoh paling nyata saat kita membangun infrastruktur server sekolah yang harus berjalan stabil dua puluh empat per tujuh. Dari sisi perangkat keras, kita wajib memeriksa kompatibilitas CPU, GPU, RAM, SSD, catu daya UPS, hingga pengaturan BIOS sebelum sistem operasi Linux Debian atau Windows dipasang. Di atasnya, kita menata layanan jaringan lewat router MikroTik dan switch: mulai dari pembagian LAN, WAN, VLAN, alamat IP sepuluh titik sepuluh titik sepuluh titik satu garis miring dua puluh empat, layanan DHCP, DNS, gateway, subnet, port, firewall, proxy, sampai akses jarak jauh via SSH dan VPN.

Untuk urusan verifikasi koneksi, langkah paling spesifik yang biasa kita jalankan adalah perintah ping dan traceroute. Dari situ kita bisa membaca langsung berapa jumlah hop, berapa besar latency, serta berapa rata-rata round-trip time menuju server tujuan. Ketika bandwidth stabil dan jalur protokol TCP maupun UDP bersih, waktu tempuh bertahan di tiga puluh dua koma lima milidetik dengan keberhasilan sembilan puluh sembilan koma sembilan persen.

---

## BLOK 13B (`bagian13b.wav`) — Web, Otomasi, AI & Konten YouTube (*Wajib Verbatim*, ~1,5 menit)
*(Rekam di Sesi 1 setelah jeda minum 1–2 menit dari 13A. Baca verbatim.)*

Pola yang sama berlaku saat kita mengelola aplikasi web, automasi, dan publikasi konten digital. Di sisi pengembangan, kita terbiasa bekerja dengan Python, skrip CLI, format JSON, HTML, CSS, database, kontainer Docker, serta sinkronisasi repositori di GitHub dan Gitea. Sementara untuk website sekolah berbasis WordPress dan Elementor, kita memanfaatkan koneksi HTTP dan HTTPS lewat API dan URL resmi agar pengelolaan domain, hosting, cache, backup, hingga optimasi SEO berjalan lebih efisien tanpa perlu plugin berbelit-belit.

Di dunia produksi konten YouTube, Shorts, Reels, dan TikTok, urusan teknis dan kreativitas justru saling menopang. Seorang kreator tidak cukup hanya mengedit di CapCut, lalu menunggu angka CTR, RPM, CPM, dan pendapatan AdSense naik sendiri. Kita tetap perlu mengevaluasi desain UI dan UX, menjaga ritme narasi, menyusun preset audio, melakukan render, export, hingga kalibrasi mastering di angka minus empat belas LUFS dengan penguatan suara dada plus empat koma satu desibel di rentang delapan puluh sampai dua ratus dua puluh hertz dan bitrate seratus dua puluh delapan kilobit per detik.

Dengan ekosistem AI, LLM, dan TTS yang dikelola mandiri, semua alur produksi ini bisa berjalan lebih hemat dan tetap berada di bawah kendali kita sendiri.

---

## BLOK 13C (`bagian13c.wav`) — Konsonan Gugus, Artikulasi `h` & Angka Kompleks (*Wajib Verbatim*, ~1,5 menit)
*(Rekam di Sesi 1 setelah jeda singkat dari 13B. Jaga artikulasi tajam pada gugus konsonan dan huruf `h` di tengah kata.)*

Sekarang kita masuk ke bagian yang paling sering menguji kejelasan artikulasi. Perhatikan kata-kata berbunyi khusus dengan variasi konsonan seperti khusus, khawatir, syarat, masyarakat, sinyal, evaluasi, validasi, verifikasi, inovasi, versi, zona, dan izin. Begitu juga istilah panjang seperti optimalisasi, implementasi, stabilitas, transparansi, autentikasi, enkripsi, dan statistik. Jangan diburu-buru; ucapkan perlahan, jaga huruf h dan konsonan akhirnya agar tidak hilang, termasuk pada kata keahlian, perhatian, kehabisan, memahami, bertahan, serta merombak.

Terakhir, untuk urusan angka kompleks, versi, dan satuan, baca semuanya secara runtut dan mantap. Mulai dari tahun seribu sembilan ratus sembilan puluh delapan hingga era dua ribu dua puluh enam sampai dua ribu tiga puluh, ukuran berkas model satu koma nol enam gigabita pada versi tiga titik satu, batas ambang nol koma nol lima, perbandingan satu banding dua, saldo enam ratus empat koma empat empat unit, hingga estimasi anggaran satu juta dua ratus lima puluh ribu rupiah. Dengan latihan kosakata lengkap seperti ini, pelafalan kita akan jauh lebih siap menghadapi naskah nyata di jenjang SD, SMP, SMA, SMK, maupun proyek profesional sehari-hari.

---

## BLOK 14 (`bagian14.wav`) — Imperatif Tutorial, Kosakata Harian & Pembuka/Penutup Video (~2,5 menit)
*(Fokus: genre utama channel tutorial Beng — nada memandu langkah demi langkah, lugas, ramah, jelas saat memberi perintah dan peringatan error.)*

Oke, sekarang kita langsung praktik langkah demi langkah. Pertama, buka browser di komputer kalian, lalu masuk ke halaman dashboard utama. Kalau diminta login, masukkan nama pengguna dan password yang sudah disiapkan, kemudian tekan Enter.

Setelah masuk, klik menu setting di pojok kanan atas, lalu scroll pelan ke bagian jaringan. Pastikan status perangkat sudah online sebelum kita melakukan update atau download berkas konfigurasi. Pilih file yang sesuai, simpan di folder kerja utama, lalu klik tombol upload untuk mengirimnya ke server.

Perhatikan bagian ini baik-baik. Kalau setelah disimpan muncul pesan error atau lampu indikator masih menyala merah, jangan panik dulu! Periksa kembali alamat link dan pengaturan default-nya, cek kabel jaringan satu per satu, lalu lakukan restart perangkat dan tunggu sekitar sepuluh detik.

Biasanya, setelah perangkat menyala ulang, koneksi akan langsung stabil kembali. Kalau masih offline, coba logout dulu dari akun admin, bersihkan cache browser, lalu ulangi proses login dari awal. Dan satu kebiasaan wajib sebelum menutup sesi: selalu buat backup file konfigurasi terbaru supaya sewaktu-waktu kita tidak perlu mengatur ulang dari nol.

Nah, kurang lebih begitu alur praktisnya. Gampang diikuti, kan? Kalau kalian punya kendala saat mencoba di rumah atau di bengkel sekolah, tulis saja di kolom komentar di bawah, nanti kita bahas bareng. Jangan lupa dukung channel ini dengan like dan subscribe kalau materinya bermanfaat — sampai jumpa di tutorial berikutnya!
