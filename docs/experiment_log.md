# Experiment Log - Hybrid Recommendation Pipeline

Dokumen ini mencatat eksekusi teknis pipeline dari pembentukan fitur hingga
evaluasi. Bagian 1-11 mendokumentasikan run baseline semantik sebagai arsip.
Bagian 12 mencatat run aktif dengan MPNet, Bagian 13 pipeline metadata, Bagian
14 late fusion, Bagian 15 funnel MovieLens dan candidate pool, Bagian 16 ground
truth `Rel_q`, Bagian 17 perankingan in-pool, Bagian 18 metrik dan uji statistik,
Bagian 19 sensitivitas `MAX_NEIGHBORS`, Bagian 20 sensitivitas jendela waktu
`Rel_q`, dan Bagian 21 ablasi token `decade_*`.

Bagian 18 berisi evaluasi kuantitatif, tetapi dokumen ini tetap mencatat eksekusi
teknis, bukan naskah hasil. Pembahasan dan kesimpulan untuk laporan ditulis
terpisah.

> **Status dokumen:** Bagian 1-11 mendokumentasikan run baseline 396.254 film
> pada 12 November 2026 dan disimpan sebagai arsip. Run aktif memakai dataset
> pemodelan 386.886 film dengan model MPNet; ringkasannya ada di Bagian 12.
> Phase 4 sampai 12, yaitu matriks metadata, late fusion, funnel MovieLens,
> ground truth, perankingan in-pool, evaluasi, sensitivitas `MAX_NEIGHBORS`,
> sensitivitas jendela waktu, dan ablasi token `decade_*`, didokumentasikan
> di Bagian 13 sampai 21. Path artifact pada bagian 1-11 mengikuti lokasi saat
> run; di repository sekarang baseline disimpan di
> `artifacts/archive/semantic_baseline/`.

Tanggal pencatatan baseline: 12 November 2026.

## 1. Ringkasan

| Item | Nilai |
|---|---|
| Dataset mentah | 443.610 baris, 29 kolom |
| Film unik setelah deduplikasi | 429.755 |
| Film dengan teks semantik | 396.254 |
| Film tanpa teks semantik | 33.501 |
| Dimensi embedding | 768 |
| Jumlah embedding | 396.254 |
| Waktu encoding | 1.671,52 detik (± 27,9 menit) |
| Peak VRAM | 393,8 MiB |
| Device | `cuda:0` |
| Batch size | 8 |

## 2. Lingkungan

| Komponen | Versi / Nilai |
|---|---|
| Python | 3.11.18 |
| Package manager | uv 0.13.7 |
| PyTorch | 2.15.0+cu134 |
| CUDA tersedia | Ya |
| sentence-transformers | 6.2.0 |
| NumPy | 2.4.6 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| GPU | NVIDIA GeForce RTX 3050, 4 GB VRAM |
| RAM | ± 15,6 GB |
| Parquet engine | pyarrow |

## 3. Eksperimen 1 - Audit Dataset

**Tujuan:** memahami struktur dan kualitas data sebelum preprocessing.

**Input:** `data/raw/TMDB  IMDB Movies Dataset.csv`

**Hasil:**

- 443.610 baris, 29 kolom.
- 429.755 ID unik.
- 3.463 grup ID duplikat, melibatkan 17.318 baris.
- Tidak ada ID kosong.
- Tidak ada baris yang identik penuh.
- `id` bertipe `int64`; metadata berupa string comma-separated, bukan JSON.

**Missing value pada kolom penelitian:**

| Kolom | Missing | Whitespace-only |
|---|---:|---:|
| `overview` | 44.973 | 64 |
| `tagline` | 349.602 | 0 |
| `keywords` | 271.970 | 0 |
| `genres` | 83.793 | 0 |
| `directors` | 10.003 | 0 |
| `writers` | 64.952 | 0 |
| `cast` | 69.641 | 0 |

**Catatan:** empat tagline berisi nilai placeholder `none`, `n/a`, atau `-`.

## 4. Eksperimen 2 - Deduplikasi

**Tujuan:** menghasilkan satu record per film dengan metadata terlengkap.

**Aturan:** skor kelengkapan tujuh kolom relevan; tie-break panjang teks
setelah whitespace dibersihkan; tie-break terakhir urutan baris.

**Hasil:**

```text
input  : (443610, 29)
output : (429755, 29)
duplicate IDs: 0
```

**Perbandingan dengan `keep="first"`:**

| Metrik | Nilai |
|---|---:|
| Film dengan baris berbeda | 2.294 |
| `cast` yang berhasil dipertahankan | 1.662 |
| `genres` yang berhasil dipertahankan | 18 |
| `overview` yang berhasil dipertahankan | 4 |
| `tagline` yang berhasil dipertahankan | 1 |
| `keywords` yang berhasil dipertahankan | 1 |

**Output:** `data/processed/movies.parquet` (128.069.380 byte).

Verifikasi round-trip dengan `pd.testing.assert_frame_equal` berhasil.

## 5. Eksperimen 3 - Pembentukan dan Audit Teks Semantik

**Tujuan:** membentuk `semantic_text` dan mengukur panjang token sebelum
encoding.

**Aturan penggabungan:**

```text
Overview: {overview}

Tagline: {tagline}

Keywords: {keywords}
```

Field kosong dilewati.

**Hasil:**

| Metrik | Nilai |
|---|---:|
| Baris master | 429.755 |
| `semantic_text` tidak kosong | 396.254 |
| `semantic_text` kosong | 33.501 |
| Punya metadata tetapi tanpa teks | 33.405 |
| Tanpa teks dan tanpa metadata | 96 |

**Output:**

- `artifacts/semantic_baseline/semantic_text.parquet` (60.001.596 byte)
- `artifacts/semantic_baseline/token_lengths.parquet` (1.721.495 byte)

**Token audit:**

| Statistik | Nilai |
|---|---:|
| Teks diukur | 396.254 |
| Minimum | 5 |
| Median | 61 |
| Persentil 90 | 140 |
| Persentil 95 | 168 |
| Persentil 99 | 215 |
| Maksimum | 782 |
| Teks > 250 token | 520 (0,13%) |
| Teks > 512 token | 16 (0,0040%) |

`max_seq_length` model: **512**.

Keputusan baseline: pertahankan batas 512. Teks yang melebihi batas akan
terpotong saat encoding.

## 6. Eksperimen 4 - Encoding SBERT

**Model:** `sentence-transformers/multi-qa-distilbert-cos-v1`

**Konfigurasi:**

```text
device       : cuda:0
batch_size   : 8
max_length   : 512
normalize    : True
dtype output : float32
```

**Hasil:**

```text
embeddings shape : (396254, 768)
embeddings dtype : float32
movie_ids shape  : (396254,)
movie_ids dtype  : int64
unique ids       : 396254
```

**Waktu dan memori:**

- Encoding: 1.671,52 detik.
- Peak GPU memory: 393,8 MiB.
- Benchmark 500 teks sebelumnya: 4,09 detik, ± 122 teks/detik.

Estimasi awal sekitar 54 menit, tetapi eksekusi aktual sekitar 27,9 menit.
Perbedaan ini menunjukkan sampel benchmark tidak sepenuhnya mewakili distribusi
panjang teks seluruh dataset.

**Output:**

| File | Ukuran |
|---|---:|
| `artifacts/semantic_baseline/embeddings.npy` | 1.217.292.416 byte |
| `artifacts/semantic_baseline/movie_ids.npy` | 3.170.160 byte |
| `artifacts/semantic_baseline/config.json` | 638 byte |

## 7. Verifikasi Artifact

**Pemeriksaan:**

| Pemeriksaan | Hasil |
|---|---|
| Shape embedding | `(396254, 768)` |
| Dtype embedding | `float32` |
| Shape movie_ids | `(396254,)` |
| Dtype movie_ids | `int64` |
| ID unik | 396.254 |
| Norm sampel | 0,99999994-1,0000001 |
| Nilai finite sampel | Ya |
| Pembacaan ulang `mmap_mode="r"` | Berhasil |

**Spot check alignment:**

| ID | Judul | Baris |
|---|---|---:|
| 27205 | Inception | 0 |
| 157336 | Interstellar | 1 |
| 155 | The Dark Knight | 2 |
| 862 | Toy Story | 73 |

## 8. Sanity Check Similarity

**Metode:** cosine similarity dihitung sebagai dot product karena embedding
sudah L2-normalized. Film query dikeluarkan dengan mengubah skornya menjadi
`-inf`.

**Contoh hasil Top-1:**

| Query | Top-1 | Similarity | Observasi |
|---|---|---:|---|
| Inception | Respect the Jux | 0,5609 | Cluster crime/heist |
| Interstellar | The Beyond | 0,6550 | Cluster science fiction/space |
| The Dark Knight | The Dark Knight Rises | 0,6963 | Franchise Batman/DC |
| Toy Story | Toy Story 3 | 0,7221 | Sekuel resmi, lalu kartun lama |

**Rentang skor empat query Inggris:** ± 0,52-0,72.

**Temuan kualitatif:**

- Interstellar menghasilkan cluster film luar angkasa yang koheren.
- The Dark Knight menghasilkan film Batman/DC.
- Inception menghasilkan film crime/heist/psychological thriller.
- Toy Story menghasilkan tiga sekuel resmi, lalu beberapa kartun lama dengan
  karakter "Woody". Ini menunjukkan embedding juga dapat tertarik pada
  kemiripan leksikal, bukan hanya tema.
- Beberapa rekomendasi memiliki `genre_overlap = 0` tetapi similarity cukup
  tinggi, misalnya Inception → American Psycho. Artinya sinyal teks tidak
  identik dengan genre.

**Output contoh:**

- `results/recommendations/semantic_top10_descriptive.csv`
- `results/recommendations/semantic_top10_non_english.csv`
- `results/semantic_text_audit.csv`

## 9. Pemeriksaan Film Non-Inggris

Dua film dengan teks berbahasa Rusia diuji:

| Query | Similarity | Komposisi `original_language` Top-10 |
|---|---|---:|
| Yegor's Grief (77994) | 0,80-0,83 | 7 `ru`, 3 `en` |
| Sokrovishche (64060) | 0,77-0,80 | 6 `ru`, 4 `en` |

Similarity lebih tinggi daripada contoh film Inggris. Namun hasil ini **tidak**
dapat diartikan sebagai kualitas rekomendasi yang lebih baik.

**Catatan metadata:** sebagian film berlabel `original_language = en` memiliki
`spoken_languages = Russian` atau kosong. Karena itu, analisis bahasa tidak
boleh hanya bergantung pada `original_language`.

**Interpretasi awal:** kemiripan tinggi pada teks Cyrillic dapat dipengaruhi
kesamaan bahasa/script. Model yang dipakai berfokus pada bahasa Inggris.
Temuan ini dicatat sebagai keterbatasan, bukan kesimpulan final.

## 10. Unit Test

Perintah:

```powershell
uv run pytest -q
```

Hasil: **32 passed**.

Cakupan:

- loader: path, folder, suffix, file kosong
- validator: missing, whitespace, duplikat ID, kolom hilang
- deduplikasi: kelengkapan, tie-break, urutan, null ID
- path: root project dan path absolut
- text preprocessing: label, field kosong, placeholder, index
- SBERT wrapper: validasi input, shape output, nilai non-finite

## 11. Catatan Teknis

- Model dimuat sekali dan dipakai ulang; tidak ada encoding berulang per
  eksperimen alpha.
- Embedding disimpan sebagai `float32` untuk menghemat ruang.
- `movie_ids.npy` wajib dibaca bersama `embeddings.npy`; tanpa file ID,
  embedding tidak dapat dipetakan ke film.
- `semantic_text` kosong tidak di-encode; film tetap berada di master dataset.
- Encoding menggunakan model pretrained tanpa fine-tuning.

## 12. Run Aktif - Dataset Pemodelan 386.886

**Tanggal pencatatan:** 27 November 2026.

Run ini menggantikan baseline sebagai acuan pipeline semantik. Populasi berubah
dari 396.254 film baseline menjadi 386.886 film dataset pemodelan setelah filter
bahasa dan filter metadata. Model juga diganti dari DistilBERT ke MPNet, sehingga
semua embedding dihitung ulang.

### 12.1 Ringkasan

| Item | Nilai |
|---|---|
| Dataset sumber | `data/processed/movies_final.parquet` (388.241) |
| Dataset pemodelan | `results/final_dataset/movies_modeling.parquet` (386.886) |
| Film dibuang filter metadata | 1.355 |
| Tanpa token inti | 1.053 |
| Token metadata kurang dari dua | 302 |
| `semantic_text` tidak kosong | 386.886 |
| Model | `sentence-transformers/all-mpnet-base-v2` |
| Dimensi embedding | 768 |
| Jumlah embedding | 386.886 |
| Waktu encoding | 2.600,59 detik (43,3 menit) |
| Peak VRAM | 1.288,2 MiB |
| Device | `cuda:0` |
| Batch size | 32 |

### 12.2 Audit Token

| Statistik | Nilai |
|---|---:|
| Teks diukur | 386.886 |
| Median | 62 |
| Persentil 90 | 140 |
| Persentil 95 | 168 |
| Persentil 99 | 214 |
| Maksimum | 370 |
| Teks > 250 token | 356 |
| Teks > `max_seq_length` | 0 |
| `max_seq_length` | 384 |

Tidak ada teks yang terpotong. Baseline DistilBERT memiliki 16 teks di atas 512
token.

### 12.3 Verifikasi Artifact

| Pemeriksaan | Hasil |
|---|---|
| Shape embedding | `(386886, 768)` |
| Dtype embedding | `float32` |
| Shape `movie_ids` | `(386886,)` |
| ID unik | 386.886 |
| Urutan ID sama dengan dataset | Ya |
| `semantic_text` sama dengan dataset | Ya |
| Norm sampel | 1,0 |
| Nilai finite sampel | Ya |
| `n_texts` config | 386.886 |

### 12.4 Tabel Top-K

| Pemeriksaan | Hasil |
|---|---:|
| Baris | 3.868.860 |
| Film query | 386.886 |
| Baris per film | 10 |
| Rank lengkap | 1 sampai 10 |
| Self recommendation | 0 |
| Similarity minimum | 0,281988 |
| Similarity maksimum | 1,000001 |
| Pasangan di atas 0,9999 | 11.524 |

Delapan query sampel dihitung ulang dari embedding. Himpunan top-10-nya sama
dengan CSV, dengan selisih similarity maksimum 1,02e-6 karena pembulatan
`float32` dan format CSV enam desimal.

### 12.5 Audit Teks Kembar

| Metrik | Nilai |
|---|---:|
| Film berbagi `semantic_text` | 2.872 (0,742 persen) |
| Grup `semantic_text` kembar | 877 |
| Grup `semantic_text` terbesar | 112 |
| Baris overview dalam grup kembar | 4.082 |
| Grup overview kembar | 1.276 |
| Grup overview terbesar | 113 |
| Grup dengan judul sama semua | 461 (1.168 film) |
| Grup dengan judul berbeda | 815 (2.914 film) |
| Baris top-K terdampak | 73.702 (1,91 persen) |
| Film query terdampak | 17.590 |
| Pasangan similarity di atas 0,9999 | 11.524 |
| Pasangan dengan teks identik | 11.077 |

### 12.6 Output Aktif

| File | Isi |
|---|---|
| `results/semantic/embeddings.npy` | Matriks 386.886 x 768 |
| `results/semantic/movie_ids.npy` | ID sejajar embedding |
| `results/semantic/semantic_text.parquet` | Teks yang di-encode |
| `results/semantic/token_lengths.parquet` | Panjang token per film |
| `results/semantic/config.json` | Konfigurasi encoding |
| `results/recommendations/semantic_all_top10.csv` | Top-K dengan metadata |
| `results/recommendations/semantic_all_top10_raw.csv` | Top-K tanpa metadata |
| `results/recommendations/semantic_all_top10.parquet` | Top-K format parquet |
| `results/semantic_duplicate_*.csv` | Empat artifact audit duplicate |

### 12.7 Perbedaan dengan Baseline

| Item | Baseline 396.254 | Aktif 386.886 |
|---|---:|---:|
| Film | 396.254 | 386.886 |
| Model | DistilBERT | MPNet |
| Batas model | 512 | 384 |
| Token maksimum | 782 | 370 |
| Teks di atas batas model | 16 | 0 |
| Teks di atas 250 | 520 | 356 |
| Batch size | 8 | 32 |
| Waktu encoding | 1.671,52 detik | 2.600,59 detik |
| Peak VRAM | 393,8 MiB | 1.288,2 MiB |

### 12.8 Unit Test

Perintah:

```powershell
uv run pytest -q
```

Hasil: **32 passed**.

## 13. Phase 4 - Fitur Metadata

**Tanggal pencatatan:** 26 November 2026.

### 13.1 Ringkasan

| Item | Nilai |
|---|---|
| Input | `results/final_dataset/movies_modeling.parquet` |
| Baris | 386.886 |
| Kolom sumber | 7 dengan penanda peran |
| Vectorizer | CountVectorizer biner |
| Ukuran kosakata | 709.132 |
| Nilai bukan nol | 3.598.847 |
| `CAST_LIMIT` | 3 |

### 13.2 Konfigurasi

| Parameter | Nilai |
|---|---|
| `binary` | `True` |
| `lowercase` | `False` |
| `token_pattern` | `(?u)\b\w+\b` |
| `min_df` | 1 |
| `max_df` | 1.0 |
| `ngram_range` | (1, 1) |
| `dtype` | `float32` |

### 13.3 Kepadatan dan Distribusi

| Metrik | Nilai |
|---|---:|
| Baris tanpa token | 0 |
| Token minimum per baris | 2 |
| Median token per baris | 9 |
| Token maksimum per baris | 575 |
| Kepadatan matriks | 0,0013 persen |

Kepadatan dihitung dari 3.598.847 nilai bukan nol dibagi
386.886 x 709.132 sel, yaitu sekitar 274 miliar sel. Karena itu matriks disimpan
dalam format sparse CSR. Menyimpannya padat akan memakan lebih dari 1 TB.

### 13.4 Komposisi Kosakata

| Peran | Token unik | Porsi kosakata |
|---|---:|---:|
| `cast` | 320.966 | 45,26 persen |
| `writer` | 235.380 | 33,19 persen |
| `director` | 152.507 | 21,51 persen |
| `country` | 240 | 0,03 persen |
| `genre` | 19 | 0,00 persen |
| `decade` | 16 | 0,00 persen |
| `runtime` | 4 | 0,00 persen |

Kosakata didominasi nama orang, karena nama adalah himpunan terbuka. Genre hanya
19 token karena merupakan himpunan tertutup.

### 13.5 Tabel Top-K Metadata

| Pemeriksaan | Hasil |
|---|---:|
| Baris | 3.868.860 |
| Film query | 386.886 |
| Rank lengkap | 1 sampai 10 |
| Self recommendation | 0 |

### 13.6 Dokumentasi Pendukung

Delapan tabel CSV di `results/metadata/documentation/` mencatat contoh teks
metadata, contoh token, contoh terbesar, ringkasan panjang, cakupan peran,
kosakata per peran, contoh duplikat, dan hitungan per tahap pipeline.

## 14. Phase 5 - Late Fusion

**Tanggal pencatatan:** 28 November 2026.

### 14.1 Ringkasan

| Item | Nilai |
|---|---|
| Metode | Fusion eksak per blok |
| Normalisasi | Min-max per query |
| Pengecualian diri | `NaN` sebelum normalisasi, `-inf` setelahnya |
| Rumus | `alpha * semantic_norm + (1 - alpha) * metadata_norm` |
| `BLOCK_SIZE` | 128 |
| Device | `cuda` |
| Nilai `alpha` | 7 |
| Baris per `alpha` | 3.868.860 |
| Waktu eksekusi | 4.158,24 detik (69,3 menit) |
| Peak VRAM | 2.847,3 MiB |

### 14.2 Kenapa Fusion Eksak

Skor penuh 386.886 x 386.886 tidak muat di memori, sehingga dihitung per blok
query. Untuk setiap blok, skor semantik dan metadata dihitung terhadap seluruh
386.886 kandidat.

Alternatifnya, union top-K, hanya mempertimbangkan film yang sudah masuk sepuluh
teratas di salah satu jalur. Pada data ini irisan top-10 kedua jalur memiliki
median nol, sehingga union akan membuang banyak kandidat yang layak.

### 14.3 Verifikasi

| Pemeriksaan | Hasil |
|---|---|
| Baris setiap `alpha` | 3.868.860 |
| Film query setiap `alpha` | 386.886 |
| Rank lengkap 1 sampai 10 | Ya |
| Self recommendation | 0 |
| Skor maksimum | 1,0 di semua `alpha` |
| `alpha = 1.0` sama dengan top-K semantik | Ya |
| `alpha = 0.0` sama dengan top-K metadata | Sama secara himpunan |

Skor minimum bergerak dari 0,0000 pada `alpha = 0.0` menjadi 0,4859 pada
`alpha = 1.0`. Ini menunjukkan kedua ruang skor tidak komensurabel, dan menjadi
dasar analisis RQ4.

### 14.4 Catatan Nilai Seri

Perbandingan `alpha = 0.0` dengan tabel top-K metadata memberi hasil `False`
untuk urutan pada semua query yang diuji, tetapi himpunannya hampir selalu sama.
Penyebabnya nilai seri di batas rank 10.

Pada query 155, enam film memiliki skor metadata identik yang bersaing untuk tiga
slot terakhir. Tiga terpilih, tiga tidak, dan pemilihannya ditentukan oleh cara
`torch.topk` memecah seri. Untuk perbandingan himpunan ini bukan masalah, tetapi
untuk analisis posisi peringkat nilai seri harus diperhitungkan.

### 14.5 Waktu Eksekusi

Waktu 69 menit lebih lama dari perkiraan awal. Penyebabnya bukan komputasi,
melainkan sinkronisasi GPU ke CPU. Setiap blok memanggil `top_index.cpu()` tujuh
kali, sekali per nilai `alpha`, dan setiap panggilan memaksa GPU menunggu CPU
membangun DataFrame lalu menulis CSV.

### 14.6 Output

| File | Isi |
|---|---|
| `results/fusion/fused_top10_alpha_000.csv` | `alpha` 0.0, metadata murni |
| `results/fusion/fused_top10_alpha_020.csv` | `alpha` 0.2 |
| `results/fusion/fused_top10_alpha_040.csv` | `alpha` 0.4 |
| `results/fusion/fused_top10_alpha_050.csv` | `alpha` 0.5 |
| `results/fusion/fused_top10_alpha_060.csv` | `alpha` 0.6 |
| `results/fusion/fused_top10_alpha_080.csv` | `alpha` 0.8 |
| `results/fusion/fused_top10_alpha_100.csv` | `alpha` 1.0, semantik murni |
| `results/fusion/fusion_config.json` | Konfigurasi dan waktu eksekusi |

Total tujuh file sekitar 671 MB. Ketujuh CSV tidak masuk Git karena dapat
dibangun ulang, sedangkan `fusion_config.json` disimpan.

## 15. Phase 6 - Funnel MovieLens dan Candidate Pool

**Tanggal pencatatan:** 11 Desember 2026.

### 15.1 Tujuan

Tahap ini menjawab dua pertanyaan. Pertama, berapa banyak film katalog yang punya
padanan di MovieLens-32M. Kedua, dari yang punya padanan, berapa banyak yang
layak menjadi kandidat evaluasi.

MovieLens dipakai sebagai sumber ground truth karena berisi perilaku penonton,
sedangkan seluruh fitur sistem dibangun dari konten. Sifatnya independen
terhadap jalur semantik dan jalur metadata, sehingga tidak melingkar.

### 15.2 Ringkasan

| Item | Nilai |
|---|---|
| Dataset eksternal | MovieLens-32M, checksum terverifikasi |
| Katalog pemodelan | 386.886 |
| Irisan mentah | 85.096 baris, 85.061 film unik (22,00 persen) |
| Candidate pool | 31.342 baris, 31.326 film unik (8,10 persen) |
| Ambang rating per film | minimal 10 |
| Batas waktu rilis | 2023-10-12 |

### 15.3 Funnel Lima Tahap

| Tahap | Film | Persen katalog | Persen tahap sebelumnya |
|---|---:|---:|---:|
| Katalog penuh | 386.886 | 100,00 | - |
| `links.csv` punya `tmdbId` | 87.461 | 22,61 | 22,61 |
| Irisan `tmdbId` dengan katalog | 85.096 | 22,00 | 97,30 |
| Tambah rilis sampai 2023-10-12 | 85.041 | 21,98 | 99,94 |
| Tambah minimal 1 rating | 81.977 | 21,19 | 96,40 |
| Tambah minimal 5 rating | 43.010 | 11,12 | 52,47 |
| Tambah minimal 10 rating | 31.342 | 8,10 | 72,87 |
| Tambah minimal 25 rating | 20.875 | 5,40 | 66,60 |

Tahap 3 hampir tidak membuang apa pun, karena katalog memang sudah dibatasi
tanggal pengumpulan. Tahap 4 adalah penyaring terbesar: hanya 37 persen film
yang punya padanan ternyata punya minimal 10 rating di MovieLens.

Ambang 10 dipilih sebagai kompromi. Ambang 5 memberi pool dua kali lebih besar
tetapi banyak film dengan riwayat rating sangat tipis, sehingga co-occurrence-nya
rapuh. Ambang 25 memangkas pool menjadi dua per tiga tanpa menambah kualitas
padanan secara proporsional.

### 15.4 Bias Popularitas dan Bahasa

Pool bukan sampel acak katalog. Ini harus dinyatakan sebelum metrik apa pun
dibaca.

| Kumpulan | n | Median `numVotes` IMDb | Median `vote_count` TMDB |
|---|---:|---:|---:|
| Katalog | 386.886 | 80 | 1 |
| Pool (minimal 10 rating) | 31.342 | 5.777 | 101 |

Median popularitas pool sekitar 72 kali median katalog.

| Bahasa | Katalog (persen) | Pool (persen) | Selisih poin |
|---|---:|---:|---:|
| `en` | 58,37 | 70,68 | +12,32 |
| `fr` | 5,39 | 5,76 | +0,37 |
| `es` | 4,39 | 1,98 | -2,41 |
| `de` | 3,24 | 1,83 | -1,40 |
| `ja` | 3,23 | 3,26 | +0,03 |
| `it` | 2,38 | 1,98 | -0,39 |
| `ru` | 1,88 | 2,27 | +0,40 |
| `pt` | 1,63 | 0,54 | -1,09 |
| `hi` | 1,53 | 1,71 | +0,19 |
| `zh` | 1,48 | 0,97 | -0,51 |
| `ko` | 0,83 | 1,36 | +0,53 |
| `lainnya` | 15,65 | 7,66 | -7,99 |

Konsekuensinya, evaluasi di dalam pool mengukur performa pada film yang dikenal
penonton, bukan pada seluruh katalog. Ini bukan cacat yang bisa diperbaiki,
karena MovieLens memang dibangun dari film yang ditonton orang.

### 15.5 Berapa Rekomendasi yang Bisa Dinilai

Sebelum perankingan ulang, diukur dulu berapa persen rekomendasi full-catalog
yang jatuh ke dalam pool. Tanpa angka ini, pembaca akan mengira seluruh 10 slot
selalu bisa dinilai.

| `alpha` | Total rekomendasi | Masuk pool | Persen masuk pool |
|---|---:|---:|---:|
| 0.0 | 3.868.860 | 295.272 | 7,63 |
| 0.2 | 3.868.860 | 257.560 | 6,66 |
| 0.4 | 3.868.860 | 300.503 | 7,77 |
| 0.5 | 3.868.860 | 323.709 | 8,37 |
| 0.6 | 3.868.860 | 345.815 | 8,94 |
| 0.8 | 3.868.860 | 368.503 | 9,52 |
| 1.0 | 3.868.860 | 312.958 | 8,09 |

Baseline acak adalah 8,10 persen, yaitu proporsi pool terhadap katalog. Artinya
rekomendasi full-catalog tidak lebih condong ke pool daripada pilihan acak.

Sebaran per query juga diukur:

| `alpha` | Rata-rata masuk pool | Query tanpa satu pun masuk pool (persen) |
|---|---:|---:|
| 0.0 | 0,763 | 70,11 |
| 0.2 | 0,666 | 73,01 |
| 0.4 | 0,777 | 68,70 |
| 0.5 | 0,837 | 65,63 |
| 0.6 | 0,894 | 61,70 |
| 0.8 | 0,952 | 53,25 |
| 1.0 | 0,809 | 52,73 |

Sebagian besar query tidak mendapat satu pun rekomendasi yang bisa dinilai.
Ini alasan perankingan ulang in-pool diperlukan, dan alasannya dibahas di
Bagian 17.

### 15.6 Output

| File | Isi |
|---|---|
| `results/evaluations/movielens_funnel_summary.csv` | Funnel lima tahap |
| `results/evaluations/movielens_pool_hit_distribution.csv` | Sebaran rekomendasi masuk pool |
| `results/evaluations/movielens_recommendation_overlap.csv` | Persen rekomendasi masuk pool |
| `results/evaluations/funnel_manifest.json` | Konfigurasi dan checksum |
| `results/evaluations/pool_movielens_min10.csv` | Candidate pool 31.326 film |

## 16. Phase 7 - Ground Truth `Rel_q` dan `|Q_eval|`

**Tanggal pencatatan:** 12 Desember 2026.

### 16.1 Ringkasan

| Item | Nilai |
|---|---|
| `DATA_CUTOFF` | 2023-10-12 |
| `POSITIVE_RATING_THRESHOLD` | 4,0 |
| Candidate pool | 31.326 |
| Definisi terpilih | cosine co-occurrence, `MIN_SHARED_USERS` = 3, `MAX_NEIGHBORS` = 20 |
| `Q_eval` | 27.244 (86,97 persen pool) |
| Median `\|Rel_q\|` di `Q_eval` | 20 |
| Pasangan unik tak berarah | 41.072.365 |

Dua konstruksi diuji. Bagian A memakai baseline top-N per user, yang memotong
rating. Bagian B memakai co-occurrence penuh, yang tidak memotong apa pun.
Seluruh angka Bagian A disimpan apa adanya sebagai pembanding, termasuk
kelemahannya.

### 16.2 Bagian A: Baseline Top-N per User

Untuk setiap user, diambil maksimal `USER_TOP_N = 20` film dengan rating
tertinggi, lalu semua pasangan di dalam daftar itu dicatat.

| Item | t = 1 | t = 3 | t = 5 |
|---|---:|---:|---:|
| `Q_eval` | 17.411 | 8.430 | 6.138 |
| Persen pool | 55,58 | 26,91 | 19,59 |
| Median `\|Rel_q\|` di `Q_eval` | 75 | 41,5 | 45 |
| Persentil 90 di `Q_eval` | 1.115 | 740 | 629 |
| `\|Rel_q\|` maksimum | 9.973 | 5.595 | 4.453 |
| Pasangan unik tak berarah | 3.271.352 | 998.527 | 643.918 |
| Median rating MovieLens di `Q_eval` | 221 | 1.056 | 1.788 |
| Median rating MovieLens yang gugur | 19 | 28 | 32 |

Dua kelemahan yang tercatat:

**Pertama, `USER_TOP_N = 20` membuang sebagian besar rating.** Dari 15.825.261
rating positif pada pool, hanya 3.710.196 yang dipakai, atau 23,44 persen.

**Kedua, nilai seri diputus berdasarkan urutan file.** `ratings.csv` tersusun
menurut `userId` lalu `movieId` naik, dan pengurutan stabil mempertahankan
urutan itu. Saat puluhan film bernilai 5,0, yang terpilih cenderung film dengan
`movieId` kecil, yaitu film lama. Ini bias sistematis, bukan tie-break netral.

Karena kedua alasan itu, baseline tidak dipakai sebagai definisi final.

### 16.3 Bagian B: Co-occurrence Penuh

Bagian B memakai seluruh rating positif tanpa memotong per user, lalu
menormalkan matriks co-occurrence menjadi tiga varian skor.

| Skenario | `Q_eval` | Persen pool | Median `\|Rel_q\|` | Median rating `Q_eval` | Median rating gugur |
|---|---:|---:|---:|---:|---:|
| baseline top-20 t=3 | 8.430 | 26,91 | 41,5 | 1.056,5 | 28 |
| cosine t=3 | 27.244 | 86,97 | 20 | 72 | 13 |
| ppmi t=3 | 27.244 | 86,97 | 20 | 72 | 13 |
| cosine t=5 | 23.454 | 74,87 | 20 | 107 | 14 |
| ppmi t=5 | 23.454 | 74,87 | 20 | 107 | 14 |
| damped t=5 | 23.454 | 74,87 | 20 | 107 | 14 |

Cosine dan PPMI memakai himpunan tetangga yang sama, sehingga `Q_eval` identik.
Yang berbeda hanya skala skornya.

### 16.4 Kenapa Cosine t = 3

**Cakupan evaluasi.** t = 3 memberi 27.244 query, atau 86,97 persen pool. Pada
t = 5 turun menjadi 23.454. Cakupan lebih luas berarti kesimpulan lebih sedikit
bergantung pada sekelompok kecil film populer.

**Kommensurabilitas skor.** PPMI menghasilkan skala log yang bisa jauh di atas
1, sedangkan cosine berada di rentang 0 sampai 1. Karena skor itu tidak dipakai
untuk fusion, dampaknya kecil, tetapi cosine lebih mudah dibaca dan dilaporkan.

**Bukan keputusan final.** Definisi ini dipilih karena paling layak secara
teknis dan harus disetujui pembimbing. Sensitivitas `MAX_NEIGHBORS` di Bagian 19
menguji seberapa besar pengaruh batas ini.

### 16.5 Sanity Check Kualitatif dan Random-Pair Control

Sepuluh tetangga teratas untuk empat film dibandingkan lintas sumber. Pola yang
dicari bukan sekadar "bagus", tetapi apakah baseline memunculkan film populer
saja sementara cosine memunculkan film yang benar-benar sekelompok.

Karena `Rel_q` dibangun murni dari rating dan tidak memakai genre, genre dapat
dipakai sebagai penguji independen:

| Pembanding | Median Jaccard genre | Rata-rata | Persen tanpa genre sama |
|---|---:|---:|---:|
| Tetangga peringkat 1 | 0,500 | 0,469 | 14,8 |
| Tetangga peringkat 20 | 0,333 | 0,339 | 25,6 |
| Film acak dari pool | 0,000 | 0,165 | 53,9 |

Gradasinya searah: tetangga peringkat 1 paling mirip, peringkat 20 di tengah,
film acak paling tidak mirip. Uji ini perlu tetapi tidak cukup, karena hanya
membuktikan kemiripan kategori, bukan kemiripan selera.

### 16.6 Output

| File | Isi |
|---|---|
| `results/evaluations/relq_cosine_t3.npz` | `query_index` dan `relq` untuk evaluasi |
| `results/evaluations/relq_qeval_summary.csv` | Ringkasan Bagian A |
| `results/evaluations/relq_comparison_summary.csv` | Perbandingan baseline, cosine, PPMI, damped |
| `results/evaluations/relq_comparison_manifest.json` | Konfigurasi Bagian B |
| `results/evaluations/relq_qualitative_check.csv` | Sepuluh tetangga teratas empat film |
| `results/evaluations/relq_random_pair_control.csv` | Random-pair control berbasis genre |
| `results/evaluations/relq_manifest.json` | Konfigurasi Bagian A |
| `results/evaluations/pool_cooccurrence.npz` | Matriks co-occurrence ringkas |
| `results/evaluations/pool_cooccurrence_full.npz` | Co-occurrence penuh, 178 MB, tidak masuk Git |

## 17. Phase 8 - Perankingan In-Pool

**Tanggal pencatatan:** 13 Desember 2026.

### 17.1 Ringkasan

| Item | Nilai |
|---|---|
| Candidate pool | 31.326 |
| Query evaluasi | 27.244 |
| `TOP_K` | 10 |
| `BLOCK_SIZE` | 128 |
| Nilai `alpha` | 7 |
| Baris per `alpha` | 272.440 |
| Normalisasi | Min-max di dalam pool |
| Pengecualian diri | `NaN` sebelum normalisasi, `-inf` sesudahnya |
| Self recommendation | 0 |

### 17.2 Kenapa Dihitung Ulang, Bukan Disaring

Tabel fusion di Bagian 14 dinormalisasi terhadap 386.886 kandidat. Kalau hasil
itu disaring ke pool, yang tersisa hanya 6,66 sampai 9,52 persen per `alpha`,
dan skornya masih membawa skala normalisasi katalog penuh.

Dua masalah muncul. Pertama, banyak query tidak menyisakan 10 slot sehingga
daftar tidak lengkap. Kedua, skor antar query tidak komparabel setelah disaring,
karena batas min-max-nya berbeda.

Karena itu perankingan dihitung ulang terhadap 31.326 kandidat. Konsekuensinya
skornya berbeda dari tabel fusion full-catalog, dan keduanya tidak boleh
dicampur dalam satu tabel.

### 17.3 Verifikasi

| Pemeriksaan | Hasil |
|---|---|
| Baris per `alpha` | 272.440 |
| Film query per `alpha` | 27.244 |
| Self recommendation | 0 |
| Skor minimum | 0,288675 pada `alpha` 0.0, 0,549490 pada `alpha` 1.0 |
| Skor maksimum | 1,0 di semua `alpha` |
| Cakupan pool | 90,57 sampai 93,35 persen |
| Irisan top-10 `alpha` 0.0 dan 1.0 | 0,39 dari 10, median 0 |

`alpha` 1.0 diverifikasi identik dengan peringkat semantik murni, dan `alpha` 0.0
identik dengan metadata murni, untuk tiga film uji. Artinya normalisasi dan
fusion tidak merusak batas.

Irisan 0,39 dari 10 adalah bukti bahwa kedua jalur merekomendasikan film yang
hampir sepenuhnya berbeda. Kalau irisannya besar, uji `alpha` tidak akan
bermakna.

### 17.4 Output

| File | Isi |
|---|---|
| `results/inpool/fused_inpool_top10_alpha_000.csv` | `alpha` 0.0, metadata murni |
| `results/inpool/fused_inpool_top10_alpha_020.csv` | `alpha` 0.2 |
| `results/inpool/fused_inpool_top10_alpha_040.csv` | `alpha` 0.4 |
| `results/inpool/fused_inpool_top10_alpha_050.csv` | `alpha` 0.5 |
| `results/inpool/fused_inpool_top10_alpha_060.csv` | `alpha` 0.6 |
| `results/inpool/fused_inpool_top10_alpha_080.csv` | `alpha` 0.8 |
| `results/inpool/fused_inpool_top10_alpha_100.csv` | `alpha` 1.0, semantik murni |
| `results/inpool/inpool_manifest.json` | Konfigurasi |

Tujuh CSV sekitar 46 MB dan tidak masuk Git karena dapat dibangun ulang.

## 18. Phase 9 - Metrik, Uji Statistik, dan Stratifikasi Era

**Tanggal pencatatan:** 14 Desember 2026.

### 18.1 Protokol

| Item | Nilai |
|---|---|
| Pustaka | `ir_measures` 0.4.3 |
| Metrik | `P@10`, `R@10`, `nDCG@10`, `AP@10` |
| Relevansi | Biner, hanya anggota `Rel_q` |
| Query | 27.244 |
| ID query dan dokumen | String, karena `pytrec_eval` menuntut tipe itu |

### 18.2 Hasil Metrik

| `alpha` | `P@10` | `R@10` | `nDCG@10` | `AP@10` |
|---|---:|---:|---:|---:|
| 0.0 | 0,1006 | 0,0507 | 0,1233 | 0,0345 |
| 0.2 | 0,1088 | 0,0549 | 0,1327 | 0,0373 |
| 0.4 | **0,1103** | **0,0557** | **0,1347** | **0,0375** |
| 0.5 | 0,1056 | 0,0533 | 0,1295 | 0,0357 |
| 0.6 | 0,0959 | 0,0485 | 0,1184 | 0,0321 |
| 0.8 | 0,0671 | 0,0341 | 0,0835 | 0,0217 |
| 1.0 | 0,0418 | 0,0213 | 0,0519 | 0,0129 |

Keempat metrik memberi urutan puncak yang sama, yaitu `alpha` 0.4. `R@10`
hampir tepat setengah `P@10` karena median `|Rel_q|` adalah 20, sehingga kedua
metrik tidak independen.

### 18.3 Diagnostik Bias Era

Sebelum metrik dipercaya, diukur dulu seberapa dekat rekomendasi dengan tahun
query. Median selisih tahun dihitung per query, lalu diambil mediannya antar
query.

| Skenario | Median selisih tahun | Rata-rata | Persen query dengan median sampai 5 tahun | Sampai 10 tahun |
|---|---:|---:|---:|---:|
| `Rel_q` (kunci jawaban) | 4,0 | 7,3 | 57,8 | 78,8 |
| Film acak | 15,5 | 20,7 | 3,3 | 25,1 |
| `alpha` 0.0 | 3,0 | 3,9 | 84,7 | 97,2 |
| `alpha` 0.2 | 3,0 | 4,0 | 83,6 | 96,7 |
| `alpha` 0.4 | 3,5 | 4,5 | 79,2 | 94,6 |
| `alpha` 0.5 | 3,5 | 5,3 | 73,5 | 91,6 |
| `alpha` 0.6 | 4,0 | 6,7 | 63,6 | 85,7 |
| `alpha` 0.8 | 7,5 | 11,6 | 32,8 | 64,0 |
| `alpha` 1.0 | 12,5 | 16,5 | 11,0 | 39,3 |

Kunci jawaban jelas bias era: 4,0 tahun berbanding 15,5 tahun untuk film acak.
Jalur metadata bahkan lebih rapat daripada kunci jawabannya, yaitu 3,0 tahun.
Jalur semantik murni justru paling longgar, 12,5 tahun, hampir mendekati acak.

Ini temuan penting untuk interpretasi: keunggulan `alpha` rendah sebagian
berasal dari kebetulan cocok dengan bias yang sudah ada di kunci jawaban.

### 18.4 Stratifikasi Era

Agar bias era tidak hanya dinyatakan sebagai kecurigaan, `Rel_q` dipecah menjadi
dua himpunan per query: tetangga dengan selisih tahun 5 atau kurang (same-era),
dan lebih dari 5 (cross-era). nDCG@10 lalu dihitung terpisah.

| `alpha` | nDCG same-era | nDCG cross-era | Rasio |
|---|---:|---:|---:|
| 0.0 | 0,1140 | 0,0369 | 3,09 |
| 0.2 | 0,1219 | 0,0404 | 3,02 |
| 0.4 | 0,1219 | 0,0428 | 2,85 |
| 0.5 | 0,1159 | 0,0428 | 2,71 |
| 0.6 | 0,1043 | 0,0410 | 2,54 |
| 0.8 | 0,0689 | 0,0340 | 2,03 |
| 1.0 | 0,0384 | 0,0261 | 1,47 |

Nilai absolut kedua strata tidak boleh dibandingkan langsung, karena himpunan
relevannya berbeda dan ukurannya berbeda. Yang dibandingkan adalah urutan
`alpha` di dalam satu strata, dan rasionya.

Urutan `alpha` tidak berbalik di kedua strata. Rasio menurun dari 3,09 menjadi
1,47, yang berarti jalur semantik lebih merata lintas era.

### 18.5 Uji Signifikansi Stratifikasi Era

Nilai titik saja tidak cukup untuk mengklaim sebuah `alpha` unggul di dalam
strata. Karena itu nDCG@10 dihitung per query untuk masing-masing strata, lalu
diuji dengan Wilcoxon.

Sebuah query bisa punya tetangga sezaman dan tetangga lintas era sekaligus,
sehingga jumlah query kedua strata tidak boleh dijumlahkan.

| Kelompok | Jumlah query | Persen |
|---|---:|---:|
| Hanya same-era | 2.437 | 8,9 |
| Hanya cross-era | 569 | 2,1 |
| Keduanya | 24.238 | 89,0 |
| Tidak keduanya | 0 | 0,0 |

| Strata | Pasangan | n | Effect size | p |
|---|---|---:|---:|---:|
| same | 0.4 vs 0.0 | 26.675 | +0,175 | 1,76e-56 |
| same | 0.4 vs 0.2 | 26.675 | -0,007 | 5,33e-01 |
| same | 0.4 vs 0.5 | 26.675 | +0,302 | 3,02e-125 |
| same | 0.4 vs 1.0 | 26.675 | +0,886 | di bawah 1e-300 |
| cross | 0.4 vs 0.0 | 24.807 | +0,329 | 2,21e-75 |
| cross | 0.4 vs 0.2 | 24.807 | +0,208 | 1,71e-26 |
| cross | 0.4 vs 0.5 | 24.807 | +0,005 | 8,17e-01 |
| cross | 0.4 vs 1.0 | 24.807 | +0,452 | 3,44e-176 |

Tiga hal yang terbaca:

**Keunggulan hybrid atas metadata murni lebih besar di cross-era**, 0,329,
dibanding same-era, 0,175. Artinya kekuatan metadata terletak pada film sezaman,
sedangkan nilai tambah semantik paling terasa lintas era.

**`alpha` 0.4 dan 0.2 tidak dapat dibedakan di same-era**, dengan effect size
-0,007 dan p 0,53.

**`alpha` 0.4 dan 0.5 tidak dapat dibedakan di cross-era**, dengan effect size
0,005 dan p 0,82.

### 18.6 Uji Statistik pada Seluruh Query

| Item | Nilai |
|---|---|
| Friedman statistic | 18.931,97 |
| Friedman p-value | 0,0 |
| Critical difference Nemenyi | 0,0546 |
| `q_alpha` untuk k = 7 | 2,949 |
| Pasangan setara | `0.0` dengan `0.6` (p = 1,000), `0.2` dengan `0.5` (p = 0,925) |

| `alpha` | Rata-rata nDCG | Average rank |
|---|---:|---:|
| 0.4 | 0,1347 | 3,546 |
| 0.2 | 0,1327 | 3,628 |
| 0.5 | 0,1295 | 3,649 |
| 0.6 | 0,1184 | 3,887 |
| 0.0 | 0,1233 | 3,890 |
| 0.8 | 0,0835 | 4,455 |
| 1.0 | 0,0519 | 4,945 |

| Pasangan | Selisih rata-rata | Persen seri | Alpha pertama menang (persen query berselisih) | Effect size | p |
|---|---:|---:|---:|---:|---:|
| 0.4 vs 0.2 | +0,0019 | 59,8 | 52,2 | +0,059 | 7,51e-08 |
| 0.4 vs 0.0 | +0,0113 | 54,5 | 59,2 | +0,244 | 1,38e-122 |
| 0.4 vs 0.5 | +0,0052 | 64,2 | 59,1 | +0,245 | 3,76e-97 |
| 0.4 vs 0.6 | +0,0163 | 57,0 | 64,8 | +0,404 | di bawah 1e-300 |
| 0.4 vs 1.0 | +0,0827 | 49,7 | 85,5 | +0,825 | di bawah 1e-300 |
| 0.0 vs 0.6 | +0,0049 | 50,1 | 51,9 | +0,064 | 8,78e-11 |
| 0.0 vs 1.0 | +0,0714 | 50,5 | 77,9 | +0,683 | di bawah 1e-300 |
| 0.0 vs 0.2 | -0,0094 | 63,7 | 34,7 | -0,395 | 1,13e-253 |

Dengan 27.244 query, hampir semua perbedaan menjadi signifikan, sekecil apa pun.
Karena itu effect size yang dipakai untuk memutuskan perbedaan mana yang layak
dibahas.

Perbedaan yang dapat diabaikan hanya `0.4` lawan `0.2`, dengan effect size 0,059.
Perbedaan besar hanya `0.4` lawan `1.0`, dengan effect size 0,825. Rentang 0.2
sampai 0.5 dianggap setara secara praktis.

Perlu dicatat satu keanehan yang konsisten: urutan average rank menempatkan
`0.6` sedikit di atas `0.0`, padahal rata-rata nDCG `0.0` lebih tinggi. Average
rank menghitung frekuensi menang per query, sedangkan rata-rata menghitung
besarnya kemenangan. Konfigurasi yang menang tipis di banyak query bisa kalah
dari yang menang besar di sedikit query.

### 18.7 Grafik

Enam grafik dihasilkan dari artefak yang sama.

| Grafik | Isi | File |
|---|---|---|
| 1 | Kurva empat metrik terhadap `alpha` | `metric_curve_alpha.png` |
| 2 | Profil selisih tahun per `alpha` | `temporal_profile_alpha.png` |
| 3 | Stratifikasi same-era dan cross-era | `stratified_era_alpha.png` |
| 4 | Effect size per pasangan | `effect_size_wilcoxon.png` |
| 5 | Diagram critical difference | `critical_difference_ndcg.png` |
| 6 | Persentase query tanpa hasil | `zero_share_alpha.png` |

Semua tersimpan di `results/figures/`.

### 18.8 Output

| File | Isi |
|---|---|
| `results/evaluations/metric_summary.csv` | Empat metrik untuk tujuh `alpha` |
| `results/evaluations/metric_manifest_A.json` | Konfigurasi dan hasil metrik |
| `results/evaluations/per_query_ndcg.npz` | nDCG@10 per query, bahan uji statistik |
| `results/evaluations/stat_ranks.csv` | Rata-rata nDCG dan average rank |
| `results/evaluations/stat_nemenyi.csv` | Matriks p Nemenyi |
| `results/evaluations/stat_wilcoxon.csv` | Pasangan, effect size, persen seri |
| `results/evaluations/stat_manifest.json` | Konfigurasi dan hasil uji |
| `results/evaluations/temporal_bias_profile.csv` | Profil selisih tahun per skenario |
| `results/evaluations/temporal_bias_manifest.json` | Konfigurasi profil tahun |
| `results/evaluations/metric_stratified_era.csv` | nDCG same-era dan cross-era |
| `results/evaluations/metric_stratified_era_tests.csv` | Uji Wilcoxon per strata |
| `results/figures/*.png` | Enam grafik |

## 19. Phase 10 - Sensitivitas `MAX_NEIGHBORS`

**Tanggal pencatatan:** 14 Desember 2026.

### 19.1 Konfigurasi

| Item | Nilai |
|---|---|
| `MAX_NEIGHBORS` | 50, dibandingkan dengan 20 |
| `MIN_SHARED_USERS` | 3, sama |
| `Q_eval` | 27.244, sama |
| Perankingan | Tidak dihitung ulang |

Peringkat in-pool tidak berubah, karena dibangun dari embedding dan metadata,
bukan dari `Rel_q`. Yang berubah hanya kunci jawabannya.

### 19.2 Dampak pada `Rel_q`

| Item | K = 20 | K = 50 |
|---|---:|---:|
| Median `\|Rel_q\|` | 20 | 50 |
| Query dengan tetangga penuh | - | 90,9 persen |
| Query dengan lebih dari 20 tetangga | - | 95,1 persen |
| Median selisih tahun `Rel_q` | 4,0 | 5,0 |

Batas 20 ternyata memotong hampir semua query, sehingga uji ini bukan
formalitas.

### 19.3 Hasil Metrik K = 50

| `alpha` | `P@10` | `R@10` | `nDCG@10` | `AP@10` |
|---|---:|---:|---:|---:|
| 0.0 | 0,1328 | 0,0273 | 0,1572 | 0,0185 |
| 0.2 | 0,1437 | 0,0296 | 0,1690 | 0,0200 |
| 0.4 | **0,1458** | **0,0301** | **0,1716** | **0,0202** |
| 0.5 | 0,1395 | 0,0288 | 0,1649 | 0,0191 |
| 0.6 | 0,1265 | 0,0261 | 0,1506 | 0,0171 |
| 0.8 | 0,0887 | 0,0185 | 0,1065 | 0,0115 |
| 1.0 | 0,0561 | 0,0118 | 0,0673 | 0,0069 |

`P@10` dan `nDCG@10` naik, sedangkan `R@10` dan `AP@10` turun. Arah yang
berlawanan ini bukan kemunduran sistem, melainkan konsekuensi soal yang berubah:
penyebut recall naik dari sekitar 20 ke sekitar 50, dan presisi dihitung terhadap
himpunan relevan yang lebih besar.

### 19.4 Ketahanan Kesimpulan

| `alpha` | nDCG K = 20 | nDCG K = 50 | Rasio |
|---|---:|---:|---:|
| 0.0 | 0,1233 | 0,1572 | 1,275 |
| 0.2 | 0,1327 | 0,1690 | 1,274 |
| 0.4 | 0,1347 | 0,1716 | 1,274 |
| 0.5 | 0,1295 | 0,1649 | 1,273 |
| 0.6 | 0,1184 | 0,1506 | 1,272 |
| 0.8 | 0,0835 | 0,1065 | 1,275 |
| 1.0 | 0,0519 | 0,0673 | 1,297 |

Rata-rata rasio 1,277 dengan simpangan baku 0,009. Kurva terangkat seragam,
bukan berubah bentuk. Artinya batas tetangga menggeser level nilai, tidak
menggeser titik optimum.

| Item | K = 20 | K = 50 |
|---|---:|---:|
| Friedman statistic | 18.931,97 | 20.903,60 |
| Urutan `alpha` | 0.4, 0.2, 0.5, 0.6, 0.0, 0.8, 1.0 | sama |
| Pasangan setara | `0.0` dengan `0.6`, `0.2` dengan `0.5` | sama |
| Effect size `0.4` vs `1.0` | +0,825 | +0,809 |
| Effect size `0.4` vs `0.2` | +0,059 | +0,063 |
| Query nol di semua `alpha` | 40,8 persen | 30,8 persen |

Seluruh effect size bergeser kurang dari 0,02 dan tidak ada yang berpindah kelas.
Persen kemenangan `0.4` atas `0.2` di antara query berselisih tetap 52,2 persen
di kedua setup.

Satu detail yang perlu dicatat: `alpha` 1.0 mendapat lift terbesar, 1,297.
Artinya kunci jawaban yang diperluas sedikit lebih ramah kepada jalur semantik
murni, tetapi `alpha` 0.4 tetap menang 2,55 kali. Kesimpulan bertahan bahkan
terhadap kunci jawaban yang sedikit bias ke arah konfigurasi yang kalah.

### 19.5 Batasan Uji Ini

- Stratifikasi era belum diulang pada K = 50, sehingga temuan rasio 3,09 sampai
  1,47 belum diverifikasi ulang.
- Uji ini membandingkan dua nilai, bukan memilih nilai yang benar. Tidak ada
  validasi eksternal yang menyatakan 20 atau 50 lebih tepat.
- Median selisih tahun `Rel_q` naik dari 4,0 ke 5,0, tetapi sebagian kenaikan itu
  mekanis: median dari himpunan 50 tetangga otomatis lebih lebar daripada median
  dari 20 tetangga.

### 19.6 Output

| File | Isi |
|---|---|
| `results/evaluations/relq_cosine_t3_k50.npz` | `Rel_q` dengan 50 tetangga |
| `results/evaluations/metric_summary_k50.csv` | Metrik pada K = 50 |
| `results/evaluations/metric_comparison_k20_k50.csv` | Perbandingan dua setup |
| `results/evaluations/per_query_ndcg_k50.npz` | nDCG@10 per query pada K = 50 |
| `results/evaluations/stat_ranks_k50.csv` | Average rank pada K = 50 |
| `results/evaluations/stat_nemenyi_k50.csv` | Matriks p Nemenyi pada K = 50 |
| `results/evaluations/stat_wilcoxon_k50.csv` | Effect size pada K = 50 |
| `results/evaluations/sensitivity_k50_manifest.json` | Konfigurasi dan hasil |
| `results/figures/sensitivity_k50.png` | Kurva dan effect size dua setup |

## 20. Phase 11 - Sensitivitas Jendela Waktu `Rel_q`

**Tanggal pencatatan:** 16 Desember 2026.

### 20.1 Konfigurasi

| Item | Nilai |
|---|---|
| `WINDOW_START` | 2015-01-01 (UTC) |
| `POSITIVE_THRESHOLD` | 4,0 |
| `MIN_SHARED_USERS` | 3 |
| `MAX_NEIGHBORS` | 20 |
| `BLOCK` | 500 |
| Candidate pool | 31.326, tetap |
| Perankingan in-pool | Tidak dihitung ulang, tetap |

Peringkat in-pool tidak dihitung ulang karena dibangun dari embedding dan
metadata, bukan dari `Rel_q`. Yang berubah hanya kunci jawabannya.

### 20.2 Dampak pada `Rel_q`

| Item | Nilai |
|---|---:|
| Rating dibaca | 32.000.204 |
| Rating sejak 2015 | 12.902.312 |
| Rating positif pada pool | 6.295.045 |
| User terlibat | 72.380 |
| Film tanpa rating jendela | 1.695 |
| Pasangan unik | 24.314.047 |
| `Q_eval` | 24.684 |
| Persen pool | 78,8 |
| Median `\|Rel_q\|` | 20 |
| Median selisih tahun `Rel_q` | 5,5 |

### 20.3 Hasil Metrik

| `alpha` | `P@10` | `R@10` | `nDCG@10` | `AP@10` |
|---|---:|---:|---:|---:|
| 0.0 | 0,1036 | 0,0529 | 0,1272 | 0,0366 |
| 0.2 | 0,1120 | 0,0571 | 0,1368 | 0,0396 |
| 0.4 | **0,1137** | **0,0580** | **0,1391** | **0,0400** |
| 0.5 | 0,1092 | 0,0557 | 0,1341 | 0,0381 |
| 0.6 | 0,0996 | 0,0508 | 0,1230 | 0,0343 |
| 0.8 | 0,0707 | 0,0362 | 0,0879 | 0,0235 |
| 1.0 | 0,0449 | 0,0230 | 0,0556 | 0,0142 |

### 20.4 Efek Komposisi

nDCG agregat naik sekitar 0,004 di semua `alpha` dibanding baseline. Kenaikan
ini bukan perbaikan sistem. Sebanyak 2.560 query keluar dari `Q_eval`; query
tersebut adalah query yang sulit, dengan rata-rata nDCG sekitar 0,04. Pada
24.684 query yang sama, nDCG `alpha` 0.4 justru turun dari 0,1442 menjadi
0,1391, dengan effect size rank-biserial 0,139 yang tergolong kecil.

Karena itu nilai agregat tidak boleh dibandingkan langsung lintas konstruksi
tanpa memeriksa query yang hilang.

### 20.5 Ketahanan Kesimpulan

| `alpha` | Rata-rata nDCG | Average rank |
|---|---:|---:|
| 0.4 | 0,1391 | 3,562 |
| 0.2 | 0,1368 | 3,653 |
| 0.5 | 0,1341 | 3,656 |
| 0.6 | 0,1230 | 3,889 |
| 0.0 | 0,1272 | 3,913 |
| 0.8 | 0,0879 | 4,422 |
| 1.0 | 0,0556 | 4,905 |

Friedman statistic 16.006,9 dengan p 0,000. Urutan `alpha` tidak berubah dan
`alpha` 0.4 tetap tertinggi.

| Pasangan | Persen seri | Menang (persen tidak seri) | Rank-biserial | p |
|---|---:|---:|---:|---:|
| 0.4 vs 0.0 | 56,2 | 60,0 | +0,263 | 8,56e-124 |
| 0.4 vs 0.2 | 61,1 | 52,7 | +0,073 | 5,04e-10 |
| 0.4 vs 0.5 | 65,2 | 59,1 | +0,237 | 1,36e-80 |
| 0.4 vs 1.0 | 50,7 | 84,3 | +0,814 | di bawah 1e-300 |

Effect size `0.4` lawan `0.0` bergerak dari 0,244 ke 0,263, dan `0.4` lawan
`1.0` dari 0,825 ke 0,814. Keduanya tetap di kelas yang sama. Perbedaan `0.4`
lawan `0.2` bergerak dari 0,059 ke 0,073, masih di bawah 0,1, sehingga rentang
0.2 sampai 0.5 tetap setara secara praktis.

Median selisih tahun `Rel_q` naik dari 4,0 menjadi 5,5. Median `|Rel_q|` tetap
20, jadi pelebaran ini bukan artefak ukuran himpunan.

### 20.6 Batasan Uji Ini

- Stratifikasi era belum diulang pada jendela ini.
- Nilai agregat tidak boleh dibandingkan langsung dengan baseline karena efek
  komposisi.
- Uji ini membandingkan dua konstruksi, bukan memilih konstruksi yang benar.

### 20.7 Output

| File | Isi |
|---|---|
| `results/evaluations/relq_cosine_t3_w2015.npz` | `Rel_q` untuk jendela 2015 ke atas |
| `results/evaluations/metric_summary_w2015.csv` | Metrik empat metrik untuk tujuh `alpha` |
| `results/evaluations/stat_wilcoxon_w2015.csv` | Effect size pasangan terhadap `alpha` 0.4 |
| `results/evaluations/sensitivity_window_manifest.json` | Konfigurasi dan hasil |

## 21. Phase 12 - Ablasi Token `decade_*`

**Tanggal pencatatan:** 16 Desember 2026.

### 21.1 Konfigurasi

| Item | Nilai |
|---|---|
| Token dihapus | 16 token `decade_*`, `decade_1870` sampai `decade_2020` |
| Kolom metadata sebelum | 709.132 |
| Kolom metadata sesudah | 709.116 |
| Nilai bukan nol sebelum | 3.598.847 |
| Nilai bukan nol sesudah | 3.225.339 |
| Candidate pool | 31.326 |
| Query evaluasi | 27.244, sama |
| `Rel_q` | `relq_cosine_t3.npz`, tidak berubah |
| Perankingan | In-pool dihitung ulang tanpa kolom `decade_*` |
| Normalisasi | Min-max di dalam pool |
| `TOP_K` | 10 |
| `BLOCK_SIZE` | 128 |
| Batas era | 5 tahun |

`Rel_q` dibangun dari rating MovieLens, bukan dari fitur, jadi kunci jawaban
dan query tidak berubah. Yang perlu diulang hanya perankingan di dalam pool.

### 21.2 Verifikasi

| Pemeriksaan | Hasil |
|---|---|
| Baris per `alpha` | 272.440 |
| Film query per `alpha` | 27.244 |
| Self recommendation | 0 |
| Skor minimum | 0,0000 pada `alpha` 0.0, 0,549490 pada `alpha` 1.0 |
| Skor maksimum | 1,0 di semua `alpha` |
| `alpha` 1.0 identik dengan baseline | Selisih absolut maksimum 0,0 |

`alpha` 1.0 adalah semantik murni dan jalur semantik tidak diubah. Karena itu
nDCG `alpha` 1.0 harus identik dengan baseline, 0,0519. Kontrol ini lolos.

### 21.3 Hasil Metrik

| `alpha` | `nDCG@10` base | `nDCG@10` ablasi | Delta | `P@10` base → ablasi | `R@10` base → ablasi | `AP@10` base → ablasi |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 0,1233 | 0,1142 | -0,0091 | 0,1006 → 0,0926 | 0,0507 → 0,0468 | 0,0345 → 0,0324 |
| 0.2 | 0,1327 | 0,1206 | -0,0121 | 0,1088 → 0,0981 | 0,0549 → 0,0496 | 0,0373 → 0,0343 |
| 0.4 | 0,1347 | 0,1213 | -0,0134 | 0,1103 → 0,0981 | 0,0557 → 0,0496 | 0,0375 → 0,0342 |
| 0.5 | 0,1295 | 0,1167 | -0,0128 | 0,1056 → 0,0940 | 0,0533 → 0,0475 | 0,0357 → 0,0325 |
| 0.6 | 0,1184 | 0,1072 | -0,0111 | 0,0959 → 0,0862 | 0,0485 → 0,0436 | 0,0321 → 0,0294 |
| 0.8 | 0,0835 | 0,0786 | -0,0049 | 0,0671 → 0,0629 | 0,0341 → 0,0319 | 0,0217 → 0,0206 |
| 1.0 | 0,0519 | 0,0519 | 0,0000 | 0,0418 → 0,0418 | 0,0213 → 0,0213 | 0,0129 → 0,0129 |

Keempat metrik turun di semua `alpha` yang memakai metadata dan tetap identik
di `alpha` 1.0.

### 21.4 Uji Statistik dan Urutan

| `alpha` | Rata-rata nDCG | Average rank |
|---|---:|---:|
| 0.4 | 0,1213 | 3,641 |
| 0.2 | 0,1206 | 3,695 |
| 0.5 | 0,1167 | 3,732 |
| 0.0 | 0,1142 | 3,890 |
| 0.6 | 0,1072 | 3,923 |
| 0.8 | 0,0786 | 4,355 |
| 1.0 | 0,0519 | 4,764 |

Friedman statistic 13.746,2 dengan p 0,000. Tiga teratas tetap 0.4, 0.2, 0.5.

| Pasangan | Persen seri | Menang (persen tidak seri) | Rank-biserial | p |
|---|---:|---:|---:|---:|
| 0.4 vs 0.2 | 66,2 | 51,3 | +0,029 | 1,70e-02 |
| 0.4 vs 0.0 | 61,5 | 57,9 | +0,197 | 4,47e-68 |
| 0.4 vs 0.5 | 70,3 | 59,5 | +0,254 | 8,31e-87 |
| 0.4 vs 0.6 | 63,2 | 64,5 | +0,394 | 4,17e-256 |
| 0.4 vs 0.8 | 56,8 | 73,5 | +0,617 | di bawah 1e-300 |
| 0.4 vs 1.0 | 54,6 | 81,3 | +0,766 | di bawah 1e-300 |

| `alpha` | Rata-rata base | Rata-rata ablasi | Delta | Rank-biserial |
|---|---:|---:|---:|---:|
| 0.0 | 0,1233 | 0,1142 | -0,0091 | -0,300 |
| 0.2 | 0,1327 | 0,1206 | -0,0121 | -0,375 |
| 0.4 | 0,1347 | 0,1213 | -0,0134 | -0,404 |
| 0.5 | 0,1295 | 0,1167 | -0,0128 | -0,417 |
| 0.6 | 0,1184 | 0,1072 | -0,0111 | -0,426 |
| 0.8 | 0,0835 | 0,0786 | -0,0049 | -0,408 |
| 1.0 | 0,0519 | 0,0519 | 0,0000 | 0,000 |

Perbedaan `0.4` lawan `0.2` tetap dapat diabaikan (0,029). Keunggulan hybrid
atas metadata murni mengecil dari 0,244 ke 0,197, sedangkan keunggulan atas
semantik murni tetap besar, dari 0,825 ke 0,766. Keduanya tidak berpindah kelas.

### 21.5 Profil Tahun dan Stratifikasi Era

| Skenario | Median selisih tahun base | Median selisih tahun ablasi | Dalam 5 tahun base | Dalam 5 tahun ablasi |
|---|---:|---:|---:|---:|
| `alpha` 0.0 | 3,0 | 8,5 | 84,7 | 22,8 |
| `alpha` 0.2 | 3,0 | 8,5 | 83,6 | 22,9 |
| `alpha` 0.4 | 3,5 | 9,0 | 79,2 | 20,7 |
| `alpha` 0.5 | 3,5 | 9,5 | 73,5 | 18,9 |
| `alpha` 0.6 | 4,0 | 10,0 | 63,6 | 17,3 |
| `alpha` 0.8 | 7,5 | 11,0 | 32,8 | 13,5 |
| `alpha` 1.0 | 12,5 | 12,5 | 11,0 | 11,0 |

| `alpha` | nDCG same base | nDCG same ablasi | nDCG cross base | nDCG cross ablasi | Rasio base | Rasio ablasi |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 0,1140 | 0,0934 | 0,0369 | 0,0482 | 3,09 | 1,94 |
| 0.2 | 0,1219 | 0,0983 | 0,0404 | 0,0513 | 3,02 | 1,92 |
| 0.4 | 0,1219 | 0,0980 | 0,0428 | 0,0528 | 2,85 | 1,86 |
| 0.5 | 0,1159 | 0,0941 | 0,0428 | 0,0512 | 2,71 | 1,84 |
| 0.6 | 0,1043 | 0,0859 | 0,0410 | 0,0475 | 2,54 | 1,81 |
| 0.8 | 0,0689 | 0,0609 | 0,0340 | 0,0366 | 2,03 | 1,66 |
| 1.0 | 0,0384 | 0,0384 | 0,0261 | 0,0261 | 1,47 | 1,47 |

Dua pola terbaca. Pertama, token `decade_*` adalah sumber utama era-lock jalur
metadata: median selisih tahun `alpha` 0.0 bergerak dari 3,0 ke 8,5, dan rasio
same-era terhadap cross-era dari 3,09 ke 1,94. Kedua, penurunan nDCG agregat
berasal dari same-era, sementara cross-era justru naik di semua `alpha` yang
memakai metadata. Artinya token dekade menukar akurasi lintas era dengan
akurasi sezaman.

### 21.6 Batasan Uji Ini

- Uji dilakukan hanya dengan perankingan in-pool. Peringkat katalog penuh tidak
  dihitung ulang.
- Uji signifikansi per strata untuk perubahan same-era dan cross-era belum
  dilakukan; yang tersedia baru nilai titik.
- Ablasi ini belum digabung dengan `MAX_NEIGHBORS` 50 atau jendela waktu 2015+.
- Nilai absolut same-era dan cross-era tidak boleh dibandingkan langsung karena
  himpunan relevannya berbeda.

### 21.7 Output

| File | Isi |
|---|---|
| `results/evaluations/metric_summary_tanpa_dekade.csv` | Perbandingan metrik base dan ablasi |
| `results/evaluations/stat_wilcoxon_tanpa_dekade.csv` | Effect size pasangan terhadap `alpha` 0.4 |
| `results/evaluations/stat_ranks_tanpa_dekade.csv` | Average rank tanpa dekade |
| `results/evaluations/pergeseran_tanpa_dekade.csv` | Pergeseran nDCG dan rank-biserial per `alpha` |
| `results/evaluations/temporal_bias_tanpa_dekade.csv` | Profil selisih tahun tanpa dekade |
| `results/evaluations/metric_stratified_era_tanpa_dekade.csv` | nDCG same-era dan cross-era tanpa dekade |
| `results/evaluations/per_query_ndcg_tanpa_dekade.npz` | nDCG@10 per query tanpa dekade |
| `results/evaluations/ablasi_dekade_manifest.json` | Konfigurasi dan hasil |
| `results/inpool_tanpa_dekade/*.csv` | Tujuh tabel perankingan in-pool tanpa dekade |

## 22. Rencana Berikutnya

Yang sudah selesai dan tidak lagi masuk daftar: ground truth item-to-item,
metrik `Precision@K`, `Recall@K`, `nDCG@K`, dan `AP@K`, pemilihan `alpha`
terbaik, uji signifikansi statistik, stratifikasi era, sensitivitas
`MAX_NEIGHBORS`, sensitivitas jendela waktu `Rel_q`, serta ablasi token
`decade_*`.

Belum dieksekusi:

1. Gabungan uji jendela waktu dan ablasi dekade sebagai uji ketahanan terakhir.
2. Uji signifikansi per strata untuk hasil ablasi dekade.
3. Analisis distribusi skor dan titik netral efektif `alpha` (RQ4).
4. Metrik beyond-accuracy: catalog coverage sudah dihitung di Bagian 17, tetapi
   Gini, intra-list diversity, dan novelty belum.
5. Duplicate-slot rate, yaitu porsi slot rekomendasi yang berisi film dengan teks
   kembar.
6. Recommendation engine untuk query film tunggal. Seluruh logika fusion dan
   perankingan masih berada di dalam notebook, belum ada modul yang dapat
   dipanggil dari `src/`.
7. Keputusan pembimbing mengenai definisi final `Rel_q`, ambang candidate pool,
   status TMDB `/similar`, dan varian metrik yang dilaporkan.
8. Penulisan Bab III dan Bab IV.

Urutan yang disarankan: keputusan pembimbing didahulukan karena dapat mengubah
`Rel_q`, lalu uji ketahanan gabungan dan RQ4.
