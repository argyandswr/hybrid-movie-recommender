# Research Design - Hybrid Recommendation Pipeline

Dokumen ini menjelaskan desain penelitian dan keputusan teknis yang
diimplementasikan pada **Phase 1-5**. Isinya meliputi pipeline fitur teks
semantik berbasis SBERT, pipeline fitur metadata berbasis CountVectorizer, late
fusion dengan tujuh nilai `alpha`, dan verifikasi hasilnya untuk dataset
pemodelan 386.886 film.

Recommendation engine dan evaluasi formal dengan ground truth belum
diimplementasikan pada tahap ini.

## 1. Judul dan Tujuan Penelitian

**Judul kerja:** Hybrid Metadata Content-Based Movie Recommendation System.

**Tujuan utama:** menganalisis pengaruh penggabungan fitur teks semantik dan
fitur metadata kategorikal terhadap kualitas rekomendasi film item-to-item.

Penelitian membandingkan tiga kondisi:

1. text-only (`alpha = 1.0`),
2. metadata-only (`alpha = 0.0`),
3. hybrid dengan beberapa nilai `alpha`.

Ketiga kondisi sudah diimplementasikan. Kondisi text-only memakai `alpha = 1.0`,
metadata-only memakai `alpha = 0.0`, dan hybrid memakai lima nilai `alpha` di
antaranya. Ketiganya dibangun dari matriks fitur yang sudah diverifikasi memakai
urutan ID yang sama.

## 2. Pertanyaan Penelitian

1. Seberapa baik fitur teks semantik dari SBERT merepresentasikan kemiripan
   film?
2. Apakah penambahan fitur metadata meningkatkan kualitas rekomendasi
   dibanding text-only?
3. Nilai `alpha` mana yang memberikan performa terbaik berdasarkan proxy
   relevance yang didefinisikan?
4. Bagaimana karakteristik distribusi skor dari masing-masing pipeline, dan
   apakah distribusi tersebut memengaruhi interpretasi `alpha`?

## 3. Ruang Lingkup Tahap Ini

Sudah dikerjakan:

- audit dataset,
- deduplikasi ID,
- pembentukan `semantic_text`,
- audit panjang token,
- encoding SBERT baseline 396.254 film,
- filter bahasa dan filter metadata,
- encoding ulang dataset pemodelan 386.886 film,
- verifikasi artifact,
- sanity check similarity,
- tabel top-K seluruh film,
- audit teks kembar,
- pembentukan matriks metadata dengan CountVectorizer biner,
- tabel top-K jalur metadata,
- late fusion eksak untuk tujuh nilai `alpha`,
- verifikasi bentuk, konsistensi batas, dan pengecualian diri,
- dokumentasi teknis.

Belum dikerjakan:

- recommendation engine untuk query film tunggal,
- ground truth dan metrik evaluasi,
- pemilihan `alpha` terbaik berdasarkan metrik,
- analisis beyond-accuracy,
- eksperimen tujuh nilai `alpha` secara formal.

## 4. Dataset

Dataset mentah berisi 443.610 baris dan 29 kolom. Setelah deduplikasi
berdasarkan `id`, tersisa 429.755 film unik.

| Tahap | Baris | Keterangan |
|---|---:|---|
| Mentah | 443.610 | Dataset sumber |
| Master setelah deduplikasi | 429.755 | Satu record per `id` |
| Dataset eksperimen | 396.254 | Memiliki `semantic_text` tidak kosong |
| Final English-only | 388.241 | Lolos filter bahasa |
| Dataset pemodelan | 386.886 | Lolos filter metadata |

Fitur teks yang digunakan:

- `overview`
- `tagline`
- `keywords`

Fitur metadata yang digunakan pada dataset pemodelan:

- `genres`
- `directors`
- `writers`
- `cast`
- `production_countries`
- `release_date` sebagai dekade
- `runtime` sebagai bucket

Dataset pemodelan dibentuk dari 388.241 film dengan dua syarat:

1. minimal satu token inti dari `genres`, `directors`, `writers`, atau `cast`,
2. total token metadata minimal dua.

`CAST_LIMIT` disetel 3. Sebanyak 1.355 film dibuang: 1.053 tanpa token inti dan
302 dengan token kurang dari dua. Konfigurasi lengkap ada di
`results/final_dataset/config.json`.

Detail kolom dan statistik missing tersedia di `docs/dataset_dictionary.md`.

## 5. Arsitektur Sistem

### 5.1 Gambaran dua pipeline

```mermaid
flowchart TD
    A[Raw dataset] --> B[Deduplikasi berdasarkan id]
    B --> C[Master dataset]

    C --> D[overview + tagline + keywords]
    D --> E[Text preprocessing]
    E --> F[SBERT encoder]
    F --> G[Semantic embedding matrix]

    C --> H[genres + directors + writers + cast]
    H --> I[Role-aware metadata text]
    I --> J[CountVectorizer]
    J --> K[Sparse metadata matrix]

    G --> L[Cosine similarity text]
    K --> M[Cosine similarity metadata]
    L --> N[Late fusion alpha]
    M --> N
    N --> O[Top-K recommendation]
```

Seluruh komponen pada diagram di atas sudah diimplementasikan. Phase 3 berhenti
pada embedding dataset pemodelan, lalu menghasilkan tabel top-K dan audit teks
kembar sebagai output analisis. Phase 4 membangun matriks metadata. Phase 5
menggabungkan kedua jalur menjadi tujuh tabel top-K, satu per nilai `alpha`.

Tabel top-K dan audit duplicate bukan bagian dari matriks fitur yang dipakai
fusion. Fusion bekerja langsung pada `embeddings.npy` dan `metadata_matrix.npz`,
bukan pada tabel top-K.

### 5.2 Alur Pipeline Semantik

```mermaid
flowchart LR
    A[Master Parquet] --> B[build_semantic_text]
    B --> C[semantic_text.parquet]
    C --> D[Token audit]
    D --> E[SBERT encode]
    E --> F[embeddings.npy]
    E --> G[movie_ids.npy]
    E --> H[config.json]
    F --> I[Verification]
    G --> I
    H --> I
    I --> J[Similarity sanity check]
```

Alur di atas menggambarkan encoding dan verifikasi. Setelah itu, notebook
membangun tabel top-K dan audit teks kembar dari embedding yang sama.

## 6. Deduplikasi

### 6.1 Masalah

Data mentah memiliki 3.463 grup ID duplikat. Baris dalam satu grup tidak selalu
identik; kolom `cast` berbeda pada 3.414 grup. Karena itu, memilih baris pertama
secara arbitrer berisiko membuang informasi yang lebih lengkap.

### 6.2 Aturan yang dipakai

Untuk setiap `id`:

1. Hitung jumlah kolom relevan yang berisi nilai non-whitespace.
2. Pilih baris dengan skor tertinggi.
3. Jika seri, pilih total panjang teks terpanjang setelah whitespace
   dibersihkan.
4. Jika masih seri, pilih baris yang lebih awal.

Kolom relevan: `overview`, `tagline`, `keywords`, `genres`, `directors`,
`writers`, `cast`.

### 6.3 Konsekuensi

- Dataset menjadi 429.755 baris.
- Dibandingkan `keep="first"`, aturan ini memilih baris berbeda pada 2.294 film.
- Data `cast` yang tadinya kosong berhasil dipertahankan untuk 1.662 film.
- Aturan ini adalah **heuristic pemilihan record**, bukan penilaian kualitas
  film.

### 6.4 Alternatif yang tidak dipilih

- `keep="first"`: sederhana, tetapi membuang metadata yang lebih lengkap.
- Menggabungkan seluruh nilai `cast` dari semua duplikat: berisiko mencampur
  versi/rilis yang berbeda dan sulit dipertanggungjawabkan.
- Memilih berdasarkan rating: bukan tujuan penelitian dan dapat menimbulkan
  bias popularitas.

## 7. Pembentukan `semantic_text`

### 7.1 Format

```text
Overview: {overview}

Tagline: {tagline}

Keywords: {keywords}
```

Label dipertahankan agar encoder mengetahui asal informasi. Field kosong
dilewati, bukan menghasilkan label tanpa isi.

### 7.2 Aturan preprocessing

- `NaN` dan `None` diubah menjadi string kosong.
- Whitespace berlebih dirapikan.
- Punctuation dipertahankan.
- Stopwords tidak dibuang.
- Negasi seperti "not" dipertahankan.
- Teks tidak di-lowercase.
- Tidak ada stemming atau lemmatization.
- `keywords` dibiarkan sebagai teks comma-separated; belum dipecah menjadi
  token terpisah.

### 7.3 Placeholder

Audit menemukan empat tagline yang nilainya persis `none`, `n/a`, atau `-`.
Nilai tersebut diperlakukan sebagai kosong.

Asumsi ini eksplisit dan hanya berlaku untuk kecocokan persis
(case-insensitive), bukan untuk kalimat yang mengandung kata tersebut.

### 7.4 Film tanpa teks

Jika ketiga field kosong:

- `semantic_text` bernilai `""`,
- film tetap berada di master dataset,
- film tidak diikutkan dalam encoding SBERT.

Alasannya: encoding string kosong akan menghasilkan vektor dari token khusus,
bukan representasi konten yang bermakna.

## 8. Model SBERT

Model aktif untuk dataset pemodelan adalah MPNet. Model sebelumnya,
`multi-qa-distilbert-cos-v1`, hanya dipakai pada baseline 396.254 film yang
sekarang diarsipkan.

### 8.1 Model aktif

| Spesifikasi | Nilai |
|---|---|
| Checkpoint | `sentence-transformers/all-mpnet-base-v2` |
| Arsitektur | SBERT |
| Backbone | MPNet |
| Jumlah layer | 12 |
| Hidden size | 768 |
| Attention heads | 12 |
| Dimensi embedding | 768 |
| Pooling | Mean pooling |
| Normalisasi output | Ya, L2 |
| `max_seq_length` | 384 token |
| Bahasa pada model card | Inggris |
| Fine-tuning | Tidak dilakukan |

Model digunakan sebagai **feature extractor pretrained**. Bobot tidak diubah.
Tidak ada loss, optimizer, atau backpropagation pada pipeline ini.

### 8.2 Alasan penggantian model

Model awal dirancang untuk pertanyaan dan jawaban pendek, sehingga panjang teks
masukan yang efektif terbatas. Distribusi token dataset ini memiliki median 62
dan maksimum 370, jauh di atas rentang yang nyaman untuk model tersebut.

MPNet dilatih pada korpus yang lebih umum dengan batas 384 token. Batas itu
masih menampung seluruh teks dataset pemodelan tanpa pemotongan, karena
maksimumnya 370 token.

Konsekuensi yang perlu dicatat: embedding baseline 396.254 film dan embedding
aktif 386.886 film **tidak dapat dibandingkan langsung**, karena berasal dari
model berbeda. Perbandingan antar model tidak dilakukan dalam penelitian ini.

### 8.3 Baseline yang diarsipkan

| Spesifikasi | Nilai |
|---|---|
| Checkpoint | `sentence-transformers/multi-qa-distilbert-cos-v1` |
| Backbone | DistilBERT |
| Jumlah layer | 6 |
| Hidden size | 768 |
| Dimensi embedding | 768 |
| Max input | 512 token |

## 9. Tokenisasi dan Truncation

- Panjang diukur dengan tokenizer model, bukan jumlah kata.
- `truncation=False` dipakai saat audit agar panjang penuh terukur.
- `max_seq_length` model aktif dibaca dari konfigurasi: 384 token.
- Baseline DistilBERT memakai batas 512 token.
- Teks yang melebihi batas model akan dipotong saat encoding.
- Baseline 396.254 teks memiliki maksimum 782 token; 16 teks melewati 512.
- Dataset pemodelan 386.886 teks memiliki maksimum 370 token, di bawah batas 384,
  sehingga tidak ada teks yang terpotong.
- 356 teks dataset pemodelan melewati 250 token.

Model aktif tidak memerlukan truncation karena seluruh teks berada di bawah
batasnya. Tidak ada perubahan urutan field atau strategi truncation khusus.

## 10. Artifact dan Alignment

| File | Isi |
|---|---|
| `artifacts/archive/semantic_baseline/semantic_text.parquet` | `id`, `semantic_text` baseline 429.755 film |
| `artifacts/archive/semantic_baseline/token_lengths.parquet` | `id`, `token_length` untuk 396.254 teks baseline |
| `artifacts/archive/semantic_baseline/embeddings.npy` | Matriks baseline `396254 x 768`, `float32` |
| `artifacts/archive/semantic_baseline/movie_ids.npy` | ID baseline, urutan sama dengan baris embedding |
| `artifacts/archive/semantic_baseline/config.json` | Konfigurasi baseline dan versi library |
| `results/semantic/semantic_text.parquet` | `id`, `semantic_text` dataset pemodelan 386.886 film |
| `results/semantic/token_lengths.parquet` | `id`, `token_length` untuk 386.886 teks |
| `results/semantic/embeddings.npy` | Matriks `386886 x 768`, `float32` |
| `results/semantic/movie_ids.npy` | ID dataset pemodelan, urutan sama dengan baris embedding |
| `results/semantic/config.json` | Konfigurasi encoding dataset pemodelan |
| `results/recommendations/semantic_all_top10*.csv` | Tabel top-K 3.868.860 baris |
| `results/semantic_duplicate_*.csv` | Audit teks kembar |
| `results/metadata/metadata_matrix.npz` | Matriks sparse biner `386886 x 709132` |
| `results/metadata/metadata_text.parquet` | Teks metadata per film |
| `results/metadata/vectorizer.joblib` | CountVectorizer terlatih |
| `results/metadata/config.json` | Konfigurasi vektorisasi |
| `results/metadata/documentation/*.csv` | Delapan tabel dokumentasi metadata |
| `results/recommendations/metadata_all_top10*.csv` | Tabel top-K metadata 3.868.860 baris |
| `results/fusion/fused_top10_alpha_*.csv` | Tujuh tabel top-K fusion |
| `results/fusion/fusion_config.json` | Konfigurasi dan waktu eksekusi fusion |

Aturan alignment:

> Baris ke-i pada `embeddings.npy` selalu merujuk pada `movie_ids[i]` di
> folder yang sama.

Baseline mengambil ID dari 396.254 film yang memiliki teks. Dataset pemodelan
mengambil ID dari 386.886 film, yang seluruhnya memiliki teks.

Matriks metadata memakai urutan baris yang sama dengan embedding. Fusion
memanfaatkan kesamaan urutan ini untuk menggabungkan kedua jalur berdasarkan
posisi baris, tanpa memetakan ulang ID.

## 10A. Pipeline Metadata

### 10A.1 Pembentukan teks metadata

Tujuh kolom diubah menjadi satu teks dengan penanda peran, sehingga
CountVectorizer dapat membedakan asal token:

| Kolom | Peran |
|---|---|
| `genres` | genre |
| `directors` | director |
| `writers` | writer |
| `cast` | cast, dibatasi tiga aktor teratas |
| `production_countries` | country |
| `release_date` | decade |
| `runtime` | runtime bucket |

`CAST_LIMIT = 3` dipilih untuk mengurangi dominasi aktor populer. Tanpa batas,
satu aktor dengan banyak judul akan menjadi token yang sangat sering muncul dan
menenggelamkan sinyal lain.

### 10A.2 Konfigurasi CountVectorizer

| Parameter | Nilai |
|---|---|
| `binary` | `True` |
| `lowercase` | `False` |
| `token_pattern` | `(?u)\b\w+\b` |
| `min_df` | 1 |
| `max_df` | 1.0 |
| `ngram_range` | (1, 1) |
| `dtype` | `float32` |

`binary=True` dipilih karena yang ingin diukur adalah kesamaan himpunan token,
bukan frekuensi kemunculan. Nama sutradara yang muncul sekali dan muncul lima
kali sama-sama menandakan satu kesamaan peran.

`lowercase=False` dipilih karena nama diri pada kolom `cast` dan `directors`
sudah konsisten kapitalisasinya, dan pelipatan huruf akan menyatukan nama yang
berbeda.

### 10A.3 Hasil

| Metrik | Nilai |
|---|---:|
| Baris | 386.886 |
| Ukuran kosakata | 709.132 |
| Nilai bukan nol | 3.598.847 |
| Baris tanpa token | 0 |
| Token minimum per baris | 2 |
| Median token per baris | 9 |
| Token maksimum per baris | 575 |

Komposisi kosakata didominasi `cast` (45,26 persen) dan `writer` (33,19 persen),
sedangkan `genre` hanya 19 token unik. Ini konsekuensi wajar dari sifat data:
genre adalah himpunan tertutup, sedangkan nama orang adalah himpunan terbuka.

### 10A.4 Konsekuensi nilai nol

Sekitar 45,9 persen pasangan film memiliki cosine similarity metadata tepat nol,
artinya tidak ada satu pun token yang sama. Semantik hampir tidak pernah
menghasilkan nol.

Namun di antara sepuluh rekomendasi teratas, hanya 0,37 persen baris metadata
yang bernilai nol, dan tidak ada query yang seluruh sepuluh teratasnya nol. Nilai
nol terutama mencirikan kandidat peringkat bawah, bukan hasil akhir.

## 10B. Late Fusion

### 10B.1 Rumus dan normalisasi

```text
skor = alpha * skor_semantik_ternormalisasi
     + (1 - alpha) * skor_metadata_ternormalisasi
```

Normalisasi **min-max per query**. Untuk setiap film query, skor terendah di
seluruh 386.886 kandidat dipetakan ke 0 dan tertinggi ke 1.

Min-max dipilih karena kedua jalur memiliki nol yang bermakna. Metadata bisa
benar-benar tidak berbagi satu token pun dengan query, dan nilai itu wajar
dipetakan ke 0. Z-score akan menghasilkan nilai negatif yang sulit
diinterpretasikan sebagai kemiripan.

### 10B.2 Kenapa eksak, bukan union top-K

Fusion dilakukan terhadap seluruh 386.886 kandidat untuk setiap query, bukan
hanya terhadap gabungan film yang sudah masuk top-10 di salah satu jalur.

Alasannya, irisan top-10 kedua jalur sangat kecil: median nol dan rata-rata 0,16
dari 10 pada 500 film sampel. Union top-K hanya akan mempertimbangkan sekitar
sepuluh sampai dua puluh film, dan film yang berada di peringkat 11 di kedua
jalur tidak pernah dipertimbangkan walaupun bisa menang setelah digabung.

### 10B.3 Pengecualian diri

Urutannya penting dan mudah salah:

1. Skor diri sendiri diganti `NaN` **sebelum** normalisasi.
2. Min-max dihitung dengan mengabaikan `NaN`.
3. Setelah normalisasi, posisi diri diisi `-inf`.
4. `torch.topk` memilih sepuluh teratas.

Kalau `-inf` dipasang lebih dulu, batas bawah setiap query akan menjadi `-inf`
dan normalisasi rusak. Kalau diri sendiri dibiarkan, skor diri selalu 1,0 dan
menjadi batas atas, sehingga normalisasi kehilangan fungsinya.

### 10B.4 Konfigurasi eksekusi

| Parameter | Nilai |
|---|---|
| Nilai `alpha` | 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0 |
| `BLOCK_SIZE` | 128 film query |
| Device | `cuda` |
| Waktu eksekusi | 4.158,24 detik (69,3 menit) |
| Peak VRAM | 2.847,3 MiB |
| Baris per `alpha` | 3.868.860 |
| Self recommendation | 0 |

Blok 128 dipilih agar aman di GPU 4 GB. Peak VRAM 2.847 MB menyisakan ruang,
tetapi memperbesar blok menaikkan kebutuhan memori sebanding.

Waktu 69 menit lebih lama dari perkiraan awal karena GPU tidak jenuh. Setiap blok
memanggil `top_index.cpu()` tujuh kali, dan setiap panggilan memaksa GPU menunggu
CPU membangun DataFrame lalu menulis CSV.

### 10B.5 Verifikasi

| Pemeriksaan | Hasil |
|---|---|
| Baris setiap `alpha` | 3.868.860 |
| Film query setiap `alpha` | 386.886 |
| Rank lengkap 1 sampai 10 | Ya |
| Self recommendation | 0 |
| Skor maksimum | 1,0 di semua `alpha` |
| `alpha = 1.0` sama dengan top-K semantik | Ya, untuk semua query yang diuji |
| `alpha = 0.0` sama dengan top-K metadata | Sama secara himpunan, urutan bisa berbeda |

Perbedaan urutan pada `alpha = 0.0` disebabkan nilai seri. Karena metadata memakai
CountVectorizer biner, banyak film memiliki jumlah token irisan yang sama persis.
Saat batas rank 10 jatuh di tengah kelompok bernilai sama, urutan di dalam
kelompok itu ditentukan oleh cara `torch.topk` memecah seri, bukan oleh kualitas.


## 11. Keputusan dan Rasional

| Keputusan | Alasan | Alternatif | Dampak |
|---|---|---|---|
| Deduplikasi memilih record terlengkap | Mempertahankan metadata terbanyak | `keep="first"` | 2.294 film memakai baris berbeda |
| Film tanpa teks tetap di master | Metadata pipeline masih bisa memakainya | Drop dari master | 33.405 film tetap di master, tetapi tidak masuk dataset pemodelan |
| Label field dipertahankan | Encoder tahu konteks tiap bagian | Gabung tanpa label | Representasi lebih terstruktur |
| Placeholder dianggap kosong | Menghindari noise dari nilai palsu | Biarkan sebagai teks | Empat tagline tidak masuk |
| Tanpa fine-tuning | Fokus penelitian adalah fusion, bukan training encoder | Fine-tuning SBERT | Baseline lebih mudah direproduksi |
| Model diganti ke MPNet | Batas 512 DistilBERT terlalu besar untuk teks pendek, dan MPNet dilatih pada korpus lebih umum | Tetap DistilBERT | Semua embedding dihitung ulang; baseline tidak sebanding |
| Batas 384 diikuti | Mengikuti `max_seq_length` model aktif | Paksa 512 | Tidak ada teks dataset pemodelan yang terpotong, maksimum 370 |
| Filter metadata dua syarat | Memastikan kedua jalur punya sinyal | Tanpa filter | 386.886 dari 388.241 film dipertahankan |
| `CAST_LIMIT = 3` | Mengurangi dominasi aktor populer | Semua aktor | Metadata cast lebih ringkas dan seimbang |
| CountVectorizer biner | Mengukur kesamaan himpunan token, bukan frekuensi | Frekuensi mentah | Nama yang muncul berkali-kali tidak lebih dominan |
| `lowercase=False` | Nama diri sudah konsisten kapitalisasinya | Lowercase | Nama berbeda tidak tergabung keliru |
| Fusion eksak per blok | Union top-K membuang kandidat di peringkat 11 kedua jalur | Union top-K | 1,5 x 10^11 pasangan dihitung per blok, tidak disimpan |
| Normalisasi min-max per query | Kedua jalur punya nol yang bermakna | Z-score | Skor berada di rentang 0 sampai 1 yang mudah dibaca |
| Pengecualian diri dengan `NaN` | Menjaga batas normalisasi tetap benar | `-inf` sebelum normalisasi | Normalisasi tidak rusak |
| Embedding dinormalisasi | Cosine = dot product | Normalisasi saat query | Perhitungan lebih efisien |

## 12. Asumsi

1. Ketujuh kolom relevan dianggap sama penting dalam pemilihan record.
2. Label `Overview:`, `Tagline:`, dan `Keywords:` cukup memberi konteks kepada
   encoder.
3. Placeholder `none`, `n/a`, dan `-` tidak mengandung informasi.
4. Model pretrained berbahasa Inggris masih dapat memberi sinyal yang berguna
   untuk sebagian teks non-Inggris, tetapi kualitasnya belum terbukti.
5. Dataset pemodelan tidak memiliki teks di atas 384 token, sehingga truncation
   tidak terjadi. Baseline memiliki 16 teks yang terpotong.
6. Teks yang identik menghasilkan embedding identik. Audit duplicate mengukur
   dampaknya pada top-K, tetapi tidak menghapus film dari dataset.
7. Penanda peran pada teks metadata cukup membuat CountVectorizer membedakan
   sutradara, penulis, aktor, dan genre.
8. Skor kemiripan kedua jalur dapat dibandingkan setelah normalisasi min-max.
   Asumsi ini yang diuji pada RQ4 dan belum divalidasi secara formal.

## 13. Keterbatasan

- Model berfokus pada bahasa Inggris, sementara dataset mengandung teks
  non-Inggris.
- Analisis bahasa menunjukkan query berbahasa Rusia cenderung menarik film
  berbahasa Rusia dengan similarity lebih tinggi; ini bisa mencerminkan
  kesamaan bahasa/script, bukan semata kesamaan tema.
- `original_language` dan `spoken_languages` tidak selalu konsisten.
- 33.501 film di master tidak memiliki representasi semantik dan tidak masuk
  dataset pemodelan.
- Sebanyak 2.872 film berbagi `semantic_text` dengan film lain. Dampaknya
  73.702 baris top-K atau 1,91 persen, dengan 11.524 pasangan di atas 0,9999.
- Dua belas film memiliki `overview` yang tidak bisa dipakai sebagai konten:
  sembilan placeholder, dua URL, dan satu tanpa huruf. Embedding-nya tidak
  mengandung informasi tema, tetapi jumlahnya 0,0031 persen sehingga tidak
  mengubah kesimpulan.
- Sebagian pasangan memiliki skor identik, sehingga urutan peringkat di
  antaranya tidak bermakna. Ini terutama terjadi pada jalur metadata.
- Sanity check similarity belum merupakan evaluasi formal.
- Belum ada ground truth dan metrik Precision/Recall/MAP pada tahap ini.
- Normalisasi min-max sensitif terhadap outlier. Satu kandidat dengan skor sangat
  tinggi menekan skor kandidat lain ke bawah.
- Sebaran skor kedua jalur berbeda, sehingga nilai `alpha` belum tentu
  mencerminkan proporsi kontribusi yang sebenarnya.
- Fusion dihitung pada skor kemiripan, bukan pada rating. Rating hanya dipakai
  untuk analisis deskriptif.
- Tabel top-K dibangun tanpa filter popularitas.

## 14. Reproducibility

Urutan reproduksi Phase 1 sampai 5:

```text
1. Load raw CSV
2. Validate dataset
3. Deduplicate by id
4. Save master Parquet 429.755
5. Build semantic_text
6. Token audit
7. Filter bahasa menjadi 388.241
8. Filter metadata menjadi 386.886
9. Encode MPNet, embedding 386.886 x 768
10. Verify artifact semantik
11. Build top-K semantik 3.868.860 baris
12. Audit teks kembar
13. Build metadata text dengan penanda peran
14. CountVectorizer biner, vocabulary 709.132
15. Build top-K metadata 3.868.860 baris
16. Late fusion eksak untuk tujuh alpha
17. Verifikasi bentuk, konsistensi batas, pengecualian diri
```

Semua parameter penting dicatat di
`artifacts/archive/semantic_baseline/config.json`,
`results/semantic/config.json`,
`results/final_dataset/config.json`,
`results/metadata/config.json`, dan
`results/fusion/fusion_config.json`.

## 15. Yang Belum Dikerjakan

1. Ground truth item-to-item, termasuk pengukuran irisan dengan dataset eksternal.
2. Metrik Precision@K, Recall@K, MAP@K, dan NDCG@K.
3. Pemilihan `alpha` terbaik berdasarkan metrik.
4. Analisis distribusi skor dan titik netral efektif `alpha` (RQ4).
5. Metrik beyond-accuracy: catalog coverage, Gini, intra-list diversity, novelty.
6. Recommendation engine untuk query film tunggal.
7. Uji signifikansi statistik antar nilai `alpha`.
