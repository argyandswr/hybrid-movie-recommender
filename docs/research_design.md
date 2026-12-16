# Research Design - Hybrid Recommendation Pipeline

Dokumen ini menjelaskan desain penelitian dan keputusan teknis yang
diimplementasikan pada **Phase 1-12**. Isinya meliputi pipeline fitur teks
semantik berbasis SBERT, pipeline fitur metadata berbasis CountVectorizer, late
fusion dengan tujuh nilai `alpha`, pembentukan candidate pool dari MovieLens-32M,
konstruksi ground truth `Rel_q`, perankingan in-pool, evaluasi dengan empat
metrik, uji statistik, stratifikasi era, sensitivitas `MAX_NEIGHBORS`,
sensitivitas jendela waktu `Rel_q`, serta ablasi token `decade_*`, untuk
dataset pemodelan 386.886 film.

Recommendation engine belum diimplementasikan. Seluruh logika fusion dan
perankingan masih berada di dalam notebook.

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
- funnel MovieLens dan pembentukan candidate pool 31.326 film,
- konstruksi ground truth `Rel_q` dan pengukuran `|Q_eval|`,
- random-pair control berbasis genre,
- perankingan ulang in-pool untuk tujuh nilai `alpha`,
- evaluasi dengan `P@10`, `R@10`, `nDCG@10`, dan `AP@10`,
- uji Friedman, Nemenyi, dan Wilcoxon dengan effect size,
- stratifikasi era dan uji signifikansinya,
- sensitivitas `MAX_NEIGHBORS` pada 20 dan 50,
- sensitivitas jendela waktu `Rel_q` 2015 ke atas,
- ablasi 16 token `decade_*` pada fitur metadata,
- dokumentasi teknis.

Belum dikerjakan:

- recommendation engine untuk query film tunggal,
- analisis distribusi skor dan titik netral efektif `alpha` (RQ4),
- metrik beyond-accuracy selain catalog coverage,
- duplicate-slot rate,
- uji ketahanan gabungan jendela waktu × ablasi dekade,
- uji signifikansi per strata untuk hasil ablasi dekade.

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


## 10C. Candidate Pool Evaluasi

### 10C.1 Sumber Ground Truth Eksternal

Sistem dibangun dari fitur konten, yaitu teks semantik dan metadata kategorikal.
Untuk menilai kualitas rekomendasi, dibutuhkan sinyal yang **tidak** berasal dari
fitur yang sama. Kalau penilaian memakai genre dan keyword, hasilnya melingkar:
sistem dinilai dengan bahan yang dipakai untuk membangunnya.

MovieLens-32M dipakai karena berisi perilaku penonton, bukan deskripsi film.
Pemetaan dilakukan lewat `tmdbId` pada `links.csv`, dengan pemeriksaan silang
`imdbId`.

TMDB `/similar` dipertimbangkan sebagai pembanding, tetapi diturunkan menjadi
kompetitor baseline karena endpoint itu dibangun dari genre dan keyword, yaitu
bahan yang sama dengan jalur metadata. Memakainya sebagai ground truth akan
membuat jalur metadata menang karena alasan yang melingkar.

### 10C.2 Funnel

| Tahap | Film | Persen katalog |
|---|---:|---:|
| Katalog penuh | 386.886 | 100,00 |
| Punya `tmdbId` | 87.461 | 22,61 |
| Irisan dengan katalog | 85.096 | 22,00 |
| Rilis sampai 2023-10-12 | 85.041 | 21,98 |
| Minimal 1 rating | 81.977 | 21,19 |
| Minimal 10 rating | 31.342 | 8,10 |

Ambang 10 rating dipilih sebagai kompromi antara ukuran pool dan kekuatan
co-occurrence. Ambang 5 memberi pool dua kali lebih besar, tetapi banyak film
dengan riwayat rating sangat tipis.

### 10C.3 Bias Pool

| Kumpulan | Median `numVotes` IMDb | Median `vote_count` TMDB |
|---|---:|---:|
| Katalog | 80 | 1 |
| Pool | 5.777 | 101 |

Median popularitas pool sekitar 72 kali median katalog. Bahasa Inggris naik dari
58,37 menjadi 70,68 persen, sedangkan kelompok bahasa `lainnya` turun dari 15,65
menjadi 7,66 persen.

Pool juga bukan sampel acak dalam hal perilaku: film yang punya minimal 10 rating
adalah film yang benar-benar ditonton dan dinilai orang.

### 10C.4 Konsekuensi Metodologis

Evaluasi di dalam pool mengukur performa pada film populer, bukan pada seluruh
katalog. Karena itu kesimpulan hanya berlaku untuk populasi tersebut.

Ini bukan cacat yang bisa diperbaiki, karena MovieLens memang dibangun dari film
yang ditonton. Tetapi harus dinyatakan sebagai batas generalisasi, bukan
disembunyikan.

## 10D. Ground Truth `Rel_q`

### 10D.1 Definisi

`Rel_q` adalah himpunan film yang dianggap relevan terhadap query `q`. Karena
sistem bersifat item-to-item, `Rel_q` berisi tetangga dari film query, bukan
film yang disukai seorang user.

Relevansi dimaknai sebagai co-rating: dua film dianggap bertetangga kalau ada
sejumlah user yang memberi rating positif pada keduanya.

| Parameter | Nilai |
|---|---|
| `DATA_CUTOFF` | 2023-10-12 |
| `POSITIVE_RATING_THRESHOLD` | 4,0 |
| `MIN_SHARED_USERS` | 3 |
| `MAX_NEIGHBORS` | 20 |
| Skor | Cosine atas co-occurrence |

`Q_eval` adalah himpunan query yang punya minimal satu tetangga, yaitu 27.244
film atau 86,97 persen pool.

### 10D.2 Dua Konstruksi yang Diuji

**Baseline top-N per user.** Untuk setiap user diambil 20 film dengan rating
tertinggi, lalu semua pasangan di dalam daftar itu dicatat. Konstruksi ini
menghasilkan `Q_eval` 17.411 pada t = 1, 8.430 pada t = 3, dan 6.138 pada t = 5.

**Co-occurrence penuh.** Seluruh rating positif dipakai tanpa memotong per user,
lalu matriks co-occurrence dinormalkan. Konstruksi ini menghasilkan `Q_eval`
27.244 pada t = 3.

### 10D.3 Kelemahan Baseline Top-N

**Rating yang terbuang.** Dari 15.825.261 rating positif pada pool, hanya
3.710.196 yang terpakai, atau 23,44 persen. Artinya 76,56 persen sinyal perilaku
dibuang sebelum ground truth dibentuk.

**Tie-break yang tidak netral.** `ratings.csv` tersusun menurut `userId` lalu
`movieId` naik. Saat puluhan film bernilai 5,0 dan hanya 20 slot tersedia,
pengurutan stabil memilih film dengan `movieId` kecil, yaitu film lama. Bias ini
sistematis dan searah dengan bias era.

Karena kedua alasan itu, baseline disimpan sebagai catatan pembanding, bukan
dipakai sebagai definisi final.

### 10D.4 Varian Skor

Tiga varian diuji pada himpunan tetangga yang sama: raw count, cosine, PPMI, dan
damped. Cosine dan PPMI memberi `Q_eval` identik karena himpunan tetangganya
sama; yang berbeda hanya skalanya.

Cosine dipilih karena berada di rentang 0 sampai 1 dan mudah dibaca. PPMI
menghasilkan skala log yang bisa jauh di atas 1. Karena skor `Rel_q` tidak
dipakai untuk fusion, perbedaan ini tidak memengaruhi metrik, tetapi cosine
lebih mudah dilaporkan.

### 10D.5 Validasi Tanpa Melingkar

`Rel_q` dibangun murni dari rating, sehingga genre dapat dipakai sebagai penguji
independen:

| Pembanding | Median Jaccard genre | Persen tanpa genre sama |
|---|---:|---:|
| Tetangga peringkat 1 | 0,500 | 14,8 |
| Tetangga peringkat 20 | 0,333 | 25,6 |
| Film acak dari pool | 0,000 | 53,9 |

Gradasinya searah. Uji ini perlu tetapi tidak cukup, karena hanya membuktikan
kemiripan kategori, bukan kemiripan selera.

### 10D.6 Status Definisi

Definisi ini dipilih karena paling layak secara teknis, dan **belum** final.
Keputusan akhir menunggu pembimbing. Sensitivitas `MAX_NEIGHBORS` di Bagian 10F
mengukur seberapa besar pengaruh batas ini terhadap kesimpulan.

## 10E. Protokol Evaluasi

### 10E.1 Perankingan Ulang In-Pool

Peringkat **tidak** diambil dari tabel fusion full-catalog lalu disaring. Dua
alasan:

**Slot tidak lengkap.** Rekomendasi full-catalog yang jatuh ke pool hanya 6,66
sampai 9,52 persen per `alpha`, dengan baseline acak 8,10 persen. Setelah
disaring, banyak query tidak menyisakan 10 slot.

**Skala tidak komparabel.** Tabel full-catalog dinormalisasi terhadap 386.886
kandidat min-max. Kalau disaring, batas normalisasinya tetap berasal dari
katalog penuh, sehingga skor antar query tidak sebanding.

Karena itu perankingan dihitung ulang terhadap 31.326 kandidat, dengan min-max
**di dalam pool** dan eksklusi diri sebelum normalisasi. Hasilnya 272.440 baris
per `alpha` dan 0 self recommendation.

Konsekuensi yang harus dijaga: skor in-pool tidak boleh dicampur dengan skor
full-catalog dalam satu tabel.

### 10E.2 Metrik

| Item | Nilai |
|---|---|
| Pustaka | `ir_measures` 0.4.3 |
| Metrik | `P@10`, `R@10`, `nDCG@10`, `AP@10` |
| Relevansi | Biner |
| Query | 27.244 |

ID diubah ke string karena `pytrec_eval` menuntut tipe itu.

`R@10` dan `P@10` tidak independen, karena median `|Rel_q|` adalah 20 sehingga
`R@10` kira-kira setengah `P@10`. Keduanya dilaporkan untuk kelengkapan, bukan
sebagai dua bukti terpisah.

### 10E.3 Uji Statistik

| Uji | Fungsi |
|---|---|
| Friedman | Menguji apakah tujuh `alpha` setara, tanpa asumsi normalitas |
| Nemenyi | Post-hoc berpasangan, dasar diagram critical difference |
| Wilcoxon | Membandingkan dua `alpha` per query |
| Rank-biserial | Effect size untuk Wilcoxon, rentang -1 sampai 1 |

Dengan 27.244 query, hampir semua perbedaan menjadi signifikan. Karena itu
effect size dipakai sebagai dasar klaim, bukan p-value. Ambang pembacaan yang
dipakai: di bawah 0,1 dapat diabaikan, 0,1 sampai 0,3 kecil, 0,3 sampai 0,5
sedang, di atas 0,5 besar.

### 10E.4 Stratifikasi Era

Karena kunci jawaban bias era, evaluasi dipecah berdasarkan jarak tahun antara
query dan tetangga relevannya, dengan batas 5 tahun.

Sebuah query dapat masuk dua strata sekaligus, karena satu query bisa punya
tetangga sezaman dan tetangga lintas era. Irisannya 24.238 query atau 89,0
persen. Karena itu jumlah query kedua strata tidak boleh dijumlahkan.

Nilai absolut same-era dan cross-era tidak boleh dibandingkan langsung, karena
himpunan relevannya berbeda. Yang dibandingkan adalah urutan `alpha` di dalam
satu strata, rasio antar strata, dan effect size pasangannya.

### 10E.5 Interpretasi yang Dilarang

Tiga klaim yang tidak boleh diambil dari hasil ini:

1. Menganggap nilai absolut nDCG sekitar 0,13 sebagai ukuran mutlak kualitas
   sistem. Angka itu bergantung pada ketatnya kunci jawaban.
2. Menganggap keunggulan `alpha` rendah sebagai bukti kualitas, tanpa
   menyebutkan bahwa jalur metadata lebih terkunci era daripada kunci
   jawabannya sendiri.
3. Menganggap perbedaan signifikan sebagai perbedaan berarti. `alpha` 0.4 lawan
   0.2 signifikan dengan effect size 0,059, yang dapat diabaikan.

## 10F. Sensitivitas `MAX_NEIGHBORS`

Batas 20 dipilih karena dua kali `TOP_K`, bukan karena hasil pengukuran. Karena
itu batas ini diuji pada 50.

Perankingan tidak dihitung ulang, karena peringkat berasal dari embedding dan
metadata, bukan dari `Rel_q`. Yang berubah hanya kunci jawaban.

Hasilnya: urutan `alpha` tidak berubah, pasangan setara tetap dua, dan seluruh
effect size bergeser kurang dari 0,02. Kurva nDCG terangkat seragam dengan
pengali rata-rata 1,277 dan simpangan baku 0,009, yang berarti batas tetangga
menggeser level nilai tanpa mengubah bentuk kurva.

Uji ini membandingkan dua nilai, bukan memilih nilai yang benar. Stratifikasi era
juga belum diulang pada K = 50.

## 10G. Sensitivitas Jendela Waktu `Rel_q`

`Rel_q` dibangun dari seluruh riwayat rating. Film lama punya waktu lebih lama
mengumpulkan rating daripada film baru, sehingga bisa terjadi censoring temporal.
Karena itu co-occurrence dibangun ulang memakai hanya rating sejak 2015-01-01,
sementara pool, query, dan peringkat in-pool tidak diubah.

`Q_eval` menyusut menjadi 24.684 atau 78,8 persen pool; 1.695 film kehilangan
seluruh ratingnya di jendela ini. Pada query yang sama (24.684), nDCG@10 `alpha`
0.4 turun dari 0,1442 menjadi 0,1391 dengan effect size kecil, 0,139. Nilai
agregat justru naik sekitar 0,004 di semua `alpha` karena efek komposisi: 2.560
query yang keluar adalah query sulit dengan rata-rata nDCG sekitar 0,04.

Urutan `alpha` tidak berubah dan `alpha` 0.4 tetap tertinggi. Effect size `0.4`
lawan `0.0` bergerak dari 0,244 ke 0,263, `0.4` lawan `1.0` dari 0,825 ke
0,814, dan `0.4` lawan `0.2` dari 0,059 ke 0,073. Ketiganya tetap di kelas yang
sama. Median selisih tahun `Rel_q` naik dari 4,0 menjadi 5,5, sementara median
`|Rel_q|` tetap 20, sehingga pelebaran ini bukan artefak ukuran himpunan.

Stratifikasi era belum diulang pada jendela ini.

## 10H. Ablasi Token `decade_*`

Dari analisis bias era diketahui jalur metadata lebih terkunci era (median
selisih tahun 3,0) daripada `Rel_q` (4,0). Untuk menguji apakah kecenderungan
itu berasal dari informasi dekade, 16 token `decade_*` dicabut dari matriks
metadata. Matriks menyusut dari 709.132 menjadi 709.116 kolom dan 3.598.847
menjadi 3.225.339 nilai bukan nol. Pool, `Rel_q`, dan 27.244 query tidak
berubah; yang diulang hanya perankingan in-pool dengan min-max di dalam pool.

`alpha` 1.0 (semantik murni) identik dengan baseline, 0,0519, sebagai kontrol
pipeline. Pada semua `alpha` yang memakai metadata, nDCG@10 turun: 0,1233
menjadi 0,1142 pada `alpha` 0.0, dan 0,1347 menjadi 0,1213 pada `alpha` 0.4
(delta -0,0091 dan -0,0134; rank-biserial -0,300 dan -0,404).

Urutan `alpha` tidak berubah, yaitu 0.4, 0.2, 0.5, 0.0, 0.6, 0.8, 1.0.
Perbedaan `0.4` lawan `0.2` tetap dapat diabaikan (0,029); keunggulan hybrid
atas metadata murni mengecil dari 0,244 ke 0,197, sedangkan atas semantik murni
tetap besar, dari 0,825 ke 0,766.

Era-lock metadata berkurang tajam: median selisih tahun `alpha` 0.0 bergerak
dari 3,0 ke 8,5 dan rasio same-era terhadap cross-era dari 3,09 ke 1,94.
Penurunan nDCG agregat seluruhnya berasal dari same-era; cross-era justru naik
di semua `alpha` ber-metadata (misalnya `alpha` 0.4 dari 0,0428 ke 0,0528).
Artinya token dekade menukar relevansi lintas era dengan relevansi sezaman.

Uji ini belum memuat signifikansi per strata, belum digabung dengan
`MAX_NEIGHBORS` 50 atau jendela waktu 2015+, dan tidak mengulang peringkat
katalog penuh.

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
| MovieLens-32M sebagai ground truth | Memberi sinyal perilaku yang independen dari fitur konten | TMDB `/similar` | Penilaian tidak melingkar dengan pipeline genre dan keyword |
| Pool minimal 10 rating per film | Menyeimbangkan ukuran pool dan kekuatan co-occurrence | Ambang 5 atau 25 | Pool 31.326 film, 8,10 persen katalog |
| `Rel_q` memakai co-occurrence penuh | Baseline top-N membuang 76,56 persen rating positif dan bias tie-break `movieId` | Baseline top-N per user | `Q_eval` naik dari 8.430 menjadi 27.244 |
| Skor cosine, bukan PPMI | Himpunan tetangga identik, cosine berada di rentang 0 sampai 1 | PPMI | Skor lebih mudah dibaca, `Q_eval` tidak berubah |
| `MIN_SHARED_USERS = 3` | Ambang 1 terlalu longgar, ambang 5 memangkas cakupan | 1 atau 5 | `Q_eval` 27.244, 86,97 persen pool |
| `MAX_NEIGHBORS = 20` | Dua kali `TOP_K`, memberi ruang gerak Recall | 10 atau 50 | Diuji pada 50; urutan `alpha` tidak berubah |
| Perankingan dihitung ulang in-pool | Hasil saringan tidak menyisakan 10 slot dan skalanya tidak komparabel | Post-filtering | Skor in-pool tidak boleh dicampur dengan skor katalog penuh |
| Min-max di dalam pool | Batas normalisasi harus sama dengan himpunan kandidat yang dinilai | Min-max katalog penuh | Skor in-pool 0,288675 sampai 1,0 |
| Metrik lewat `ir_measures` | Empat metrik sekaligus dengan implementasi `pytrec_eval` | Implementasi manual | ID query dan dokumen diubah ke string |
| Effect size, bukan hanya p-value | Dengan 27.244 query hampir semua perbedaan signifikan | Hanya p-value | Selisih 0.4 lawan 0.2 dinilai dapat diabaikan |
| Batas era 5 tahun | Memisahkan tetangga sezaman dan lintas era pada skala yang masuk akal | 3 atau 10 tahun | Rasio same/cross bergerak dari 3,09 ke 1,47 |
| Sensitivitas jendela waktu 2015+ | Mengurangi censoring temporal rating lama | Tanpa batas waktu | `Q_eval` 24.684; urutan `alpha` tetap; nDCG 0.4 0,1391; bias era `Rel_q` 5,5 |
| Ablasi token `decade_*` | Menguji apakah era-lock metadata berasal dari informasi tahun | Tanpa ablasi | nDCG metadata turun 0,005-0,013; median selisih tahun 3,0 menjadi 8,5; urutan `alpha` tetap; cross-era naik |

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
9. Rating positif dari MovieLens mencerminkan kemiripan selera, bukan sekadar
   kemiripan genre atau periode.
10. Dua puluh tetangga teratas pada `Rel_q` cukup mewakili himpunan film relevan.
11. Relevansi biner memadai, sehingga tingkat kedekatan di dalam `Rel_q` tidak
    dibedakan.
12. Candidate pool cukup untuk membandingkan `alpha`, walaupun tidak mewakili
    seluruh katalog.
13. Selisih tahun rilis adalah proksi yang sah untuk jarak era.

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
- Normalisasi min-max sensitif terhadap outlier. Satu kandidat dengan skor sangat
  tinggi menekan skor kandidat lain ke bawah.
- Sebaran skor kedua jalur berbeda, sehingga nilai `alpha` belum tentu
  mencerminkan proporsi kontribusi yang sebenarnya.
- Fusion dihitung pada skor kemiripan, bukan pada rating. Rating hanya dipakai
  untuk analisis deskriptif.
- Tabel top-K dibangun tanpa filter popularitas.
- Candidate pool condong ke film populer, dengan median `numVotes` 5.777
  berbanding 80 pada katalog, dan condong ke bahasa Inggris, 70,68 berbanding
  58,37 persen.
- Sebanyak 40,8 persen query memberi nDCG nol pada semua `alpha`, sehingga
  metrik digerakkan oleh 16.117 query yang informatif.
- `R@10` dan `P@10` tidak independen karena median `|Rel_q|` 20.
- Antara 49,7 dan 64,2 persen query seri pada perbandingan terhadap `alpha` 0.4,
  tergantung pasangannya. Klaim praktis bergantung pada minoritas query.
- Kunci jawaban bias era, dengan median selisih tahun 4,0 berbanding 15,5 untuk
  film acak, sehingga sebagian keunggulan `alpha` rendah searah dengan bias itu.
- Stratifikasi era belum diulang pada `MAX_NEIGHBORS` 50.
- Sensitivitas jendela waktu 2015+ menaikkan nDCG agregat karena efek komposisi;
  pada query yang sama nDCG `alpha` 0.4 justru turun dari 0,1442 ke 0,1391.
  Median selisih tahun `Rel_q` melebar dari 4,0 ke 5,5.
- Stratifikasi era belum diulang pada jendela waktu 2015+.
- Ablasi token `decade_*` menurunkan nDCG semua `alpha` ber-metadata sebesar
  0,005 sampai 0,013, terutama di same-era, sedangkan cross-era justru naik;
  uji signifikansi per strata untuk perubahan ini belum dilakukan.
- Ablasi token `decade_*` belum digabung dengan `MAX_NEIGHBORS` 50 atau jendela
  waktu 2015+.
- Nilai absolut nDCG@10 sekitar 0,13 tidak boleh dibaca sebagai ukuran mutlak
  kualitas sistem, karena sangat bergantung pada ketatnya definisi `Rel_q`.
- Definisi `Rel_q` masih menunggu keputusan pembimbing.
- TMDB `/similar` belum dipakai sebagai pembanding, karena endpoint itu dibangun
  dari genre dan keyword sehingga melingkar terhadap jalur metadata.

## 14. Reproducibility

Urutan reproduksi Phase 1 sampai 12:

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
18. Verifikasi checksum MovieLens-32M
19. Join tmdbId ke katalog, cross-check imdbId
20. Bentuk funnel lima tahap, candidate pool 31.326
21. Bangun co-occurrence pada pool
22. Bentuk Rel_q cosine t=3, MAX_NEIGHBORS=20
23. Ukur Q_eval dan jalankan random-pair control
24. Perankingan ulang in-pool untuk tujuh alpha
25. Hitung P@10, R@10, nDCG@10, AP@10
26. Uji Friedman, Nemenyi, Wilcoxon dengan effect size
27. Stratifikasi era dan uji per strata
28. Sensitivitas MAX_NEIGHBORS=50
29. Sensitivitas jendela waktu 2015+: bangun ulang Rel_q, hitung metrik
30. Ablasi 16 token decade_*: hapus kolom, perankingan ulang in-pool, metrik,
    statistik, profil tahun, stratifikasi era
```

Semua parameter penting dicatat di
`artifacts/archive/semantic_baseline/config.json`,
`results/semantic/config.json`,
`results/final_dataset/config.json`,
`results/metadata/config.json`,
`results/fusion/fusion_config.json`,
`results/evaluations/funnel_manifest.json`,
`results/evaluations/relq_manifest.json`,
`results/evaluations/relq_comparison_manifest.json`,
`results/inpool/inpool_manifest.json`,
`results/evaluations/metric_manifest_A.json`,
`results/evaluations/stat_manifest.json`,
`results/evaluations/temporal_bias_manifest.json`,
`results/evaluations/sensitivity_k50_manifest.json`,
`results/evaluations/sensitivity_window_manifest.json`, dan
`results/evaluations/ablasi_dekade_manifest.json`.

## 15. Yang Belum Dikerjakan

Sudah selesai dan tidak lagi masuk daftar: ground truth item-to-item, metrik
`Precision@K`, `Recall@K`, `nDCG@K`, dan `AP@K`, pemilihan `alpha` terbaik, uji
signifikansi statistik, stratifikasi era, sensitivitas `MAX_NEIGHBORS`,
sensitivitas jendela waktu `Rel_q`, dan ablasi token `decade_*`.

1. Uji ketahanan gabungan jendela waktu 2015+ dan ablasi token `decade_*`.
2. Uji signifikansi per strata untuk hasil ablasi token `decade_*`.
3. Analisis distribusi skor dan titik netral efektif `alpha` (RQ4).
4. Metrik beyond-accuracy selain catalog coverage: Gini, intra-list diversity,
   novelty.
5. Duplicate-slot rate, yaitu porsi slot rekomendasi yang berisi film dengan teks
   kembar.
6. Recommendation engine untuk query film tunggal.
7. Keputusan pembimbing mengenai definisi final `Rel_q`, ambang candidate pool,
   status TMDB `/similar`, dan varian metrik yang dilaporkan.
8. Penulisan Bab III dan Bab IV.
