# Research Design - Semantic Text Pipeline

Dokumen ini menjelaskan desain penelitian dan keputusan teknis yang
diimplementasikan pada **Phase 1-3**. Fokusnya adalah pipeline fitur teks
semantik berbasis SBERT untuk dataset pemodelan 386.886 film, termasuk tabel
top-K dan audit teks kembar. Pipeline metadata, fusion, recommendation engine,
dan evaluasi belum diimplementasikan pada tahap ini.

## 1. Judul dan Tujuan Penelitian

**Judul kerja:** Hybrid Metadata Content-Based Movie Recommendation System.

**Tujuan utama:** menganalisis pengaruh penggabungan fitur teks semantik dan
fitur metadata kategorikal terhadap kualitas rekomendasi film item-to-item.

Penelitian membandingkan tiga kondisi:

1. text-only (`alpha = 1.0`),
2. metadata-only (`alpha = 0.0`),
3. hybrid dengan beberapa nilai `alpha`.

Tahap yang sudah dikerjakan baru menghasilkan representasi fitur untuk
kondisi pertama. Dua kondisi lainnya belum diimplementasikan.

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
- dokumentasi teknis.

Belum dikerjakan:

- fitur metadata dan CountVectorizer,
- cosine similarity formal untuk kedua pipeline,
- fusion `alpha`,
- recommendation engine,
- ground truth dan metrik evaluasi,
- eksperimen tujuh nilai `alpha`.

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

    style H fill:#f5f5f5,stroke:#999
    style I fill:#f5f5f5,stroke:#999
    style J fill:#f5f5f5,stroke:#999
    style K fill:#f5f5f5,stroke:#999
    style M fill:#f5f5f5,stroke:#999
    style N fill:#f5f5f5,stroke:#999
    style O fill:#f5f5f5,stroke:#999
```

Bagian abu-abu belum diimplementasikan. Phase 3 berhenti pada embedding
dataset pemodelan, lalu menghasilkan tabel top-K dan audit teks kembar sebagai
output analisis. Tabel top-K dan audit duplicate bukan bagian dari matriks
fitur yang dipakai fusion.

### 5.2 Alur Phase 3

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

| Spesifikasi | Nilai |
|---|---|
| Checkpoint | `sentence-transformers/multi-qa-distilbert-cos-v1` |
| Arsitektur | SBERT |
| Backbone | DistilBERT |
| Jumlah layer | 6 |
| Hidden size | 768 |
| Attention heads | 12 |
| Dimensi embedding | 768 |
| Pooling | Mean pooling |
| Normalisasi output | Ya, L2 |
| Max input | 512 token |
| Bahasa pada model card | Inggris |
| Fine-tuning | Tidak dilakukan |

Model digunakan sebagai **feature extractor pretrained**. Bobot tidak diubah.
Tidak ada loss, optimizer, atau backpropagation pada pipeline ini.

## 9. Tokenisasi dan Truncation

- Panjang diukur dengan tokenizer model, bukan jumlah kata.
- `truncation=False` dipakai saat audit agar panjang penuh terukur.
- `max_seq_length` dibaca dari konfigurasi model: 512.
- Teks yang melebihi 512 token akan dipotong saat encoding.
- Baseline 396.254 teks memiliki maksimum 782 token; 16 teks melewati 512.
- Dataset pemodelan 386.886 teks memiliki maksimum 370 token; tidak ada teks
  yang melewati 512.
- 356 teks dataset pemodelan melewati 250 token, panjang yang disebut model
  card sebagai rentang training.

Baseline mempertahankan batas 512. Dataset pemodelan tidak memerlukan
truncation karena seluruh teks berada di bawah batas model. Tidak ada perubahan
urutan field atau strategi truncation khusus.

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

Aturan alignment:

> Baris ke-i pada `embeddings.npy` selalu merujuk pada `movie_ids[i]` di
> folder yang sama.

Baseline mengambil ID dari 396.254 film yang memiliki teks. Dataset pemodelan
mengambil ID dari 386.886 film, yang seluruhnya memiliki teks.

## 11. Keputusan dan Rasional

| Keputusan | Alasan | Alternatif | Dampak |
|---|---|---|---|
| Deduplikasi memilih record terlengkap | Mempertahankan metadata terbanyak | `keep="first"` | 2.294 film memakai baris berbeda |
| Film tanpa teks tetap di master | Metadata pipeline masih bisa memakainya | Drop dari master | 33.405 film tetap di master, tetapi tidak masuk dataset pemodelan |
| Label field dipertahankan | Encoder tahu konteks tiap bagian | Gabung tanpa label | Representasi lebih terstruktur |
| Placeholder dianggap kosong | Menghindari noise dari nilai palsu | Biarkan sebagai teks | Empat tagline tidak masuk |
| Tanpa fine-tuning | Fokus penelitian adalah fusion, bukan training encoder | Fine-tuning SBERT | Baseline lebih mudah direproduksi |
| Batas 512 dipertahankan | Mengikuti konfigurasi model | Potong di 250 | Tidak ada teks dataset pemodelan yang terpotong; baseline 16 teks |
| Filter metadata dua syarat | Memastikan kedua jalur punya sinyal | Tanpa filter | 386.886 dari 388.241 film dipertahankan |
| `CAST_LIMIT = 3` | Mengurangi dominasi aktor populer | Semua aktor | Metadata cast lebih ringkas dan seimbang |
| Embedding dinormalisasi | Cosine = dot product | Normalisasi saat query | Perhitungan lebih efisien |

## 12. Asumsi

1. Ketujuh kolom relevan dianggap sama penting dalam pemilihan record.
2. Label `Overview:`, `Tagline:`, dan `Keywords:` cukup memberi konteks kepada
   encoder.
3. Placeholder `none`, `n/a`, dan `-` tidak mengandung informasi.
4. Model pretrained berbahasa Inggris masih dapat memberi sinyal yang berguna
   untuk sebagian teks non-Inggris, tetapi kualitasnya belum terbukti.
5. Dataset pemodelan tidak memiliki teks di atas 512 token, sehingga truncation
   tidak terjadi. Baseline memiliki 16 teks yang terpotong.
6. Teks yang identik menghasilkan embedding identik. Audit duplicate mengukur
   dampaknya pada top-K, tetapi tidak menghapus film dari dataset.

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
  antaranya tidak bermakna.
- Sanity check similarity belum merupakan evaluasi formal.
- Belum ada ground truth dan metrik Precision/Recall/MAP pada tahap ini.

## 14. Reproducibility

Urutan reproduksi Phase 3:

```text
1. Load raw CSV
2. Validate dataset
3. Deduplicate by id
4. Save master Parquet 429.755
5. Build semantic_text baseline
6. Token audit baseline
7. Filter bahasa menjadi 388.241
8. Filter metadata menjadi 386.886
9. Full re-encode dataset pemodelan
10. Verify artifact
11. Build top-K 3.868.860 baris
12. Audit teks kembar
```

Semua parameter penting dicatat di
`artifacts/archive/semantic_baseline/config.json`,
`results/semantic/config.json`, dan
`results/final_dataset/config.json`.
