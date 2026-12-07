# Hybrid Movie Recommender

Content-based movie recommendation menggunakan fitur teks semantik SBERT dan
metadata film. Penelitian ini membandingkan text-only, metadata-only, dan
hybrid dengan parameter `alpha`.

## Status

Phase 1-3 selesai untuk dataset pemodelan 386.886 film:

- audit dataset dan deduplikasi ID,
- pembentukan `semantic_text`,
- audit panjang token,
- encoding SBERT 386.886 x 768,
- verifikasi artifact dan spot check similarity,
- tabel top-K 3.868.860 baris,
- audit teks kembar dan dampaknya pada top-K.

Phase 4-8 belum diimplementasikan:

- fitur metadata dan CountVectorizer,
- cosine similarity jalur metadata,
- late fusion `alpha`,
- recommendation engine,
- ground truth dan metrik evaluasi.

## Requirement

- Python 3.11
- uv
- GPU NVIDIA opsional; encoding dapat berjalan di CPU

## Setup

```powershell
uv sync
```

## Dataset

Letakkan dataset mentah di:

```text
data/raw/TMDB  IMDB Movies Dataset.csv
```

Dataset tidak disertakan di repository karena ukurannya besar.

| Tahap | Baris | File |
|---|---:|---|
| Mentah | 443.610 | `data/raw/TMDB  IMDB Movies Dataset.csv` |
| Master setelah deduplikasi | 429.755 | `data/processed/movies.parquet` |
| Dataset eksperimen | 396.254 | `data/processed/movies_experiment.parquet` |
| Final English-only | 388.241 | `data/processed/movies_final.parquet` |
| Dataset pemodelan | 386.886 | `results/final_dataset/movies_modeling.parquet` |

Dataset pemodelan adalah subset 388.241 film yang lolos filter metadata:

- minimal satu token inti dari `genres`, `directors`, `writers`, atau `cast`,
- total token metadata minimal dua,
- `CAST_LIMIT = 3`.

Sebanyak 1.355 film dibuang: 1.053 tanpa token inti dan 302 dengan token
kurang dari dua. Konfigurasi lengkap ada di
`results/final_dataset/config.json`.

## Reproduksi Phase 3

### 1. Baseline 396.254 film (arsip)

Baseline dibuat sebelum filter bahasa dan disimpan sebagai pembanding:

```powershell
uv run python scripts/01_preprocess.py
uv run python scripts/02_generate_sbert_embeddings.py
```

Output:

```text
artifacts/semantic_baseline/semantic_text.parquet
artifacts/semantic_baseline/token_lengths.parquet
artifacts/semantic_baseline/semantic_text_audit.csv
artifacts/semantic_baseline/embeddings.npy
artifacts/semantic_baseline/movie_ids.npy
artifacts/semantic_baseline/config.json
```

Baseline aktif dibaca dari `artifacts/archive/semantic_baseline/`. Script 01
dan 02 adalah jalur baseline lama dan tidak dijalankan pada pipeline aktif.

### 2. Dataset pemodelan 386.886 film (aktif)

Encoding ulang penuh dijalankan dari notebook:

```text
notebooks/03_semantic_feature.ipynb
```

Output:

```text
results/semantic/embeddings.npy
results/semantic/movie_ids.npy
results/semantic/semantic_text.parquet
results/semantic/token_lengths.parquet
results/semantic/config.json
```

Encoding memakai model pretrained yang sama, tanpa fine-tuning. Pada RTX 3050
4 GB, proses ini memakan waktu sekitar 20,5 menit dengan batch size 32.

Setelah artifact tersimpan, tiga flag di notebook diubah menjadi `False` supaya
`Run All` tidak mengulang encoding dan top-K:

```python
RUN_ENCODE = False
RUN_BUILD_TOP10 = False
RUN_MERGE_TOP10 = False
```

### 3. Verifikasi artifact

```powershell
uv run python scripts/03_verify_embeddings.py final
uv run python scripts/03_verify_embeddings.py baseline
```

`final` memeriksa `results/semantic/` untuk 386.886 film. `baseline` memeriksa
`artifacts/archive/semantic_baseline/` untuk 396.254 film. Script ini tidak
melakukan encoding ulang.

### 4. Tabel top-K seluruh film

```powershell
uv run python scripts/05_build_topk_pairs.py
```

Menghitung cosine similarity untuk seluruh 386.886 film dan menyimpan 10
rekomendasi teratas per film, total 3.868.860 baris. Matriks skor penuh
berukuran sekitar 558 GB, sehingga perhitungan dilakukan per blok.

Output:

```text
results/recommendations/semantic_all_top10_raw.csv
results/recommendations/semantic_all_top10.csv
```

Tanpa `--force`, script berhenti kalau file keluaran sudah ada.

### 5. Audit teks kembar

```powershell
uv run python scripts/06_audit_duplicate_text.py
```

Script memuat kolom teks satu per satu untuk menjaga pemakaian RAM, lalu
mengukur dampaknya pada tabel top-K. Output:

```text
results/semantic_duplicate_audit.csv
results/semantic_duplicate_summary.csv
results/semantic_duplicate_length_profile.csv
results/semantic_duplicate_largest_groups.csv
```

## Struktur Artifact

| Folder | Isi | Baris |
|---|---|---:|
| `artifacts/archive/semantic_baseline/` | Baseline sebelum filter bahasa (arsip) | 396.254 |
| `results/semantic/` | Embedding dataset pemodelan | 386.886 |
| `results/final_dataset/` | Dataset pemodelan dan audit token metadata | 386.886 |
| `results/recommendations/` | Tabel top-K | 3.868.860 |

File besar tidak di-commit. `.gitignore` mencakup embedding, parquet dataset,
top-K CSV, dan folder arsip.

## Test

```powershell
uv run pytest -q
```

Hasil terakhir: 32 passed.

## Struktur

```text
src/movie_recommender/   kode pipeline
scripts/                 entry point reproducible
notebooks/               eksplorasi dan analisis
docs/                    dokumentasi metodologi
artifacts/               hasil generate (tidak semua di-commit)
results/                 tabel dan contoh hasil
data/raw/                dataset mentah (diabaikan Git)
data/processed/          dataset olahan (diabaikan Git)
```

## Dokumentasi

- `docs/dataset_dictionary.md` - struktur dan kualitas dataset
- `docs/research_design.md` - desain penelitian dan keputusan metodologis
- `docs/experiment_log.md` - catatan eksekusi Phase 3

## Keterbatasan

- Model SBERT yang dipakai berfokus pada bahasa Inggris.
- Master dataset memiliki 33.501 film tanpa `semantic_text`. Film-film itu
  tidak masuk dataset pemodelan 386.886.
- Sebanyak 2.872 film berbagi `semantic_text` dengan film lain. Dampaknya
  73.702 baris top-K atau 1,91 persen.
- Sebagian pasangan memiliki skor identik, sehingga urutan peringkat di
  antaranya tidak bermakna.
- Belum ada evaluasi formal Precision/Recall/MAP pada Phase 3.
