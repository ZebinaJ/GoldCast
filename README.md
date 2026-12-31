# GoldCast

**GoldCast** adalah repositori penelitian dan prototipe aplikasi web berbasis Streamlit untuk tugas akhir skripsi berjudul *"Analisis Komparatif Model ARIMAX, SARIMAX, dan Prophet dalam Prediksi Harga Emas Berbasis Variabel Makroekonomi"* (Program Studi Sains Data, Fakultas Teknologi dan Desain, Universitas Bunda Mulia).

Penelitian ini membandingkan kinerja model **ARIMAX**, **SARIMAX**, dan **Prophet** terhadap dua pembanding dasar (**Naive Baseline** dan **ARIMA Univariat**) dalam memprediksi harga penutupan emas harian (*Gold Futures* COMEX, `GC=F`) bersyarat pada indikator makroekonomi hari yang sama (*nowcasting*, $H = 1$), yaitu *US Dollar Index* (**DXY**), *CBOE Volatility Index* (**VIX**), dan *US 10-Year Treasury Yield* (**TNX**).

---

## Ringkasan Metodologi dan Hasil Utama

- **Dataset Terkunci (4 Januari 2016 - 19 November 2026; $N = 2.744$ hari perdagangan):**
  - **Fase 1 ($n = 2.635$):** Dibagi secara kronologis 80:20 menjadi Data Latih ($n = 2.108$; 4 Januari 2016 - 15 Mei 2024) dan Data Uji ($n = 527$; 16 Mei 2024 - 17 Juni 2026). Seluruh uji prasyarat (ADF, VIF, korelasi Pearson), seleksi orde BIC, dan normalisasi `RobustScaler` dilakukan murni pada Data Latih Fase 1 untuk mencegah kebocoran data (*data leakage*).
  - **Hold-out Fase 2 ($n = 109$):** Pengujian kestabilan pada data baru periode 18 Juni 2026 - 19 November 2026 dengan orde dan *hyperparameter* terkunci.
- **Seleksi Model dan Penolakan Musiman Mingguan:** Seleksi otomatis berbasis BIC tanpa *drift* ($c = 0$) menolak komponen musiman mingguan ($m = 5$), sehingga `SARIMAX(0,1,1)(0,0,0,5)` mengerucut identik dengan `ARIMAX(0,1,1)` (`BIC = 17.030,92`), jauh lebih rendah dibandingkan `ARIMA(0,1,0)` univariat (`BIC = 17.518,18`).
- **Model Terpilih (*Parsimony*):** Karena variabel `VIX` tidak berpengaruh signifikan secara statistik pada data latih ($p = 0,6492$) dan penghapusannya menurunkan BIC menjadi `17.023,79` dengan akurasi luar-sampel yang praktis setara, spesifikasi ringkas **ARIMAX(0,1,1) dua variabel (`DXY` dan `TNX`)** ditetapkan sebagai model terpilih dan diimplementasikan ke dalam prototipe aplikasi web `app/app.py`.

### Ringkasan Evaluasi Luar-Sampel (*Walk-Forward Expanding Window*)

| Fase Evaluasi | Model | MAE (USD) | RMSE (USD) | MAPE (%) | $R^2$ | Uji DM vs Naive | *White Noise* (Ljung-Box) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Data Uji Fase 1** ($n = 527$) | Naive Baseline / ARIMA(0,1,0) Univariat | 38,31 | 60,61 | 1,04 | 0,9951 | Pembanding | Terpenuhi ($p = 0,1682$) |
| | ARIMAX(0,1,1) 3 Variabel / SARIMAX(0,1,1)(0,0,0,5) | 36,68 | 58,89 | 0,99 | 0,9954 | Signifikan ($p < 0,001$) | Terpenuhi ($p = 0,1109$) |
| | **ARIMAX(0,1,1) 2 Variabel (`DXY`, `TNX`)** | **36,67** | **58,89** | **0,99** | **0,9954** | **Signifikan ($p < 0,001$)** | **Terpenuhi ($p = 0,1104$)** |
| | Prophet (Optimasi Optuna + Penjangkaran Harian) | 37,02 | 60,41 | 1,01 | 0,9951 | Tidak signifikan ($p = 0,8820$) | Tidak terpenuhi ($p = 0,0059$) |
| **Hold-out Fase 2** ($n = 109$) | Naive Baseline / ARIMA(0,1,0) Univariat | 46,11 | 60,06 | 1,10 | 0,9176 | Pembanding | Terpenuhi ($p = 0,9737$) |
| | ARIMAX(0,1,1) 3 Variabel / SARIMAX(0,1,1)(0,0,0,5) | 43,75 | 56,90 | 1,04 | 0,9260 | Signifikan ($p < 0,001$) | Terpenuhi ($p = 0,9800$) |
| | **ARIMAX(0,1,1) 2 Variabel (`DXY`, `TNX`)** | **43,87** | **57,10** | **1,05** | **0,9255** | **Signifikan ($p < 0,001$)** | **Terpenuhi ($p = 0,9837$)** |
| | Prophet (Optimasi Optuna + Penjangkaran Harian) | 45,14 | 59,26 | 1,08 | 0,9198 | Tidak signifikan ($p = 0,6920$) | Terpenuhi ($p = 0,9958$) |

---

## Struktur Proyek

```text
GoldCast/
├── app/
│   └── app.py                                 # Prototipe web Streamlit (ARIMAX(0,1,1) 2 Variabel)
├── data/
│   ├── raw_market_data_full.csv               # Data mentah Yahoo Finance (<= 19 Nov 2026)
│   ├── merged_imputed_data.csv                # Dataset bersih Fase 1 (n = 2.635; forward-fill)
│   └── retraining_stream_post_20260617.csv    # Dataset bersih Hold-out Fase 2 (n = 109)
├── figures/
│   ├── eda/                                   # Grafik eksplorasi data, korelasi, dan ACF/PACF
│   └── evaluation/                            # Grafik prediksi dan diagnostik residual
├── models/
│   └── robust_scaler_80_20.pkl                # RobustScaler dari Data Latih Fase 1
├── notebooks/
│   ├── 01_EDA_exploratory_data_analysis.ipynb # Eksplorasi data dan uji prasyarat (ADF, VIF)
│   ├── 02_gold_prediction_pipeline.ipynb      # Pipeline pelatihan, walk-forward, dan evaluasi model
│   └── 03_live_demo_retraining.ipynb          # Demonstrasi pelatihan ulang data pasar terkini
├── src/
│   ├── __init__.py
│   ├── data_loader.py                         # Penarikan data Yahoo Finance
│   ├── preprocessing.py                       # Pembagian data kronologis & RobustScaler
│   ├── models_h1.py                           # Model Naive, ARIMAX, SARIMAX, Prophet, & Optuna
│   └── evaluation.py                          # Metrik MAE/RMSE/MAPE/R2, uji DM, DW, & Ljung-Box
├── requirements.txt                           # Versi pustaka Python terkunci
└── README.md                                  # Panduan replikasi dan penafian akademis
```

---

## Panduan Menjalankan Proyek

### 1. Lingkungan Komputasi

Diuji pada **Python 3.12.2** (Windows 11 AMD64) dengan `random seed = 42`.

```bash
pip install -r requirements.txt
```

### 2. Menjalankan Eksperimen Notebook

Jalankan notebook secara berurutan dari direktori utama proyek:

1. `notebooks/01_EDA_exploratory_data_analysis.ipynb` — Eksplorasi data, korelasi Pearson, uji stasioneritas ADF, dan uji multikolinearitas VIF murni pada data latih.
2. `notebooks/02_gold_prediction_pipeline.ipynb` — Pelatihan model, evaluasi *walk-forward* Fase 1 dan Fase 2, uji *Diebold-Mariano*, dan diagnostik autokorelasi residual (*Durbin-Watson* dan *Ljung-Box*).
3. `notebooks/03_live_demo_retraining.ipynb` — Demonstrasi pelatihan ulang model terpilih `ARIMAX(0,1,1)` dua variabel menggunakan data terbaru dari Yahoo Finance.

### 3. Menjalankan Prototipe Aplikasi Web Streamlit

```bash
streamlit run app/app.py
```

Aplikasi satu halaman akan terbuka di `http://localhost:8501`, menampilkan pilihan sumber data (Yahoo Finance daring maupun arsip penelitian luring), empat kartu ringkasan metrik utama, grafik interaktif Plotly harga aktual terhadap prediksi *walk-forward* `ARIMAX(0,1,1)`, serta keterangan penafian akademis.

---

## Penafian (*Disclaimer*)

Seluruh data berasal dari pasar publik Yahoo Finance (`GC=F`, `DX-Y.NYB`, `^VIX`, `^TNX`). Karena pemodelan menggunakan indikator makroekonomi pada hari yang sama (*nowcasting*) tanpa memperhitungkan biaya transaksi maupun selisih *bid-ask*, **seluruh keluaran proyek ini ditujukan sepenuhnya untuk keperluan akademis dan edukasi, bukan merupakan nasihat keuangan maupun rekomendasi investasi.**

## Penulis

**Zebina Jhon** (NIM 36230028)  
Program Studi Sains Data, Fakultas Teknologi dan Desain  
Universitas Bunda Mulia, Jakarta (2026)