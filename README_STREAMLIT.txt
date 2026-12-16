# INSIGHT RITEL — Promo & Perilaku Belanja

Dashboard Streamlit berbahasa Indonesia untuk pengunjung awam, dengan detail analisis yang tetap tersedia.

## Tidak perlu upload data oleh pengunjung
Ketujuh file Excel disimpan satu folder dengan `streamlit_app.py` di repository GitHub. Aplikasi membaca file-file itu secara otomatis saat dibuka.

File data yang wajib berada di root repository:
- transactions_sample.xlsx
- demographics.xlsx
- campaigns.xlsx
- campaign_descriptions.xlsx
- coupons.xlsx
- coupon_redemptions.xlsx
- promotions_sample.xlsx

## Deploy
1. Upload seluruh isi folder ini ke root repository GitHub (termasuk 7 Excel).
2. Pastikan nama file tepat seperti daftar di atas.
3. Streamlit Community Cloud → Create app.
4. Repository: repository GitHub kamu; Branch: `main`; Main file path: `streamlit_app.py`.
5. Deploy.

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Metode
Preprocessing, household feature engineering, K-Means, Chi-Square, dan model klasifikasi mengikuti notebook Final Project ADS Kelompok 12. Penggabungan transaksi-demografi menggunakan inner join household_id; data model menggunakan 801 rumah tangga; train-test split 80:20, stratify, random_state=42.

Dashboard tidak menyatakan hubungan sebab-akibat. Metrik prediksi ditampilkan sebagai evaluasi model, bukan kepastian perilaku individu.
