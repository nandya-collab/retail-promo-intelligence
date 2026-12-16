# Retail Promotion Intelligence — Streamlit

Dashboard interaktif untuk Final Project ADS Kelompok 12. Tema visual: putih, abu-abu muda, dan navy netral.

## 1. File yang dibutuhkan
Letakkan `streamlit_app.py`, `requirements.txt`, dan tujuh file Excel berikut pada root repository GitHub yang sama:

- `transactions_sample.xlsx`
- `demographics.xlsx`
- `campaigns.xlsx`
- `campaign_descriptions.xlsx`
- `coupons.xlsx`
- `coupon_redemptions.xlsx`
- `promotions_sample.xlsx`

Aplikasi juga menerima file Excel melalui uploader di sidebar. Nama file dengan suffix duplikat seperti `(1)` atau `(2)` tetap dikenali.

## 2. Deploy ke Streamlit Community Cloud
1. Upload/commit `streamlit_app.py`, `requirements.txt`, dan tujuh file Excel ke repository GitHub.
2. Pastikan branch yang dipilih benar (misalnya `main`).
3. Main file path: `streamlit_app.py`.
4. Klik Deploy.

## 3. Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 4. Alur analisis yang direplikasi dari notebook
- Membersihkan duplikasi pada tujuh tabel; mengisi `home_ownership` dan `marital_status` yang kosong dengan `Unknown`.
- Inner join Transactions dan Demographics berdasarkan `household_id`.
- Feature engineering waktu dan diskon.
- Agregasi fitur household, jumlah campaign, dan konversi demografi numerik.
- K-Means 3 cluster (`random_state=42`, `n_init=10`), PCA, redemption profile, Chi-Square dan Cramér's V.
- Model Logistic Regression, Decision Tree, dan Random Forest menggunakan stratified 80:20 split (`random_state=42`) dan parameter sesuai notebook.
- Campaign/coupon enrichment dan pencocokan Promotions berdasarkan `product_id`, `store_id`, `week`.

## 5. Catatan interpretasi
- Analisis transaksi mengikuti inner join dengan data demografi, sehingga hanya household yang memiliki demografi lengkap yang masuk ke EDA.
- Target redemption pada model adalah indikator household pernah muncul di tabel Coupon Redemptions.
- Promotions dicocokkan menggunakan `product_id + store_id + week`; jumlah kecocokan ditampilkan apa adanya dan tidak ditafsirkan sebagai dampak kausal.
- Filter tanggal, hari, dan store berlaku pada halaman transaksi. Segmentasi dan evaluasi model direproduksi pada basis data household sesuai notebook.
