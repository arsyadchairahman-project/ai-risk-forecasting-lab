# Panduan belajar mandiri

Versi gratis dari workshop TICMI "AI in Risk Management & Financial Forecasting". Isinya disusun ngikutin silabus mereka, pakai data sintetis untuk perusahaan asuransi fiktif. Jadi aman dipublikasikan, nggak ada data ASEI sama sekali.

## Kapan dikerjain

**Setelah SKD (21 Feb 2027).** Jangan dicicil sekarang, itu cuma jadi alasan buat nggak latihan TKP.

Target: 4 minggu plus 2 sampai 3 hari pemanasan, sekitar 6 sampai 8 jam per minggu.

| Minggu | Kerjaan | Hasil |
|---|---|---|
| 0 (2–3 hari) | Lab 0: pemanasan pandas + numpy | Index tanggal, `shift`/`rolling`, loop rekursif, simulasi tanpa loop. Kalau semua PASS tanpa nanya kode, lu siap. |
| 1 | Lab 1: time series | Paham ETS vs SARIMA, tau cara ngukur forecast yang jujur |
| 2 | Lab 2: cashflow forecasting | ML vs statistik, backtest, interval prediksi |
| 3 | Lab 3: simulasi risiko | Monte Carlo likuiditas 3 skenario. Ini bagian paling aktuaria. |
| 4 | Lab 4: dashboard, README, push ke GitHub | Proyek siap ditaruh di portfolio |

## Pemetaan ke silabus TICMI

| Silabus TICMI | Di sini |
|---|---|
| Financial Forecasting dengan AI, Lab 1 Time Series | Lab 1 + Lab 2 (gradient boosting) |
| Cashflow Strategy, Lab 2 Cashflow Forecasting | Lab 2 |
| AI-Powered Risk Management, Lab 3 Risk Scenario | Lab 3 |
| Lab 4 Dashboard | `dashboard/app.py` |
| Market Sentiment Integration | **Nggak dicakup.** Tantangan tambahan opsional, lihat di bawah. |
| Panel, networking, sertifikat | Nggak bisa digantiin. Itu yang beneran lu "beli" kalau ikut workshop-nya. |

## Cara jalanin

**Opsi A, Google Colab (paling gampang, nggak perlu install):**
1. Push folder ini ke GitHub dulu (lihat bagian akhir).
2. Buka colab.research.google.com, pilih File, Open notebook, tab GitHub, lalu cari repo lu.
3. Di sel paling atas tambahin:
   ```
   !git clone https://github.com/USERNAME/ai-risk-forecasting-lab.git
   %cd ai-risk-forecasting-lab
   !python src/generate_data.py
   ```
4. Dashboard Streamlit nggak bisa jalan di Colab. Untuk Lab 4 pakai opsi B.

**Opsi B, laptop sendiri:**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
jupyter lab notebooks/
```

## Cara kerja tiap lab

- Isi sel yang ada tulisan `TODO`. Jalankan sel `check_...` di bawahnya.
- `PASS` artinya jawaban lu masuk akal. Kalau error, pesannya ngasih tau apa yang salah. Baca pesannya dulu sebelum googling.
- `WARN` (di Lab 2) bukan error. Artinya model lu nggak menang lawan baseline, dan itu hasil yang sah. Jelasin alasannya di temuan.
- Pengeceknya ngetes **sifat** jawaban (nggak bocor data masa depan, lebih akurat dari baseline, cocok sama teori), bukan satu angka. Jadi cara lain yang valid juga bisa lolos.
- Tiap lab diakhiri bagian **Findings**. Tulis pakai kata-kata lu sendiri. Itu bahan README dan bahan jawaban interview.

## Aturan biar ini beneran berguna

1. **Jangan minta AI ngerjain TODO-nya.** Boleh nanya konsep ("kenapa SARIMA butuh differencing musiman?") atau minta jelasin error. Kalau kodenya hasil copas, lu nggak bisa jawab waktu interviewer nanya "kenapa pilih model ini?". Saat itu proyek ini malah jadi bumerang.
2. **Solusi lengkap sengaja nggak disertakan.** Semua soal udah gua tes bisa dikerjain dan pengeceknya lolos. Kalau mentok lebih dari 45 menit di satu soal, baru tanya.
3. **Klaim yang jujur di portfolio dan CV:** "Personal project, synthetic data". Jangan ditulis seolah pakai data perusahaan, dan jangan ditulis "AI" kalau isinya cuma gradient boosting. Sebut metodenya apa adanya.

## Tantangan tambahan (opsional)

- **Sentiment:** bikin 200 judul berita sintetis per bulan, skor sentimennya pakai leksikon sederhana, lalu tes apakah skor itu nambah akurasi forecast premi sebagai variabel eksogen di SARIMAX. Kemungkinan besar nggak nambah, dan nunjukin itu dengan jujur juga temuan.
- **Overdispersion:** data frekuensi klaim variansnya lebih besar dari mean. Ganti Poisson pakai Negative Binomial di Lab 3, lalu lihat dampaknya ke peluang breach.
- **Copula:** bikin klaim dan return saham berkorelasi saat stres. Apa yang terjadi di ekor distribusinya?

## Waktu udah selesai

1. Isi semua `[...]` di `README.md` dengan hasil lu sendiri, lalu hapus catatan "Status: in progress".
2. Pastikan gambar di `reports/figures/` ke-commit (README nampilin fan chart-nya).
3. Push ke GitHub.
4. Tambahin ke portfolio sebagai **personal project** dengan 1 kalimat hasil yang konkret, misalnya "SARIMA cut forecast error by X% vs a seasonal baseline; severe-case liquidity breach probability Y%".
