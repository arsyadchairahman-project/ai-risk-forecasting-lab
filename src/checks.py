"""Pengecek otomatis untuk latihan di setiap lab.

Setiap pengecek mencetak PASS, atau memunculkan AssertionError yang menjelaskan
apa yang salah. Yang dicek adalah sifat jawaban (bentuk, kebocoran data, akurasi
dibanding baseline, kewajaran statistik), bukan satu angka tertentu, jadi cara
lain yang valid tetap bisa lolos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_END = "2023-12-01"
TEST_START = "2024-01-01"


def _ok(name: str) -> None:
    print(f"PASS  {name}")


# ---------------------------------------------------------------- Lab 1 ----

def check_monthly_index(df: pd.DataFrame) -> None:
    assert isinstance(df.index, pd.DatetimeIndex), "Index harus berupa tanggal (DatetimeIndex): pakai kolom 'date'."
    assert df.index.is_monotonic_increasing, "Urutkan index berdasarkan tanggal."
    assert df.index.freqstr in ("MS",), f"Set frekuensi bulanan dengan asfreq('MS'); sekarang: {df.index.freqstr}."
    assert len(df) == 132, f"Seharusnya 132 bulan (2015-01 sampai 2025-12), sekarang {len(df)}."
    _ok("index bulanan")


def check_split(train: pd.Series | pd.DataFrame, test: pd.Series | pd.DataFrame) -> None:
    assert train.index.max() == pd.Timestamp(TRAIN_END), f"Data latih harus berakhir di {TRAIN_END}."
    assert test.index.min() == pd.Timestamp(TEST_START), f"Data uji harus mulai di {TEST_START}."
    assert len(test) == 24, f"Data uji harus berisi 24 bulan, sekarang {len(test)}."
    assert train.index.intersection(test.index).empty, "Data latih dan uji tumpang tindih: itu kebocoran data."
    _ok("pembagian data latih/uji")


def check_metrics(mae, rmse, mape, mase) -> None:
    y = np.array([100.0, 120, 130, 90])
    f = np.array([110.0, 115, 120, 100])
    tr = np.array([80.0, 95, 100, 85, 90, 105, 110, 98, 102, 96, 99, 101, 88, 97])
    assert np.isclose(mae(y, f), 8.75), "MAE: rata-rata dari |y - f|."
    assert np.isclose(rmse(y, f), np.sqrt(np.mean((y - f) ** 2))), "RMSE: akar dari rata-rata kuadrat error."
    assert np.isclose(mape(y, f), np.mean(np.abs((y - f) / y)) * 100), "MAPE: dalam persen, dibagi nilai aktual."
    scale = np.mean(np.abs(tr[12:] - tr[:-12]))
    assert np.isclose(mase(y, f, tr, m=12), np.mean(np.abs(y - f)) / scale), (
        "MASE: MAE dibagi MAE in-sample dari ramalan seasonal naive (lag m) pada data LATIH."
    )
    _ok("metrik error")


def _seasonal_naive(train: pd.Series, h: int, m: int = 12) -> np.ndarray:
    last = train.to_numpy()[-m:]
    return np.array([last[i % m] for i in range(h)])


def check_baselines(train: pd.Series, test: pd.Series, naive_fc, snaive_fc) -> None:
    naive_fc, snaive_fc = np.asarray(naive_fc, float), np.asarray(snaive_fc, float)
    assert naive_fc.shape == (len(test),), "Ramalan naive harus punya satu nilai untuk setiap bulan data uji."
    assert np.allclose(naive_fc, train.iloc[-1]), "Naive: setiap ramalan = nilai terakhir data latih."
    assert np.allclose(snaive_fc, _seasonal_naive(train, len(test))), (
        "Seasonal naive: setiap bulan mengulang bulan yang sama di tahun terakhir data latih."
    )
    _ok("ramalan baseline")


def check_beats_snaive(train: pd.Series, test: pd.Series, fc, label: str = "model", strict: bool = True) -> float:
    fc = np.asarray(fc, float)
    assert fc.shape == (len(test),), f"{label}: panjang ramalan harus sama dengan panjang data uji ({len(test)})."
    assert np.isfinite(fc).all(), f"{label}: ramalan berisi NaN atau inf."
    scale = np.mean(np.abs(train.to_numpy()[12:] - train.to_numpy()[:-12]))
    m_model = np.mean(np.abs(test.to_numpy() - fc)) / scale
    m_snaive = np.mean(np.abs(test.to_numpy() - _seasonal_naive(train, len(test)))) / scale
    print(f"      {label}: MASE {m_model:.3f} vs seasonal naive {m_snaive:.3f}")
    if not strict and m_model >= m_snaive * 0.98:
        print(f"WARN  {label} tidak jelas lebih baik dari seasonal naive. Ini hasil yang sah: jelaskan alasannya di bagian temuan.")
        return m_model
    assert m_model < m_snaive, (
        f"{label} kalah dari seasonal naive. Cek pengaturan trend/seasonal, atau coba transformasi log."
    )
    _ok(f"{label} lebih baik dari seasonal naive")
    return m_model


# ---------------------------------------------------------------- Lab 2 ----

def check_features(make_features, series: pd.Series) -> None:
    X = make_features(series)
    assert isinstance(X, pd.DataFrame), "make_features harus mengembalikan DataFrame."
    need = {"lag_1", "lag_12", "roll_mean_3"}
    assert need <= set(X.columns), f"Kolom fitur yang belum ada: {sorted(need - set(X.columns))}."
    assert X.index.equals(series.index), "Index harus sama dengan series input (baris NaN dibuang nanti, jangan di sini)."
    # Leakage test: changing y at time t must not change any feature at time t.
    t = series.index[60]
    bumped = series.copy()
    bumped.loc[t] = bumped.loc[t] * 10
    X2 = make_features(bumped)
    assert np.allclose(X.loc[t].to_numpy(float), X2.loc[t].to_numpy(float), equal_nan=True), (
        "Kebocoran data: fitur di bulan t memakai nilai bulan t itu sendiri. Shift dulu, baru rolling."
    )
    _ok("fitur tanpa kebocoran data")


def check_backtest(results: pd.DataFrame, min_folds: int = 6) -> None:
    need = {"origin", "date", "horizon", "actual", "forecast"}
    assert need <= set(results.columns), f"Tabel backtest harus punya kolom {sorted(need)}."
    folds = results["origin"].nunique()
    assert folds >= min_folds, f"Pakai minimal {min_folds} titik awal ramalan, sekarang {folds}."
    later = pd.to_datetime(results["date"]) > pd.to_datetime(results["origin"])
    assert later.all(), "Setiap tanggal ramalan harus setelah titik awalnya (bulan terakhir yang dilihat model)."
    assert results["horizon"].min() == 1, "Horizon harus mulai dari 1 (satu bulan ke depan)."
    assert results[["actual", "forecast"]].notna().all().all(), "Tabel backtest masih ada nilai yang kosong."
    _ok(f"rolling-origin backtest ({folds} titik awal)")


def check_interval_coverage(test: pd.Series, lower, upper, nominal: float = 0.8) -> float:
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    assert (upper >= lower).all(), "Batas atas harus >= batas bawah."
    cov = float(np.mean((test.to_numpy() >= lower) & (test.to_numpy() <= upper)))
    print(f"      cakupan aktual {cov:.0%} untuk interval {nominal:.0%}")
    assert nominal - 0.25 <= cov <= 1.0, "Interval terlalu sempit untuk level yang dijanjikan."
    assert np.mean(upper - lower) < 4 * test.std(), "Interval terlalu lebar sampai tidak ada informasinya."
    _ok("cakupan interval prediksi")
    return cov


# ---------------------------------------------------------------- Lab 3 ----

def check_severity_fit(claims: pd.DataFrame, params: dict) -> None:
    for line, g in claims.groupby("line"):
        assert line in params, f"Parameter untuk lini '{line}' belum ada."
        mu, sigma = params[line]
        lx = np.log(g["amount_idr_mn"].to_numpy())
        assert abs(mu - lx.mean()) < 0.05, f"{line}: mu harus rata-rata dari log(amount) (MLE)."
        assert abs(sigma - lx.std()) < 0.05, f"{line}: sigma harus simpangan baku dari log(amount) (MLE)."
    _ok("estimasi severitas lognormal")


def check_frequency_fit(claims: pd.DataFrame, lam_by_month: pd.Series) -> None:
    daily = claims.groupby(pd.to_datetime(claims["date"])).size()
    daily = daily.reindex(pd.date_range("2023-01-01", "2025-12-31"), fill_value=0)
    ref = daily.groupby(daily.index.month).mean()
    assert len(lam_by_month) == 12, "Berikan satu laju Poisson harian per bulan kalender (12 nilai)."
    assert np.allclose(np.asarray(lam_by_month, float), ref.to_numpy(), rtol=0.02), (
        "Laju harian per bulan kalender = rata-rata jumlah klaim per hari di bulan itu (hari tanpa klaim ikut dihitung)."
    )
    _ok("estimasi frekuensi Poisson")


def check_var_es(var_fn, es_fn) -> None:
    rng = np.random.default_rng(0)
    losses = rng.normal(0, 1, 400_000)
    v, e = var_fn(losses, 0.99), es_fn(losses, 0.99)
    assert abs(v - 2.326) < 0.03, "VaR(99%) = persentil ke-99 dari distribusi kerugian."
    assert abs(e - 2.665) < 0.03, "ES(99%) = rata-rata kerugian yang sama dengan atau di atas VaR(99%)."
    _ok("VaR dan expected shortfall")


def check_compound_sim(sim_totals, lam_month: float, mu: float, sigma: float) -> None:
    sim = np.asarray(sim_totals, float)
    assert sim.size >= 10_000, "Pakai minimal 10.000 simulasi."
    mean_th = lam_month * np.exp(mu + sigma**2 / 2)
    var_th = lam_month * np.exp(2 * mu + 2 * sigma**2)
    assert abs(sim.mean() / mean_th - 1) < 0.03, "Rata-rata simulasi harus cocok dengan E[N]E[X] untuk compound Poisson."
    assert abs(sim.var() / var_th - 1) < 0.15, "Varians simulasi harus cocok dengan lambda * E[X^2]."
    _ok("simulasi compound Poisson")


def check_scenarios(breach_prob: dict) -> None:
    need = {"base", "adverse", "severe"}
    assert need <= set(breach_prob), f"Laporkan peluang breach untuk {sorted(need)}."
    b, a, s = (breach_prob[k] for k in ("base", "adverse", "severe"))
    assert all(0 <= p <= 1 for p in (b, a, s)), "Peluang harus di antara 0 dan 1."
    assert b <= a <= s, "Stres tidak boleh menurunkan peluang breach: base <= adverse <= severe."
    assert s > b, "Skenario severe harus jelas lebih buruk dari base. Stresnya sudah diterapkan?"
    _ok("urutan skenario")


# ---------------------------------------------------------------- Lab 0 ----

def _prem_ref() -> pd.Series:
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "insurer_monthly.csv"
    return pd.read_csv(p, parse_dates=["date"]).set_index("date")["premium"].asfreq("MS")


def check_w_series(prem: pd.Series) -> None:
    assert isinstance(prem, pd.Series), "prem harus Series (satu kolom), bukan DataFrame (tabel). Ambil kolomnya dengan ['premium'] (kurung siku satu)."
    assert isinstance(prem.index, pd.DatetimeIndex), "Index harus berupa tanggal: pakai parse_dates dan jadikan 'date' sebagai index."
    assert prem.index.freqstr == "MS", "Set frekuensi bulanan dengan .asfreq('MS')."
    assert prem.equals(_prem_ref()), "Nilainya beda dengan kolom 'premium'. Kolom yang diambil sudah benar?"
    _ok("Series dengan index tanggal")


def check_w_slice(p2020: pd.Series, last6: pd.Series) -> None:
    ref = _prem_ref()
    assert p2020.equals(ref["2020"]), "p2020: semua 12 bulan di 2020. Coba prem['2020'] atau prem['2020-01-01':'2020-12-01']."
    assert last6.equals(ref.iloc[-6:]), "last6: 6 baris terakhir. Ini berdasarkan posisi, jadi pakai .iloc."
    _ok("memotong data")


def check_w_shift(prev_month: pd.Series, yoy_pct: pd.Series) -> None:
    ref = _prem_ref()
    assert prev_month.equals(ref.shift(1)), "prev_month: setiap baris berisi nilai bulan sebelumnya (shift 1)."
    exp = (ref / ref.shift(12) - 1) * 100
    assert np.allclose(yoy_pct.to_numpy(float), exp.to_numpy(float), equal_nan=True), (
        "yoy_pct: (bulan ini / bulan yang sama tahun lalu - 1) * 100. Bulan yang sama tahun lalu = shift(12)."
    )
    assert yoy_pct.iloc[:12].isna().all(), "12 bulan pertama tidak punya data tahun lalu: nilainya harus NaN."
    _ok("shift dan pertumbuhan tahunan")


def check_w_rolling(ma3_past: pd.Series) -> None:
    ref = _prem_ref()
    exp = ref.shift(1).rolling(3).mean()
    if np.allclose(ma3_past.to_numpy(float), ref.rolling(3).mean().to_numpy(float), equal_nan=True):
        raise AssertionError("Rata-rata ini masih memasukkan bulan itu sendiri. Shift 1 dulu, baru rolling.")
    assert np.allclose(ma3_past.to_numpy(float), exp.to_numpy(float), equal_nan=True), (
        "ma3_past: rata-rata 3 bulan SEBELUM setiap bulan."
    )
    _ok("rata-rata bergerak dari masa lalu saja")


def check_w_aggregate(annual: pd.Series, by_month: pd.Series) -> None:
    ref = _prem_ref()
    assert len(annual) == 11, "annual: satu total per tahun, 2015 sampai 2025 (11 nilai)."
    assert np.allclose(annual.to_numpy(float), ref.groupby(ref.index.year).sum().to_numpy()), "annual: jumlah premi per tahun."
    assert len(by_month) == 12, "by_month: satu nilai per bulan kalender (12)."
    assert np.allclose(by_month.to_numpy(float), ref.groupby(ref.index.month).mean().to_numpy()), (
        "by_month: rata-rata premi untuk setiap bulan kalender dari semua tahun."
    )
    _ok("agregasi")


def check_w_append(append_next) -> None:
    s = _prem_ref().iloc[:5]
    out = append_next(s, 99.0)
    assert len(out) == 6 and len(s) == 5, "Kembalikan series BARU yang lebih panjang satu baris; series input jangan diubah."
    assert out.index[-1] == pd.Timestamp("2015-06-01"), "Index baru harus bulan setelah bulan terakhir."
    assert out.iloc[-1] == 99.0, "Nilai baru harus sama dengan nilai yang dimasukkan."
    _ok("menambah bulan berikutnya")


def check_w_grow(grow) -> None:
    s = _prem_ref().iloc[:12]
    out = grow(s, 0.01, 3)
    assert len(out) == 15, "Tambahkan h bulan ke series input."
    exp = s.iloc[-1] * 1.01 ** np.arange(1, 4)
    assert np.allclose(out.iloc[-3:].to_numpy(), exp), "Setiap bulan baru = nilai sebelumnya * (1 + rate), dibuat satu per satu."
    assert out.index[-1] == pd.Timestamp("2016-03-01"), "Tanggalnya harus berlanjut per bulan."
    _ok("loop rekursif")


def check_w_poisson(counts, share_zero: float) -> None:
    counts = np.asarray(counts)
    assert counts.shape == (100_000,), "Ambil tepat 100.000 angka dalam satu perintah, tanpa loop."
    assert abs(counts.mean() - 3) < 0.03, "Pakai Poisson dengan rata-rata 3."
    assert abs(share_zero - (counts == 0).mean()) < 1e-12, "share_zero: proporsi angka yang bernilai 0 (rata-rata boolean)."
    assert abs(share_zero - np.exp(-3)) < 0.005, "Harusnya mendekati exp(-3) = 0,0498."
    _ok("simulasi Poisson tanpa loop")


def check_w_group_sum(sum_by_group) -> None:
    assert np.allclose(sum_by_group(np.array([2, 0, 3]), np.array([10.0, 20, 30, 40, 50])), [30, 0, 120]), (
        "Counts [2,0,3] membagi amounts jadi kelompok [10,20], [], [30,40,50]."
    )
    rng = np.random.default_rng(1)
    c = rng.poisson(4, 1000)
    a = rng.random(c.sum())
    ref = np.array([x.sum() for x in np.split(a, np.cumsum(c)[:-1])])
    assert np.allclose(sum_by_group(c, a), ref), "Salah di kasus acak. Cek kelompok yang anggotanya nol."
    _ok("jumlah per kelompok (bincount)")


def check_w_tail(q95: float, tail_mean: float, losses) -> None:
    losses = np.asarray(losses)
    assert np.isclose(q95, np.quantile(losses, 0.95)), "q95: persentil ke-95 (np.quantile)."
    assert np.isclose(tail_mean, losses[losses >= q95].mean()), "tail_mean: rata-rata kerugian >= q95 (pakai mask boolean)."
    _ok("kuantil dan rata-rata ekor")
