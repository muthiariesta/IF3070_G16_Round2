import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

# 1) CROSS-VALIDATION
def buat_fold(n_data, jumlah_fold=5, seed=42):
    # acak nomor baris, lalu bagi rata jadi beberapa kelompok (fold)
    rng = np.random.default_rng(seed)
    nomor = np.arange(n_data)
    rng.shuffle(nomor)
    return np.array_split(nomor, jumlah_fold)

# Catatan pemakaian: seed di sini dipakai untuk mengacak pembagian fold, bukan
# untuk model. Parameter model dikirim lewat **params, sehingga 'seed' tidak
# boleh ikut dimasukkan ke sana agar tidak bentrok dengan argumen ini.
def cross_validate(model_class, X, y, metric, jumlah_fold=5, seed=42, **params):
    X = np.array(X)
    y = np.array(y)
    fold = buat_fold(len(X), jumlah_fold, seed)
    skor = []

    for i in range(jumlah_fold):
        nomor_uji = fold[i]  # fold ke-i jadi data uji
        nomor_latih = np.concatenate([fold[j] for j in range(jumlah_fold) if j != i])

        model = model_class(**params)  # buat model baru tiap putaran
        model.fit(X[nomor_latih], y[nomor_latih])
        tebakan = model.predict(X[nomor_uji])
        skor.append(metric(y[nomor_uji], tebakan))

    return np.mean(skor), np.std(skor)

# 2) GRID SEARCH
def grid_search(model_class, X, y, metric, param_grid,
                jumlah_fold=5, lebih_kecil_lebih_baik=True, seed=42):
    nama = list(param_grid.keys())
    hasil = []

    for nilai in product(*param_grid.values()):
        params = dict(zip(nama, nilai))
        rata, std = cross_validate(model_class, X, y, metric,
                                   jumlah_fold, seed, **params)
        baris = dict(params)
        baris["skor_rata"] = rata
        baris["skor_std"] = std
        hasil.append(baris)
        print(params, "->", round(rata, 4))

    tabel = pd.DataFrame(hasil)
    tabel = tabel.sort_values("skor_rata", ascending=lebih_kecil_lebih_baik)
    return tabel.reset_index(drop=True)  # baris paling atas = terbaik

# 3) PLOT REGRESI
def plot_regression(y_true, y_pred, judul="Model", simpan_ke=None):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    residual = y_true - y_pred  # selisih: asli dikurangi tebakan

    fig, kotak = plt.subplots(1, 2, figsize=(11, 4.5))

    # kiri: tebakan vs asli, titik ideal ada di garis merah
    kotak[0].scatter(y_true, y_pred, alpha=0.3, s=10)
    batas = [y_true.min(), y_true.max()]
    kotak[0].plot(batas, batas, color="red")
    kotak[0].set_xlabel("Rating asli")
    kotak[0].set_ylabel("Rating tebakan")
    kotak[0].set_title(f"Predicted vs Actual - {judul}")
    # kanan: residual, idealnya tersebar acak di sekitar garis 0
    kotak[1].scatter(y_pred, residual, alpha=0.3, s=10)
    kotak[1].axhline(0, color="red")
    kotak[1].set_xlabel("Rating tebakan")
    kotak[1].set_ylabel("Residual (asli - tebakan)")
    kotak[1].set_title(f"Residual Plot - {judul}")

    plt.tight_layout()
    if simpan_ke is not None:
        plt.savefig(simpan_ke, dpi=150)
    plt.show()