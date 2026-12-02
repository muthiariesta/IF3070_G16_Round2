import numpy as np

from base_model import BaseModel

# Tree-Augmented Naive Bayes (TAN): optimasi struktur Naive Bayes.
#
# Naive Bayes mengasumsikan seluruh fitur saling bebas jika kelasnya diketahui.
# Pada data URL phishing asumsi itu dilanggar karena banyak fitur berkorelasi.
# TAN melonggarkannya dengan memberi setiap fitur satu orang tua tambahan selain
# kelas. Orang tua dipilih lewat maximum spanning tree atas conditional mutual
# information antarfitur, sehingga ketergantungan terkuat yang dipertahankan.
#
# Referensi:
# N. Friedman, D. Geiger, dan M. Goldszmidt, "Bayesian Network Classifiers,"
# Machine Learning, vol. 29, hlm. 131-163, 1997.
# https://link.springer.com/article/10.1023/A:1007465528199


def conditional_mutual_information(X, y, i, j, k_i, k_j, n_kelas, alpha=1.0):
    """I(Xi ; Xj | C) dari tabel kontingensi, dengan Laplace smoothing."""
    tabel = np.zeros((n_kelas, k_i, k_j))
    for c in range(n_kelas):
        baris = (y == c)
        np.add.at(tabel[c], (X[baris, i], X[baris, j]), 1)

    tabel += alpha
    p_cij = tabel / tabel.sum()
    p_c = p_cij.sum(axis=(1, 2), keepdims=True)
    p_ci = p_cij.sum(axis=2, keepdims=True)
    p_cj = p_cij.sum(axis=1, keepdims=True)

    with np.errstate(divide='ignore', invalid='ignore'):
        suku = p_cij * np.log((p_cij * p_c) / (p_ci * p_cj))
    return np.nansum(suku)


class TAN(BaseModel):
    """Naive Bayes dengan satu orang tua tambahan per fitur. Input harus diskret."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def _bangun_pohon(self, bobot):
        # Maximum spanning tree dengan algoritma Prim. Fitur ke-0 jadi akar,
        # setiap fitur lain mendapat tepat satu orang tua sehingga tidak ada siklus.
        d = len(bobot)
        dalam = np.zeros(d, dtype=bool)
        dalam[0] = True
        parent = -np.ones(d, dtype=int)
        terbaik = bobot[0].copy()
        asal = np.zeros(d, dtype=int)

        for _ in range(d - 1):
            kandidat = np.where(~dalam)[0]
            v = kandidat[np.argmax(terbaik[kandidat])]
            dalam[v] = True
            parent[v] = asal[v]

            perbarui = (~dalam) & (bobot[v] > terbaik)
            terbaik[perbarui] = bobot[v][perbarui]
            asal[perbarui] = v
        return parent

    def fit(self, X, y):
        X = np.asarray(X, dtype=int)
        y = np.asarray(y, dtype=int)
        n, d = X.shape

        self.kelas_ = np.unique(y)
        n_kelas = len(self.kelas_)
        self.n_kategori_ = X.max(axis=0) + 1

        # 1) bobot tiap pasangan fitur
        bobot = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                nilai = conditional_mutual_information(
                    X, y, i, j, self.n_kategori_[i], self.n_kategori_[j], n_kelas)
                bobot[i, j] = bobot[j, i] = nilai
        self.bobot_ = bobot

        # 2) struktur pohon
        self.parent_ = self._bangun_pohon(bobot)

        # 3) parameter: P(c) dan P(xi | parent(xi), c)
        self.log_prior_ = np.log(np.array([(y == c).mean() for c in self.kelas_]))
        self.log_lik_ = []
        for i in range(d):
            p = self.parent_[i]
            k_parent = 1 if p < 0 else self.n_kategori_[p]
            tabel = np.full((n_kelas, k_parent, self.n_kategori_[i]), self.alpha, dtype=float)
            for c in range(n_kelas):
                baris = (y == c)
                idx_parent = np.zeros(baris.sum(), dtype=int) if p < 0 else X[baris, p]
                np.add.at(tabel[c], (idx_parent, X[baris, i]), 1)
            self.log_lik_.append(np.log(tabel / tabel.sum(axis=2, keepdims=True)))
        return self

    def _skor(self, X):
        X = np.asarray(X, dtype=int)
        skor = np.tile(self.log_prior_, (len(X), 1))
        for i, log_tabel in enumerate(self.log_lik_):
            p = self.parent_[i]
            # nilai di luar rentang data latih dijepit ke kategori terdekat
            x_i = np.clip(X[:, i], 0, self.n_kategori_[i] - 1)
            x_p = (np.zeros(len(X), dtype=int) if p < 0
                   else np.clip(X[:, p], 0, self.n_kategori_[p] - 1))
            for c in range(len(self.kelas_)):
                skor[:, c] += log_tabel[c][x_p, x_i]
        return skor

    def predict_proba(self, X):
        skor = self._skor(X)
        skor -= skor.max(axis=1, keepdims=True)
        peluang = np.exp(skor)
        return peluang / peluang.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.kelas_[np.argmax(self._skor(X), axis=1)]

    def daftar_sisi(self, nama_fitur=None):
        """Pasangan (orang tua, anak) beserta bobotnya, untuk menggambar grafnya."""
        sisi = []
        for anak, ortu in enumerate(self.parent_):
            if ortu < 0:
                continue
            a = nama_fitur[anak] if nama_fitur is not None else anak
            o = nama_fitur[ortu] if nama_fitur is not None else ortu
            sisi.append((o, a, self.bobot_[ortu, anak]))
        return sorted(sisi, key=lambda s: -s[2])
