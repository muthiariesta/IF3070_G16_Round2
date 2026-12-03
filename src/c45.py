import numpy as np
from base_model import BaseModel

# Referensi:
# [1] IF3070 Dasar Inteligensi Artifisial 2026/2027, Materi 10: Decision Tree Learning.
# [2] Provost, F., & Domingos, P. (2003). Tree induction for probability-based ranking. Machine Learning, 52(3), 199-215.
# [3] Quinlan, J. R. (1987). Simplifying decision trees. International Journal of Man-Machine Studies, 27(3), 221-234.

def entropy(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def entropy_rows(counts):
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1
    p = counts / totals
    log_p = np.zeros_like(p)
    positif = p > 0
    log_p[positif] = np.log2(p[positif])
    return -(p * log_p).sum(axis=1)

def gain_ratio(parent_counts, children_counts):
    total = parent_counts.sum()
    if total == 0:
        return 0.0, 0.0

    child_totals = []
    for i in range(len(children_counts)):
        child_totals.append(children_counts[i].sum())
    child_totals = np.array(child_totals)

    remainder = 0.0
    for i in range(len(children_counts)):
        bobot = child_totals[i] / total
        remainder = remainder + bobot * entropy(children_counts[i])

    gain = entropy(parent_counts) - remainder

    split_info = entropy(child_totals)
    if split_info > 0:
        ratio = gain / split_info
    else:
        ratio = 0.0

    return gain, ratio

def best_threshold(x, y, w, n_classes, min_leaf=1):
    known = ~np.isnan(x)
    x_k = x[known]
    y_k = y[known]
    w_k = w[known]

    total_all = w.sum()
    total_known = w_k.sum()
    if total_known == 0:
        return None, 0.0, 0.0
    frac_known = total_known / total_all

    order = np.argsort(x_k, kind='mergesort')
    x_s = x_k[order]
    y_s = y_k[order]
    w_s = w_k[order]

    onehot = np.zeros((len(y_s), n_classes))
    onehot[np.arange(len(y_s)), y_s] = w_s
    left = np.cumsum(onehot, axis=0)
    parent = left[-1]
    right = parent - left

    cand = np.where(x_s[:-1] < x_s[1:])[0]
    if len(cand) == 0:
        return None, 0.0, 0.0

    L = left[cand]
    R = right[cand]
    nL = L.sum(axis=1)
    nR = R.sum(axis=1)
    cukup = (nL >= min_leaf) & (nR >= min_leaf)
    if not cukup.any():
        return None, 0.0, 0.0

    gain = entropy(parent) - (nL * entropy_rows(L) + nR * entropy_rows(R)) / total_known
    gain = frac_known * gain
    gain[~cukup] = -np.inf

    best = np.argmax(gain)
    i = cand[best]
    threshold = (x_s[i] + x_s[i + 1]) / 2

    split_info = entropy(np.array([nL[best], nR[best]]))
    if split_info > 0:
        ratio = gain[best] / split_info
    else:
        ratio = 0.0
    return threshold, gain[best], ratio

class Node:
    def __init__(self, dist):
        self.dist = dist
        self.feature = None
        self.threshold = None
        self.p_kiri = None
        self.kiri = None
        self.kanan = None
        self.anak = None
        self.proporsi = None

class C45(BaseModel):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _ubah_ke_angka(self, X, saat_fit=False):
        X = np.asarray(X, dtype=object)

        if saat_fit:
            self.is_cat_ = np.zeros(X.shape[1], dtype=bool)
            self.kategori_ = {}
            for j in range(X.shape[1]):
                try:
                    X[:, j].astype(float)
                except (ValueError, TypeError):
                    self.is_cat_[j] = True
                    nilai_unik = set()
                    for v in X[:, j]:
                        if isinstance(v, str):
                            nilai_unik.add(v)
                    self.kategori_[j] = sorted(nilai_unik)

        hasil = np.full(X.shape, np.nan)
        for j in range(X.shape[1]):
            if self.is_cat_[j]:
                kode = {}
                for i in range(len(self.kategori_[j])):
                    kode[self.kategori_[j][i]] = i
                for i in range(len(X)):
                    hasil[i, j] = kode.get(X[i, j], np.nan)
            else:
                hasil[:, j] = X[:, j].astype(float)
        return hasil

    def fit(self, X, y):
        X = self._ubah_ke_angka(X, saat_fit=True)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]
        w = np.ones(len(y))
        self.root_ = self._build(X, y_idx, w, depth=0)
        return self

    def _build(self, X, y, w, depth):
        node = Node(np.bincount(y, weights=w, minlength=self.n_classes_))

        if np.count_nonzero(node.dist) <= 1:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if w.sum() < self.min_samples_split:
            return node

        hasil = []
        for j in range(self.n_features_):
            if self.is_cat_[j]:
                gain, ratio = self._split_kategori(X[:, j], y, w)
                thr = 'kategori'
            else:
                thr, gain, ratio = best_threshold(X[:, j], y, w, self.n_classes_, self.min_samples_leaf)
            if thr is not None and gain > 0:
                hasil.append((j, thr, gain, ratio))
        if len(hasil) == 0:
            return node

        rata_gain = np.mean([h[2] for h in hasil])
        best = None
        for j, thr, gain, ratio in hasil:
            if gain >= rata_gain - 1e-9:
                if best is None or ratio > best[3]:
                    best = (j, thr, gain, ratio)

        j = best[0]
        thr = best[1]
        x = X[:, j]
        hilang = np.isnan(x)
        node.feature = j

        if self.is_cat_[j]:
            return self._belah_kategori(node, X, y, w, x, hilang, depth)

        ke_kiri = ~hilang & (x <= thr)
        ke_kanan = ~hilang & (x > thr)
        p_kiri = w[ke_kiri].sum() / (w[ke_kiri].sum() + w[ke_kanan].sum())

        node.threshold = thr
        node.p_kiri = p_kiri

        w_kiri = np.where(hilang, w * p_kiri, w)
        w_kanan = np.where(hilang, w * (1 - p_kiri), w)
        idx_kiri = ke_kiri | hilang
        idx_kanan = ke_kanan | hilang

        node.kiri = self._build(X[idx_kiri], y[idx_kiri], w_kiri[idx_kiri], depth + 1)
        node.kanan = self._build(X[idx_kanan], y[idx_kanan], w_kanan[idx_kanan], depth + 1)
        return node

    def _split_kategori(self, x, y, w):
        diketahui = ~np.isnan(x)
        total_known = w[diketahui].sum()
        if total_known == 0:
            return 0.0, 0.0
        frac_known = total_known / w.sum()

        parent = np.bincount(y[diketahui], weights=w[diketahui], minlength=self.n_classes_)
        children = []
        for kode in np.unique(x[diketahui]):
            cocok = x == kode
            children.append(np.bincount(y[cocok], weights=w[cocok], minlength=self.n_classes_))
        if len(children) < 2:
            return 0.0, 0.0

        gain, ratio = gain_ratio(parent, children)
        return frac_known * gain, frac_known * ratio

    def _belah_kategori(self, node, X, y, w, x, hilang, depth):
        total_known = w[~hilang].sum()
        node.anak = {}
        node.proporsi = {}
        for kode in np.unique(x[~hilang]):
            cocok = x == kode
            p = w[cocok].sum() / total_known
            node.proporsi[kode] = p
            w_cabang = np.where(hilang, w * p, w)
            idx = cocok | hilang
            node.anak[kode] = self._build(X[idx], y[idx], w_cabang[idx], depth + 1)
        return node

    def _proba_satu(self, node, x):
        if node.feature is None:
            return (node.dist + 1) / (node.dist.sum() + self.n_classes_)

        nilai = x[node.feature]

        if node.anak is not None:
            if nilai in node.anak:
                return self._proba_satu(node.anak[nilai], x)
            gabungan = np.zeros(self.n_classes_)
            for kode in node.anak:
                gabungan = gabungan + node.proporsi[kode] * self._proba_satu(node.anak[kode], x)
            return gabungan

        if np.isnan(nilai):
            kiri = self._proba_satu(node.kiri, x)
            kanan = self._proba_satu(node.kanan, x)
            return node.p_kiri * kiri + (1 - node.p_kiri) * kanan

        if nilai <= node.threshold:
            return self._proba_satu(node.kiri, x)
        else:
            return self._proba_satu(node.kanan, x)

    def predict_proba(self, X):
        X = self._ubah_ke_angka(X)
        hasil = np.zeros((len(X), self.n_classes_))
        for i in range(len(X)):
            hasil[i] = self._proba_satu(self.root_, X[i])
        return hasil

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def prune(self, X_val, y_val):
        X_val = self._ubah_ke_angka(X_val)
        y_idx = np.searchsorted(self.classes_, np.asarray(y_val))
        self._prune_node(self.root_, X_val, y_idx)
        return self

    def _anak_dan_data(self, node, X, y):
        x = X[:, node.feature]
        hilang = np.isnan(x)
        pasangan = []
        if node.anak is not None:
            terbesar = max(node.proporsi, key=node.proporsi.get)
            for kode in node.anak:
                lewat = (x == kode)
                if kode == terbesar:
                    lewat = lewat | hilang | ~np.isin(x, list(node.anak.keys()))
                pasangan.append((node.anak[kode], X[lewat], y[lewat]))
        else:
            ke_kiri = (x <= node.threshold)
            if node.p_kiri >= 0.5:
                ke_kiri = ke_kiri | hilang
            pasangan.append((node.kiri, X[ke_kiri], y[ke_kiri]))
            pasangan.append((node.kanan, X[~ke_kiri], y[~ke_kiri]))
        return pasangan

    def _prune_node(self, node, X, y):
        salah_jika_daun = np.sum(y != np.argmax(node.dist))
        if node.feature is None:
            return salah_jika_daun

        salah_subtree = 0
        for anak, X_anak, y_anak in self._anak_dan_data(node, X, y):
            salah_subtree = salah_subtree + self._prune_node(anak, X_anak, y_anak)

        if salah_jika_daun <= salah_subtree:
            node.feature = None
            node.kiri = None
            node.kanan = None
            node.anak = None
            return salah_jika_daun
        return salah_subtree

    def gambar_pohon(self, nama_fitur=None, top_n=3, nama_kelas=None, ukuran=None, simpan_ke=None):
        import matplotlib.pyplot as plt

        if nama_fitur is None:
            nama_fitur = [f'fitur_{j}' for j in range(self.n_features_)]
        if nama_kelas is None:
            nama_kelas = [str(k) for k in self.classes_]

        posisi = {}
        urutan_daun = [0]
        terdalam = [0]

        def anak_dari(node):
            if node.feature is None:
                return []
            if node.anak is not None:
                hasil = []
                for kode in node.anak:
                    hasil.append((self.kategori_[node.feature][int(kode)], node.anak[kode]))
                return hasil
            return [('ya', node.kiri), ('tidak', node.kanan)]

        def atur_posisi(node, kedalaman):
            anak = anak_dari(node) if kedalaman < top_n else []
            if len(anak) == 0:
                x = urutan_daun[0]
                urutan_daun[0] = urutan_daun[0] + 1
            else:
                xs = []
                for _, a in anak:
                    xs.append(atur_posisi(a, kedalaman + 1))
                x = (xs[0] + xs[-1]) / 2
            posisi[id(node)] = (x, -kedalaman)
            terdalam[0] = max(terdalam[0], kedalaman)
            return x

        atur_posisi(self.root_, 0)
        lebar = max(urutan_daun[0], 1)
        if ukuran is None:
            ukuran = (max(8, lebar * 2.2), max(4, (terdalam[0] + 1) * 1.8))

        fig, ax = plt.subplots(figsize=ukuran)

        def teks_node(node, kedalaman):
            jumlah = ', '.join(f'{v:.0f}' for v in node.dist)
            kelas = nama_kelas[int(np.argmax(node.dist))]
            if node.feature is None:
                return f'{kelas}\n[{jumlah}]'
            if kedalaman >= top_n:
                return f'... ({kelas})\n[{jumlah}]'
            if node.anak is not None:
                return f'{nama_fitur[node.feature]}\n[{jumlah}]'
            batas = np.format_float_positional(node.threshold, precision=4, fractional=False, trim='-')
            return f'{nama_fitur[node.feature]} <= {batas}\n[{jumlah}]'

        def gambar(node, kedalaman):
            x, y = posisi[id(node)]
            proporsi = node.dist / node.dist.sum()
            warna = plt.cm.coolwarm(proporsi[-1])
            ax.text(x, y, teks_node(node, kedalaman), ha='center', va='center', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.4', facecolor=warna, edgecolor='gray', alpha=0.9))
            if kedalaman >= top_n:
                return
            for label, a in anak_dari(node):
                xa, ya = posisi[id(a)]
                ax.plot([x, xa], [y - 0.25, ya + 0.25], color='gray', lw=1, zorder=0)
                ax.text((x + xa) / 2, (y + ya) / 2, label, fontsize=7, ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none'))
                gambar(a, kedalaman + 1)

        gambar(self.root_, 0)
        ax.set_xlim(-1, lebar)
        ax.set_ylim(-terdalam[0] - 0.6, 0.6)
        ax.axis('off')
        ax.set_title(f'Pohon C4.5 ({top_n} tingkat teratas, isi node = [{", ".join(nama_kelas)}])')
        plt.tight_layout()
        if simpan_ke is not None:
            plt.savefig(simpan_ke, dpi=120)
        plt.show()