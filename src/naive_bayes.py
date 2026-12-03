import numpy as np

from base_model import BaseModel

# Laplace smoothing dan hitung dalam log: Manning dkk. (2008), Introduction to Information Retrieval, bab 13.2

class NaiveBayes(BaseModel):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.kelas = np.unique(y)
        self.log_prior = np.log([np.mean(y == c) for c in self.kelas])

        self.log_lik = []
        for j in range(X.shape[1]):
            nilai = np.unique(X[:, j])
            k = len(nilai) + 1
            tabel = {}
            for c in self.kelas:
                kolom = X[y == c, j]
                hitung = {v: np.sum(kolom == v) for v in nilai}
                penyebut = len(kolom) + self.alpha * k
                tabel[c] = {v: np.log((n + self.alpha) / penyebut) for v, n in hitung.items()}
                tabel[c]["tidak_ada"] = np.log(self.alpha / penyebut)
            self.log_lik.append(tabel)
        return self

    def _skor(self, X):
        X = np.array(X)
        skor = np.tile(self.log_prior, (len(X), 1))
        for j, tabel in enumerate(self.log_lik):
            for i, c in enumerate(self.kelas):
                t = tabel[c]
                skor[:, i] += [t.get(v, t["tidak_ada"]) for v in X[:, j]]
        return skor

    def predict_proba(self, X):
        skor = self._skor(X)
        skor -= skor.max(axis=1, keepdims=True)
        peluang = np.exp(skor)
        return peluang / peluang.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.kelas[np.argmax(self._skor(X), axis=1)]
