import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

# Referensi: E. Ferdian, "Data Preparation," IF3170 Inteligensi Artifisial, 2026 (feature selection & PCA);
# R. Tibshirani, "Regression Shrinkage and Selection via the Lasso," J. R. Stat. Soc. B, 1996;
# I. T. Jolliffe, Principal Component Analysis, 2nd ed., Springer, 2002;
# scikit-learn Lasso, https://scikit-learn.org/stable/modules/linear_model.html#lasso


class CorrelationFilter:
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y):
        corr_fitur = X.corr().abs().values
        relevansi = X.corrwith(y).abs().fillna(0).values
        urutan = np.argsort(-relevansi)

        dipilih = []
        for i in urutan:
            if all(corr_fitur[i, j] <= self.threshold for j in dipilih):
                dipilih.append(i)

        self.kolom = [X.columns[i] for i in sorted(dipilih)]
        self.dibuang = [c for c in X.columns if c not in self.kolom]
        return self

    def transform(self, X):
        return X[self.kolom]


class LassoSelector:
    def __init__(self, alpha=None, alphas=(0.003, 0.01, 0.03), cv=5, seed=42, max_iter=5000):
        self.alpha = alpha
        self.alphas = alphas
        self.cv = cv
        self.seed = seed
        self.max_iter = max_iter

    def _pilih_kolom(self, X, y, alpha):
        lasso = Lasso(alpha=alpha, max_iter=self.max_iter).fit(X, y)
        return [c for c, w in zip(X.columns, lasso.coef_) if w != 0]

    def fit(self, X, y):
        if self.alpha is None:
            idx = np.random.RandomState(self.seed).permutation(len(X))
            folds = np.array_split(idx, self.cv)
            self.cv_rmse = {}
            for a in self.alphas:
                skor = []
                for f in folds:
                    trn = np.setdiff1d(idx, f)
                    kolom = self._pilih_kolom(X.iloc[trn], y.iloc[trn], a)
                    skor.append(evaluasi_cepat(X.iloc[trn][kolom], y.iloc[trn],
                                               X.iloc[f][kolom], y.iloc[f])['RMSE'])
                self.cv_rmse[a] = float(np.mean(skor))
            self.alpha_ = min(self.cv_rmse, key=self.cv_rmse.get)
        else:
            self.alpha_ = self.alpha

        self.kolom = self._pilih_kolom(X, y, self.alpha_)
        self.dibuang = [c for c in X.columns if c not in self.kolom]
        return self

    def transform(self, X):
        return X[self.kolom]


class PCA:
    def __init__(self, n_components=0.95):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)

        variansi = S ** 2 / (len(X) - 1)
        self.explained_variance_ratio_ = variansi / variansi.sum()

        if isinstance(self.n_components, float):
            kumulatif = np.cumsum(self.explained_variance_ratio_)
            self.k_ = int(np.searchsorted(kumulatif, self.n_components) + 1)
        else:
            self.k_ = int(self.n_components)

        self.components_ = Vt[:self.k_]
        return self

    def transform(self, X):
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            Z = (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T
        return pd.DataFrame(Z, columns=[f'PC{i + 1}' for i in range(self.k_)],
                            index=getattr(X, 'index', None))


def evaluasi_cepat(X_train, y_train, X_val, y_val):
    A = np.c_[np.ones(len(X_train)), np.asarray(X_train, dtype=float)]
    B = np.c_[np.ones(len(X_val)), np.asarray(X_val, dtype=float)]
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        w, *_ = np.linalg.lstsq(A, np.asarray(y_train, dtype=float), rcond=None)
        pred = B @ w

    y_val = np.asarray(y_val, dtype=float)
    rmse = float(np.sqrt(np.mean((y_val - pred) ** 2)))
    r2 = float(1 - np.sum((y_val - pred) ** 2) / np.sum((y_val - y_val.mean()) ** 2))
    return {'fitur': X_train.shape[1], 'RMSE': rmse, 'R2': r2}
