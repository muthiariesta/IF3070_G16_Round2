import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from pipeline import Pipeline
from preprocessing_klasifikasi import FixDataErrors, MissingImputer, LogMiring
from preprocessing_regresi import Standardizer

# Referensi: scikit-learn SplineTransformer
# (https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html);
# T. Hastie, R. Tibshirani, J. Friedman, The Elements of Statistical Learning, 2nd ed., bab 5 (Basis Expansions).


class FiturSpline:
    def __init__(self, n_knots=8, degree=3, batas_unik=10):
        self.n_knots = n_knots
        self.degree = degree
        self.batas_unik = batas_unik

    def fit(self, df):
        self.kolom_kontinu = [c for c in df.columns if df[c].nunique() > self.batas_unik]
        self.kolom_lain = [c for c in df.columns if c not in self.kolom_kontinu]
        self.spline = SplineTransformer(n_knots=self.n_knots, degree=self.degree, knots='quantile')
        self.spline.fit(df[self.kolom_kontinu])
        self.nama_spline = list(self.spline.get_feature_names_out(self.kolom_kontinu))
        return self

    def transform(self, df):
        basis = pd.DataFrame(self.spline.transform(df[self.kolom_kontinu]),
                             columns=self.nama_spline, index=df.index)
        return pd.concat([basis, df[self.kolom_lain]], axis=1)


def buat_pipeline_spline(n_knots=8):
    return Pipeline([
        FixDataErrors(),
        MissingImputer(),
        LogMiring(),
        FiturSpline(n_knots=n_knots),
        Standardizer(),
    ])
