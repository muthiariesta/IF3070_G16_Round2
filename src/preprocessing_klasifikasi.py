import numpy as np
import pandas as pd

from pipeline import Pipeline
from preprocessing_regresi import Standardizer

KOLOM_MINUS_SATU = ['usia_domain', 'durasi_registrasi_domain', 'lalu_lintas_web', 'peringkat_halaman']


class FixDataErrors:
    def fit(self, df):
        return self

    def transform(self, df):
        df = df.copy()
        df['whois_kosong'] = (df['usia_domain'] == -1).astype(int)
        for col in KOLOM_MINUS_SATU:
            df[col] = df[col].mask(df[col] == -1)

        df['laporan_statistik'] = df['laporan_statistik'].clip(0, 1)
        df['rasio_redirect_eksternal'] = df['rasio_redirect_eksternal'].clip(0, 1)
        return df


class MissingImputer:
    def fit(self, df):
        jumlah_unik = df.nunique()
        self.kolom_biner = jumlah_unik[jumlah_unik <= 2].index.tolist()
        self.median = df.median()
        self.modus = df[self.kolom_biner].mode().iloc[0]
        return self

    def transform(self, df):
        df = df.copy()
        df[self.kolom_biner] = df[self.kolom_biner].fillna(self.modus)
        return df.fillna(self.median)


# log untuk fitur miring: Kuhn & Johnson (2013), Applied Predictive Modeling, bab 3.2
class LogMiring:
    def __init__(self, batas_skew=2):
        self.batas_skew = batas_skew

    def fit(self, df):
        skew = df.skew()
        self.kolom = [c for c in df.columns
                      if df[c].nunique() > 10 and skew[c] > self.batas_skew and df[c].min() >= 0]
        return self

    def transform(self, df):
        df = df.copy()
        df[self.kolom] = np.log1p(df[self.kolom])
        return df


# equal-frequency binning: Han, Kamber & Pei (2012), Data Mining: Concepts and Techniques, bab 3
class Diskretisasi:
    def __init__(self, jumlah_bin=5):
        self.jumlah_bin = jumlah_bin

    def fit(self, df):
        self.batas = {}
        for col in df.columns:
            if df[col].nunique() <= 10:
                continue
            titik = np.linspace(0, 1, self.jumlah_bin + 1)[1:-1]
            self.batas[col] = np.unique(np.quantile(df[col], titik))
        return self

    def transform(self, df):
        df = df.copy()
        for col, batas in self.batas.items():
            df[col] = np.digitize(df[col], batas)
        return df


def buat_pipeline_nb(jumlah_bin=5):
    return Pipeline([
        FixDataErrors(),
        MissingImputer(),
        Diskretisasi(jumlah_bin),
    ])


def buat_pipeline_skala():
    return Pipeline([
        FixDataErrors(),
        MissingImputer(),
        LogMiring(),
        Standardizer(),
    ])
