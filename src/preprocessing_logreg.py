import warnings

import pandas as pd

from pipeline import Pipeline
from preprocessing_klasifikasi import FixDataErrors, MissingImputer, LogMiring, Diskretisasi
from preprocessing_regresi import OneHotEncoder, Standardizer


class BinningOneHot:
    def __init__(self, jumlah_bin=10, batas_unik=10):
        self.jumlah_bin = jumlah_bin
        self.batas_unik = batas_unik

    def fit(self, df):
        self.kolom_kontinu = [c for c in df.columns if df[c].nunique() > self.batas_unik]
        self.diskretisasi = Diskretisasi(self.jumlah_bin).fit(df[self.kolom_kontinu])
        kelompok = self._kelompok(df)
        self.encoder = OneHotEncoder(columns=list(kelompok.columns)).fit(kelompok)
        return self

    def _kelompok(self, df):
        return self.diskretisasi.transform(df[self.kolom_kontinu]).add_suffix('_bin')

    def transform(self, df):
        # OneHotEncoder menambah kolom satu per satu sehingga pandas memberi PerformanceWarning;
        # hasilnya tetap benar, jadi peringatan tersebut tidak ditampilkan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
            return pd.concat([df, self.encoder.transform(self._kelompok(df))], axis=1)


def buat_pipeline_logreg(jumlah_bin=10):
    return Pipeline([
        FixDataErrors(),
        MissingImputer(),
        LogMiring(),
        BinningOneHot(jumlah_bin),
        Standardizer(),
    ])
