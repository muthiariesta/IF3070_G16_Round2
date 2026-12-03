import numpy as np
import pandas as pd

from pipeline import Pipeline

KATEGORIKAL = ['posisi_utama', 'kaki_dominan', 'tipe_badan']
KOLOM_UANG = ['nilai_pasar', 'gaji', 'klausul_pelepasan']
KOLOM_KIPER = ['kiper_menyelam', 'kiper_menangkap', 'kiper_menendang',
               'kiper_posisi', 'kiper_refleks']


# Data Errors
class FixDataErrors:
    def __init__(self, batas_kiper=40):
        self.batas_kiper = batas_kiper

    def fit(self, df):
        return self

    def transform(self, df):
        df = df.copy()
        df['level_liga'] = df['level_liga'].round().clip(1, 4)

        for col in ['gaji', 'nilai_pasar']:
            df[col] = df[col].mask(df[col] == 0)  # 0 -> NaN

        rata_kiper = df[KOLOM_KIPER].mean(axis=1)  # rata-rata atribut kiper per pemain
        tebak_kiper = df['posisi_utama'].isna() & (rata_kiper > self.batas_kiper)
        df.loc[tebak_kiper, 'posisi_utama'] = 'Kiper'
        return df

# Log Transform
# G. James et al., An Introduction to Statistical Learning, 2nd ed., Springer, 2021
# NumPy log1p, https://numpy.org/doc/stable/reference/generated/numpy.log1p.html
class LogTransform:
    def __init__(self, columns=KOLOM_UANG):
        self.columns = columns

    def fit(self, df):
        return self

    def transform(self, df):
        df = df.copy()
        for col in self.columns:
            df[col] = np.log1p(df[col])
        return df

# Missing Values Imputer
# S. van Buuren, Flexible Imputation of Missing Data, 2nd ed., CRC Press, 2018, Bab 1.3;
# scikit-learn MissingIndicator, https://scikit-learn.org
class MissingImputer:
    def fit(self, df):
        numerik = [c for c in df.columns if c not in KATEGORIKAL]
        self.kolom_flag = [c for c in numerik if df[c].isna().any()]

        self.median_umum = df[numerik].median()

        is_kiper = df['posisi_utama'] == 'Kiper'
        self.median_kiper = df.loc[is_kiper, KOLOM_KIPER].median()
        self.median_nonkiper = df.loc[~is_kiper, KOLOM_KIPER].median()
        return self

    def transform(self, df):
        df = df.copy()

        for col in self.kolom_flag:
            df[col + '_missing'] = df[col].isna().astype(int)

        is_kiper = df['posisi_utama'] == 'Kiper'
        for col in KOLOM_KIPER:
            df.loc[is_kiper, col] = df.loc[is_kiper, col].fillna(self.median_kiper[col])
            df.loc[~is_kiper, col] = df.loc[~is_kiper, col].fillna(self.median_nonkiper[col])

        df = df.fillna(self.median_umum)

        for col in KATEGORIKAL:
            df[col] = df[col].fillna('Unknown')
        return df

# Encoding
class OneHotEncoder:
    def __init__(self, columns=KATEGORIKAL):
        self.columns = columns

    def fit(self, df):
        self.kategori = {col: sorted(df[col].unique()) for col in self.columns}
        return self

    def transform(self, df):
        df = df.copy()
        for col in self.columns:
            for kat in self.kategori[col]:
                df[f'{col}_{kat}'] = (df[col] == kat).astype(int)
        return df.drop(columns=self.columns)

# Interaksi Posisi
class PositionInteraction:
    def fit(self, df):
        self.kolom_posisi = [c for c in df.columns if c.startswith('posisi_utama_')]
        kolom_lain = [c for c in df.columns if c not in self.kolom_posisi]
        self.kolom_biner = [c for c in kolom_lain if set(df[c].unique()) <= {0, 1}]
        self.kolom_dasar = [c for c in kolom_lain if c not in self.kolom_biner]

        self.statistik = {}
        for pos in self.kolom_posisi:
            data_pos = df.loc[df[pos] == 1, self.kolom_dasar]
            rata = data_pos.mean()
            std = data_pos.std().replace(0, 1).fillna(1)  # cegah pembagian dengan 0
            self.statistik[pos] = (rata, std)
        return self

    def transform(self, df):
        bagian = [df[self.kolom_posisi].astype(float), df[self.kolom_biner].astype(float)]
        for pos in self.kolom_posisi:
            rata, std = self.statistik[pos]
            z = (df[self.kolom_dasar] - rata) / std
            z = z.mul(df[pos], axis=0)  # nol-kan pemain yang bukan posisi ini
            nama_posisi = pos.replace('posisi_utama_', '')
            z.columns = [f'{c}__{nama_posisi}' for c in self.kolom_dasar]
            bagian.append(z)
        return pd.concat(bagian, axis=1)

# Feature Scaling
class Standardizer:
    def fit(self, df):
        self.mean = df.mean()
        self.std = df.std()
        self.kolom = self.std[self.std > 0].index.tolist()
        return self

    def transform(self, df):
        df = df[self.kolom]
        return (df - self.mean[self.kolom]) / self.std[self.kolom]


def buat_pipeline_regresi(pakai_interaksi=True):
    steps = [
        FixDataErrors(),
        LogTransform(),
        MissingImputer(),
        OneHotEncoder(),
    ]
    if pakai_interaksi:
        steps.append(PositionInteraction())
    steps.append(Standardizer())
    return Pipeline(steps)