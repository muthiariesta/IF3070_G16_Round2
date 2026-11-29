import pandas as pd
from sklearn.model_selection import train_test_split

# SPLIT DATA
def split_data(df, target_col="target", val_size=0.2, seed=42, stratify=False):
    # stratify=True untuk klasifikasi, False untuk regresi
    if stratify:
        strat = df[target_col]
    else:
        strat = None

    train_set, val_set = train_test_split(
        df, test_size=val_size, random_state=seed, stratify=strat
    )
    return train_set.reset_index(drop=True), val_set.reset_index(drop=True)

def pisah_X_y(df, target_col="target", id_col="id"):
    X = df.drop(columns=[target_col, id_col], errors="ignore")
    if target_col in df.columns:
        y = df[target_col]
    else:
        y = None  # test.csv tidak punya target
    return X, y

# CONTOH STEP PREPROCESSING
# Pola setiap step: fit(df) belajar dari TRAIN, transform(df) mengubah data
class MedianImputer:
    def __init__(self, columns):
        self.columns = columns
        self.medians = {}

    def fit(self, df):
        for col in self.columns:
            self.medians[col] = df[col].median()  # dari train saja
        return self

    def transform(self, df):
        df = df.copy() 
        for col in self.columns:
            df[col] = df[col].fillna(self.medians[col])
        return df


# PIPELINE
class Pipeline:
    def __init__(self, steps):
        self.steps = steps

    def fit_transform(self, df):
        # TRAIN: belajar lalu ubah
        for step in self.steps:
            step.fit(df)
            df = step.transform(df)
        return df

    def transform(self, df):
        # VALIDASI dan TEST: hanya ubah, tidak belajar
        for step in self.steps:
            df = step.transform(df)
        return df