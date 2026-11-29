import numpy as np

# KLASIFIKASI (1 = phishing, 0 = aman)
def confusion_matrix(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = np.sum((y_true == 1) & (y_pred == 1))  # phishing tertangkap
    tn = np.sum((y_true == 0) & (y_pred == 0))  # aman, benar aman
    fp = np.sum((y_true == 0) & (y_pred == 1))  # alarm palsu
    fn = np.sum((y_true == 1) & (y_pred == 0))  # phishing lolos
    return tn, fp, fn, tp

def accuracy(y_true, y_pred):
    return np.mean(np.array(y_true) == np.array(y_pred))

def precision(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred)
    if tp + fp == 0:  # cegah pembagian dengan nol
        return 0.0
    return tp / (tp + fp)

def recall(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred)
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)

def f1_score(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)

# REGRESI (target = rating pemain)
def mae(y_true, y_pred):
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))

def r2_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)   # error model
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)   # error kalau tebak rata-rata
    return 1 - ss_res / ss_tot

# Cetak semua metrik sekaligus
def report_classification(y_true, y_pred, nama_model="Model"):
    hasil = {
        "model": nama_model,
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    print(f"{nama_model}: acc={hasil['accuracy']:.4f}  prec={hasil['precision']:.4f}  "
          f"rec={hasil['recall']:.4f}  f1={hasil['f1']:.4f}")
    return hasil

def report_regression(y_true, y_pred, nama_model="Model"):
    hasil = {
        "model": nama_model,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
 }
    print(f"{nama_model}: MAE={hasil['MAE']:.4f}  RMSE={hasil['RMSE']:.4f}  R2={hasil['R2']:.4f}")
    return hasil