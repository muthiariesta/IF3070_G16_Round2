import pickle


class BaseModel:
    """Kelas induk semua model from scratch: fit, predict, save, load."""
    def fit(self, X, y):
        raise NotImplementedError("fit() belum dibuat di kelas model ini")
        
    def predict(self, X):
        raise NotImplementedError("predict() belum dibuat di kelas model ini")

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Model disimpan ke {path}")

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"Model dimuat dari {path}")
        return model