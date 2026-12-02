import numpy as np

from base_model import BaseModel

# Referensi: IF3070 Materi 11 (Logistic Regression, stochastic gradient ascent);
# C. Elkan, "Maximum Likelihood, Logistic Regression, and Stochastic Gradient Training," 2014;
# H. Zou & T. Hastie, "Regularization and Variable Selection via the Elastic Net," 2005.

class LogisticRegression(BaseModel):
    def __init__(self, learning_rate=0.1, epochs=100, batch_size=64, penalty=None,
                 lam=0.0, l1_ratio=0.5, class_weight=None, shuffle=True, seed=42,
                 verbose=False):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.penalty = penalty
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.class_weight = class_weight
        self.shuffle = shuffle
        self.seed = seed
        self.verbose = verbose

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _bobot_l1_l2(self):
        if self.penalty == 'l1':
            return 1.0, 0.0
        if self.penalty == 'l2':
            return 0.0, 1.0
        if self.penalty == 'elasticnet':
            return self.l1_ratio, 1.0 - self.l1_ratio
        return 0.0, 0.0

    def _gradien_penalti(self):
        a, b = self._bobot_l1_l2()
        return self.lam * (a * np.sign(self.w) + b * self.w)

    def _nilai_penalti(self):
        a, b = self._bobot_l1_l2()
        return self.lam * (a * np.sum(np.abs(self.w)) + b * 0.5 * np.sum(self.w ** 2))

    def _bobot_sampel(self, y):
        if self.class_weight is None:
            return np.ones(len(y))
        return np.where(y == 1, self.class_weight.get(1, 1.0), self.class_weight.get(0, 1.0))

    def loss(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        s = self._bobot_sampel(y)
        log_loss = -np.mean(s * (y * np.log(p) + (1 - y) * np.log(1 - p)))
        return log_loss + self._nilai_penalti()

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)

        self.w = np.zeros(d)
        self.b = 0.0
        self.loss_history = []
        self.theta_history = []

        for epoch in range(self.epochs):
            urutan = rng.permutation(n) if self.shuffle else np.arange(n)

            for awal in range(0, n, self.batch_size):
                idx = urutan[awal:awal + self.batch_size]
                X_batch, y_batch = X[idx], y[idx]
                s = self._bobot_sampel(y_batch)

                with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                    p = self.sigmoid(X_batch @ self.w + self.b)
                    selisih = s * (y_batch - p)

                    # gradient ascent pada log-likelihood: b_j <- b_j + alpha * (y - p) * x_j
                    self.w += self.learning_rate * (X_batch.T @ selisih / len(idx) - self._gradien_penalti())
                    self.b += self.learning_rate * selisih.mean()

            self.loss_history.append(self.loss(X, y))
            self.theta_history.append((self.b, *self.w[:1]))
            if self.verbose and (epoch + 1) % 10 == 0:
                print(f'epoch {epoch + 1}: loss = {self.loss_history[-1]:.4f}')
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            return self.sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
