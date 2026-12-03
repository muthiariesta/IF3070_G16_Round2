import numpy as np

from base_model import BaseModel


class LinearRegression(BaseModel):
    def __init__(self, learning_rate=0.01, epochs=100, batch_size=256,
                 penalty=None, lam=0.0, method='gd', seed=42, verbose=False):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.penalty = penalty
        self.lam = lam
        self.method = method
        self.seed = seed
        self.verbose = verbose

    # I. Goodfellow, Y. Bengio, A. Courville, Deep Learning, MIT Press, 2016, Bab 7.1.1–7.1.2,
    # https://www.deeplearningbook.org
    def _gradien_penalti(self):
        if self.penalty == 'l2':
            return self.lam * self.w
        if self.penalty == 'l1':
            return self.lam * np.sign(self.w)
        return 0.0

    def _nilai_penalti(self):
        if self.penalty == 'l2':
            return 0.5 * self.lam * np.sum(self.w ** 2)
        if self.penalty == 'l1':
            return self.lam * np.sum(np.abs(self.w))
        return 0.0

    def loss(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        error = X @ self.w + self.b - y
        return 0.5 * np.mean(error ** 2) + self._nilai_penalti()

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.method == 'normal':
            return self._fit_normal_equation(X, y)

        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        self.w = np.zeros(d)
        self.b = y.mean()
        self.loss_history = []

        for epoch in range(self.epochs):
            urutan = rng.permutation(n)
            X_acak, y_acak = X[urutan], y[urutan]

            for awal in range(0, n, self.batch_size):
                X_batch = X_acak[awal:awal + self.batch_size]
                y_batch = y_acak[awal:awal + self.batch_size]

                error = X_batch @ self.w + self.b - y_batch
                grad_w = X_batch.T @ error / len(y_batch) + self._gradien_penalti()
                grad_b = error.mean()

                self.w -= self.learning_rate * grad_w
                self.b -= self.learning_rate * grad_b

            self.loss_history.append(self.loss(X, y))
            if self.verbose and (epoch + 1) % 10 == 0:
                print(f"epoch {epoch + 1}: loss = {self.loss_history[-1]:.4f}")
        return self

    # G. James et al., An Introduction to Statistical Learning, 2nd ed., Springer, 2021
    # Goodfellow et al., Deep Learning, MIT Press, 2016
    def _fit_normal_equation(self, X, y):
        n, d = X.shape
        X_bias = np.c_[np.ones(n), X]
        A = X_bias.T @ X_bias
        if self.penalty == 'l2':
            regularisasi = n * self.lam * np.eye(d + 1)
            regularisasi[0, 0] = 0
            A = A + regularisasi
        elif self.penalty == 'l1':
            raise ValueError("Normal equation tidak bisa dipakai untuk L1")
        theta = np.linalg.lstsq(A, X_bias.T @ y, rcond=None)[0]
        self.b, self.w = theta[0], theta[1:]
        self.loss_history = [self.loss(X, y)]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b