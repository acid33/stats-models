from typing import Any, Tuple

import numpy as np
from numpy import dtype, float64, ndarray


class RLS(object):
    def __init__(self, W, P, delta, lambda_c):
        self.W = W
        self.P = P
        self.delta = delta
        self.lambda_c = lambda_c

    def fit(self, X, y) -> RLS:
        X_k = np.array([[X], [1.]])
        y_k = y

        prior_error = y_k - np.dot(X_k.T, self.W)[0, 0]

        denominator = self.lambda_c + np.dot(X_k.T, np.dot(self.P, X_k))
        K = np.dot(self.P, X_k) / denominator

        W = self.W + K * prior_error
        P = (self.P - np.dot(K, np.dot(X_k.T, self.P))) / self.lambda_c

        return RLS(W, P, delta=self.delta, lambda_c=self.lambda_c)

    @property
    def weights(self) -> Tuple[float, float]:
        return self.W[0, 0], self.W[1, 0]


    @staticmethod
    def build_model(delta: float, lambda_c: float) -> RLS:
        ### model initialization
        W = np.zeros((2, 1))
        P = np.eye(2) * float(delta)
        return RLS(W, P, delta, lambda_c)



def main():
    X = [1., 2., 3., 4., 5.]
    y = [2.1, 3.9, 6.2, 8., 10.1]

    model = RLS.build_model(delta=1000, lambda_c=0.6666)
    for X, y in zip(X, y):
        model = model.fit(X, y)

    k, b = model.weights
    formula = f"f(x) = {k:.4f}x + {b:.4f}"
    degrees = np.atan(k) * 180 / np.pi
    print(formula, degrees)



if __name__ == "__main__":
    main()
