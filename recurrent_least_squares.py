import matplotlib.pyplot as plt
import numpy as np


def main():
    # 1. Инициализация параметров RLS для модели y = w1*x + w0
    # Начальные веса (нули)
    W = np.zeros((2, 1))
    # Матрица ковариации P (большие числа на диагонали означают высокую неопределенность)
    P = np.eye(2) * 1000.0
    # Коэффициент забывания (1.0 — помнить всё, < 1.0 — отдавать приоритет новым данным)
    lam = 1.0

    X = [1., 2., 3., 4., 5.]
    y = [2.1, 3.9, 6.2, 8., 10.1]
    ###data = [[1., 2.1], [2., 3.9], [3., 6.2], [4., 8.], [5., 10.1]]
    # Симулируем бесконечный поток/цикл данных
    ###for step in range(1, 6):
    for new_x, new_y in zip(X, y):
        # Генерация новой точки
        ###new_x = float(step)
        ###new_y = 2.0 * new_x + 1.0 + np.random.normal(0, 0.1)

        # Формируем вектор признаков x_k = [[x], [1]] для учета смещения (bias)
        X_k = np.array([[new_x], [1.0]])
        y_k = new_y

        # 2. Алгоритм обновления RLS
        # Вычисляем ошибку предсказания (приора)
        A = (X_k.T @ W)[0, 0]
        prior_error = y_k - A  # Ошибка текущей модели

        # Вычисляем коэффициент усиления Калмана (Gain vector)
        denominator = lam + np.dot(X_k.T, np.dot(P, X_k))
        K = np.dot(P, X_k) / denominator

        # Корректируем веса модели
        W = W + K * prior_error

        # Обновляем матрицу ковариации P
        P = (P - np.dot(K, np.dot(X_k.T, P))) / lam

        print(f"Шаг {new_x}: Веса обновлены -> w1 = {W[0, 0]:.3f}, w0 = {W[1, 0]:.3f}")

    k, b = W[0, 0], W[1, 0]
    formula = f"f(x) = {W[0, 0]:.4f}x + {W[1, 0]:.4f}"
    degrees = np.atan(k) * 180 / np.pi

    trend_line = k * np.array(X) + b
    fig, ax = plt.subplots()
    ax.plot(X, y, '.')
    ax.plot(X, trend_line, 'r-')

    plt.title(f"{formula} degrees: {degrees:.2f}")
    plt.show()


if __name__ == "__main__":
    main()
