import numpy as np
import pandas as pd


def kalman_filter_3legs(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, delta: float = 1e-4, vt: float = 1e-3):
    """
    Расчет динамических весов для 3 ног (p1 ~ beta0 + beta2*p2 + beta3*p3).
    
    Параметры:
    p1, p2, p3 : одномерные массивы цен (или логарифмов цен) одинаковой длины
    delta      : скорость адаптации весов (чем больше, тем быстрее меняются бета; обычно 1e-5 .. 1e-3)
    vt         : базовый шум наблюдения R (дисперсия спреда)
    """
    n = len(p1)
    # Матрица наблюдений X: столбцы [1, p2, p3]
    X = np.column_stack([np.ones(n), p2, p3])
    
    # Инициализация
    theta = np.zeros(3)             # [beta0, beta2, beta3]
    P = np.eye(3)                   # Ковариация ошибки состояния
    Q = (delta / (1 - delta)) * np.eye(3)  # Ковариация шума процесса
    R = vt                          # Дисперсия шума наблюдения
    
    betas = np.zeros((n, 3))
    spread = np.zeros(n)
    z_score = np.zeros(n)
    
    for t in range(n):
        x_t = X[t]                  # Вектор размерности (3,)
        y_t = p1[t]                 # Скаляр
        
        # 1. Шаг прогноза (Predict)
        P_pred = P + Q
        
        # 2. Ошибка прогноза (спред) и ее дисперсия
        e_t = y_t - np.dot(x_t, theta)
        S_t = np.dot(x_t, np.dot(P_pred, x_t)) + R
        
        # 3. Коэффициент усиления Калмана (Kalman Gain)
        K_t = np.dot(P_pred, x_t) / S_t
        
        # 4. Шаг коррекции (Update)
        theta = theta + K_t * e_t
        P = P_pred - np.outer(K_t, x_t) @ P_pred
        
        # Сохранение результатов
        betas[t] = theta
        spread[t] = e_t
        z_score[t] = e_t / np.sqrt(S_t)
        
    return pd.DataFrame({
        'beta0': betas[:, 0],
        'beta2': betas[:, 1], # Вес 2-й ноги (с обратным знаком для хеджа)
        'beta3': betas[:, 2], # Вес 3-й ноги (с обратным знаком для хеджа)
        'spread': spread,
        'z_score': z_score
    })

# Пример запуска:
# df_res = kalman_filter_3legs(df['Asset1'].values, df['Asset2'].values, df['Asset3'].values)
