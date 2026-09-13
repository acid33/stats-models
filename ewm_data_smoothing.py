import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    # 1. Создаем тестовые данные (например, продажи со случайным шумом)
    np.random.seed(42)
    data = [100 + np.random.normal(0, 10) for _ in range(30)]
    df = pd.DataFrame({"Actual": data})

    # 2. Применяем простое экспоненциальное сглаживание (альфа = 0.3)
    alpha = 0.3
    df["Smoothed_0.3"] = df["Actual"].ewm(alpha=alpha, adjust=False).mean()

    # Применяем с другой альфой для сравнения (альфа = 0.1 — более гладкий)
    df["Smoothed_0.1"] = df["Actual"].ewm(alpha=0.1, adjust=False).mean()

    # 3. Визуализация
    plt.figure(figsize=(10, 5))
    plt.plot(df["Actual"], label="Реальные данные", marker="o", color="gray", alpha=0.5)
    plt.plot(df["Smoothed_0.3"], label="Сглаживание (alpha=0.3)", color="blue", linewidth=2)
    plt.plot(df["Smoothed_0.1"], label="Сглаживание (alpha=0.1)", color="red", linewidth=2)
    plt.title("Простое экспоненциальное сглаживание в Pandas")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    main()