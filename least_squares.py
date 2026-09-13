import numpy as np
import matplotlib.pyplot as plt


### y = kx + b
def main():
    X = np.array([1, 2, 3, 4, 5])
    y = np.array([2.1, 3.9, 6.2, 8., 10.1])

    k, b = np.polyfit(X, y, 1)

    formula = f"f(x) = {k}x + {b:.4f}"
    degrees = np.atan(k) * 180 / np.pi

    trend_line = k * X + b
    fig, ax = plt.subplots()
    ax.plot(X, y, '.')
    ax.plot(X, trend_line, 'r-')

    plt.title(f"{formula} degrees: {degrees:.2f}")
    plt.show()

if __name__ == "__main__":
    main()
