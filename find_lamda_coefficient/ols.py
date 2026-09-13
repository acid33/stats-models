import numpy as np
from typing import Tuple


def ols(X, y) -> Tuple[np.float64, np.float64]:
    k, b = np.polyfit(np.array(X), np.array(y), 1)
    return k, b


def main():
    X = [1, 2, 3, 4, 5]
    y = [2.1, 3.9, 6.2, 8., 10.1]

    k, b = ols(X, y)
    print(type(k), type(b))


if __name__ == "__main__":
    main()
