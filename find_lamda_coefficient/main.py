import numpy as np
import pandas as pd
from ols import ols
import matplotlib.pyplot as plt
from includes import gen_x


def main():
    df = pd.read_csv(
        '../resources/CMEUSDT.csv',
        #parse_dates=['time'],
        #usecols=['time', 'close']
        usecols=['close']
    )

    y = df['close'].values.tolist()[-100:]
    yp = [(i - 1) * 100 for i in y]
    X = gen_x(len(y))


    k, b = ols(X, y)
    kp, bp = ols(X, yp)

    print(f"f(x) = {k:.6f}x + {b:.6f}")
    print(f"fp(x) = {kp:.6f}x + {bp:.6f}")

    fig, ax = plt.subplots()
    ax.plot(X, yp, 'o')
    ax.plot(X, kp * np.array(X) + bp)
    plt.show()


if __name__ == "__main__":
    main()
