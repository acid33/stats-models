import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from includes import gen_x
from rls import RLS


def main():
    df = pd.read_csv(
        '../resources/CMEUSDT.csv',
        usecols=['close']
    )

    y = df.close.values.tolist()[:250]
    yp = [(i - 1) * 100 for i in y]
    X = gen_x(len(y))

    points = 5
    lambda_c = (points - 1) / points
    model = RLS.build_model(1000, lambda_c)

    for _X, _y in zip(X, yp):
        model = model.fit(_X, _y)

    k, b = model.weights

    print(f"f(x) = {k:.6f}x + {b:.6f}, Degrees: {np.atan(k) * 180 / np.pi}")

    fig, ax = plt.subplots()
    ax.plot(X, yp)
    ax.plot(X, (k * np.array(X) + b))

    plt.show()


if __name__ == "__main__":
    main()
