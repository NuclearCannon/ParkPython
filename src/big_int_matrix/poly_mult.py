import numpy as np


def poly_mult_naive(a: np.ndarray, b: np.ndarray, mod: int|None = None) -> np.ndarray:    
    n = len(a)
    c = np.zeros((n,), dtype=object)
    for i in range(n):
        for j in range(n-i):
            # i+j in range(i, n)
            c[i+j] += a[i]*b[j]
        for j in range(n-i, n):
            c[i+j-n] -= a[i]*b[j]
    return c


def poly_mult_np_roll(a: np.ndarray, b: np.ndarray, q: int|None) -> np.ndarray:
    n = len(a)
    result = np.zeros(n, dtype=object)
    for shift in range(n):
        rolled = np.roll(b, shift)  # 循环右移 shift 位
        rolled[:shift] *= -1
        # now rolled = b * (X^shift)
        term = rolled * a[shift]
        result = (result + term)

    # naive = poly_mult_naive(a,b,q)
    # if (result != naive).any():
    #     print("ERROR")
    #     print(a)
    #     print(b)
    #     print(naive)
    #     print(result)
    #     exit(-1)
    return result

def poly_mult_np_convolve(a: np.ndarray, b: np.ndarray, q: int|None):
    n = len(a)
    c = np.convolve(a,b)
    assert len(c) == 2*n-1
    # c[i+j] = sum_{i,j}(c[i]+b[j])

    c_lower = c[:n]
    c_upper = c[n:]
    assert len(c_upper) == n-1
    c_lower[:n-1] -= c_upper
    d = c_lower
    # assert d == poly_mult_naive(a,b,q)
    return d
    