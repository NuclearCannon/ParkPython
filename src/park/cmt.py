# Park方案中的密文矩阵转置，基于TWEAK
import numpy as np

# 从TWEAK中借用向量左移
from .tweak import polynomial_shift_vector, tweak_for_pt_row

def mod_inverse(x: int, m: int) -> int:
    """
    计算 x 在模 m 下的乘法逆元（即 y 满足 x * y ≡ 1 mod m）。

    参数:
        x: 整数，要求 0 < x < m
        m: 模数（正整数）

    返回:
        y: x 的模逆元（整数）

    抛出:
        ValueError: 如果 x 和 m 不互质（无逆元）或输入不合法
    """
    if x <= 0 or x >= m:
        raise ValueError("x 必须满足 0 < x < m")
    if m <= 1:
        raise ValueError("m 必须是大于 1 的正整数")

    # 扩展欧几里得算法
    def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
        if a == 0:
            return (b, 0, 1)
        else:
            g, y, k = extended_gcd(b % a, a)
            return (g, k - (b // a) * y, y)

    g, y, _ = extended_gcd(x, m)
    if g != 1:
        raise ValueError(f"{x} 在模 {m} 下无逆元（gcd({x}, {m}) = {g}）")
    else:
        return y % m  # 确保结果在 [0, m-1] 范围内
    

def replace(f: np.ndarray, k: int) -> np.ndarray:
    """f(X)->f(X^k)"""
    assert f.ndim == 1
    N = f.shape[0]
    result = np.zeros((N,))
    for i in range(N):
        j = i*k%(2*N)
        if j >= N:
            result[j-N] -= f[i]
        else:
             result[j] += f[i]
    return result

def plaintext_transpose(mat: np.ndarray):
    """Park CMT的明文版本，理论上应当返回N*mat.T，仅用于算法演示，不作实际用途"""
    # 1: aux1[i] = m_i(X) * X^i
    assert mat.ndim == 2
    assert mat.shape[0] == mat.shape[1]
    N = mat.shape[0]
    aux1 = np.stack([polynomial_shift_vector(mat[i,:], i) for i in range(N)])
    # 2: aux2 = TWEAK(N, aux1)
    aux2 = tweak_for_pt_row(N, N, aux1)
    # 3.1: 重排下标
    aux3 = [aux2[(mod_inverse(2*t+1, 2*N)-1)//2] for t in range(N)]
    # 3.2：除N（略）
    # 4: m_t = m_t(X^{2t+1})
    aux4 = [replace(aux3[t], 2*t+1) for t in range(N)]    # 这一步对于CMT来说是困难的
    # 5: TWEAK
    aux5 = tweak_for_pt_row(N, N, np.stack(aux4))
    # 6 final
    aux6 = [aux5[0]]
    for j in range(1,N):
        aux6.append(polynomial_shift_vector(-aux5[N-j], N-j))
    return np.stack(aux6)


def pmt_test():
    N = 8
    mat = np.random.randint(0, 100, (N,N))
    mat_t = plaintext_transpose(mat)
    print("PMT result:",np.max(np.abs((mat.T * N)-mat_t)), "(0 is expected)")


if __name__ == "__main__":
    pmt_test()
    


