
import numpy as np
from . import BigIntMatrix
# 对于正整数，$HWT(h)$是一个集合，它包含了有符号二分向量 in $\{0,\pm 1\}^N$，它的汉明重量是确切的h。


def hwt(h: int, n: int) -> np.ndarray:
    """
    生成一个长度为n的一维ndarray，其中h个随机位置有随机值（-1或+1），其余位置为0
    """
    arr = np.zeros(n, dtype=int)
    indices = np.random.choice(n, size=h, replace=False)
    values = np.random.choice([-1, 1], size=h)
    arr[indices] = values
    return arr

def zo(n: int, rho: float) -> np.ndarray:
    """
    生成一个长度为n的一维ndarray，其中每个元素独立地：
    - 以概率 rho/2 取 +1
    - 以概率 rho/2 取 -1
    - 以概率 1-rho 取 0
    """
    # 生成均匀随机数 [0, 1)
    uniform_samples = np.random.random(n)
    # 初始化数组为全零
    arr = np.zeros(n, dtype=int)
    # 以概率 rho/2 设为 +1
    arr[uniform_samples < rho / 2] = 1
    # 以概率 rho/2 设为 -1
    arr[(rho / 2 <= uniform_samples) & (uniform_samples < rho)] = -1
    # 其余情况保持为 0
    return arr

def discrete_gaussian(n: int, sigma: float, R: int) -> np.ndarray:
    """
    生成长度为 n 的 ndarray，每个元素独立地从离散高斯分布中采样。
    离散高斯分布的方差为 sigma^2。

    参数:
        n: 数组长度
        sigma: 高斯分布的标准差

    返回:
        长度为 n 的 ndarray，元素为离散高斯随机数
    """
    # 生成所有可能的整数点 [-R, R]
    k_values = np.arange(-R, R + 1)
    # 计算未归一化的概率质量函数 (PMF)
    pmf = np.exp(-k_values ** 2 / (2 * sigma ** 2))
    # 归一化 PMF
    pmf /= pmf.sum()
    # 从离散分布中采样 n 次
    samples = np.random.choice(k_values, size=n, p=pmf)
    assert np.max(np.abs(samples)) <= R
    return samples



def uniform_mod_q(n: int, q: int) -> np.ndarray:
    """
    生成长度为 n 的 ndarray，每个元素独立地从 [0, q) 的均匀分布中采样。
    参数:
        n: 数组长度
        q: 模数（正整数）
    返回:
        长度为 n 的 ndarray，元素为 [0, q) 的均匀随机整数
    """
    return np.random.randint(0, q, size=n)


def poly_mult(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    计算两个多项式在模 X^n + 1 下的乘积。

    参数:
        a: 多项式系数数组 [a_0, a_1, ..., a_{n-1}]，其中 a_i 是 X^i 的系数。
        b: 多项式系数数组 [b_0, b_1, ..., b_{n-1}]。

    返回:
        长度为 n 的 ndarray，表示乘积多项式模 X^n + 1 的结果。
    """
    n = len(a)
    if len(b) != n:
        raise ValueError("输入数组长度必须相同")

    # 计算普通多项式乘法（长度为 2n-1）
    full_conv = np.convolve(a, b)

    # 取前 n 项（i + j < n）
    c_low = full_conv[:n]

    # 取后 n-1 项（i + j >= n），并乘以 -1（因为 X^n ≡ -1）
    c_high = -full_conv[n:2 * n]

    # 补齐 c_high 的长度为 n（因为 full_conv 的长度可能是 2n-1）
    if len(c_high) < n:
        c_high = np.pad(c_high, (0, n - len(c_high)), mode='constant')

    # 合并结果
    result = c_low + c_high

    return result


def toep(poly: np.ndarray) -> np.ndarray:
    n = len(poly)
    res = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if j>=i:
                res[i,j] = poly[j-i]
            else:
                res[i,j] = -poly[j-i+n]
    return res



def mod_to(arr: np.ndarray, q: int) -> np.ndarray:
    """
    将数组中的每个元素模 q，并映射到以 0 为中心的对称区间 [-q//2, q//2]。
    
    参数:
        arr: 输入数组（任意形状，整数类型）
        q: 模数（正整数）
        
    返回:
        与输入形状相同的数组，元素模 q 后位于 [-q//2, q//2]
    """
    if q <= 0:
        raise ValueError("模数 q 必须是正整数")
    
    # 计算模 q 后的余数（先映射到 [0, q-1]）
    mod_arr = arr % q
    
    # 将 [0, q-1] 映射到 [-q//2, q//2]
    mod_arr[mod_arr > q // 2] -= q
    
    return mod_arr



def log2(n: int) -> int:
    """
    判断一个整数是否是 2 的次幂，如果是则返回其 log2，否则抛出 ValueError。
    参数: n: 输入的整数（必须为正整数，且是2的次幂）
    返回: log2(n)（整数）
    抛出: ValueError: 如果 n 不是 2 的次幂或 n <= 0
    """
    if n <= 0:
        raise ValueError("输入必须是正整数")
    if (n & (n - 1)) != 0:
        raise ValueError(f"{n} 不是 2 的次幂")
    return n.bit_length() - 1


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
    

def automorphism(f: BigIntMatrix, k: int) -> BigIntMatrix:
    """f(X)->f(X^k)"""
    assert f.ndim == 1
    N = f.shape[0]
    result = [0]*N
    for i in range(N):
        j = i*k%(2*N)
        if j >= N:
            result[j-N] -= f[i]
        else:
            result[j] += f[i]
    return BigIntMatrix.from_list(result)