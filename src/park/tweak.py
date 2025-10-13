# 

import numpy as np
from . import math_utils
from . park_scheme_basic import CryptedTextCol, CryptedTextRow


def polynomial_shift_vector(vector: np.ndarray, k: int) -> np.ndarray:
    """
    将向量循环右移 k 位，并将超出部分取负后放到左端。
    模拟多项式在模 X^n + 1 下乘以 X^k 的操作。

    参数:
        vector: 输入的一维向量（ndarray）
        k: 右移的位数（整数，可正可负）

    返回:
        变换后的向量

    规则:
        - k > 0: 右移 k 位，超出部分取负后放到左端。
        - k < 0: 左移 |k| 位，超出部分取负后放到右端。
        - k = 0: 直接返回原向量。
    """
    n = len(vector)
    if vector.ndim != 1:
        raise ValueError("输入必须是一维向量")
    k %= 2*n
    if k < 0:
        k += 2*n

    negative = False
    if k >= n:
        negative = True
        k -= n
    assert 0<=k<n
    
    # 右移 k 位（超出部分取负后放到左端）
    shifted_vector = np.roll(vector, k)
    shifted_vector[:k] *= -1
    if negative:
        shifted_vector *= -1
    
    return shifted_vector


def tweak_for_pt_row(N, n, cts: np.ndarray) -> np.ndarray:
    """Park方案中的TWEAK算法。注意，它是为行编码明文准备的，但是列编码也可以通过转置间接tweak"""
    logN = math_utils.log2(N)
    logn = math_utils.log2(n)
    if n == 1:
        return cts.copy()
    cts2 = np.zeros((n,N))
    cts2[0,:] = cts[0,:]    # ????
    for l in range(logn):
        sub_input = []
        for j in range(2**l):
            sub_input.append(cts[(2*j+1)*n//(2**(l+1))])
        sub_input = np.stack(sub_input)
        aux = tweak_for_pt_row(N, 2**l, sub_input)
        aux = [polynomial_shift_vector(aux[j], N*j//(2**l)) for j in range(2**l)]
        for j in range(2**l):

            cts2[j+2**l, :] = cts2[j, :] - aux[j]
            cts2[j, :] = cts2[j, :] + aux[j]
    return cts2


def tweak_for_pt_col(N, n, cts: np.ndarray) -> np.ndarray:
    return tweak_for_pt_row(N, n, cts.T).T


def tweak_for_ct_row(ct: CryptedTextRow) -> CryptedTextRow:
    a = ct.a
    b = ct.b
    N = ct.context.N
    a = tweak_for_pt_row(N, N, a)
    b = tweak_for_pt_row(N, N, b)
    return CryptedTextRow(a,b,ct.context,ct.mod)

def tweak_for_ct_col(ct: CryptedTextCol) -> CryptedTextCol:
    a = ct.a
    b = ct.b
    N = ct.context.N
    a = tweak_for_pt_col(N, N, a)
    b = tweak_for_pt_col(N, N, b)
    return CryptedTextCol(a,b,ct.context,ct.mod)


def tweak_naive(n, N, m_list):
    """
    计算变换后的多项式 m'_j
    
    参数:
        n: int, 多项式的数量
        N: int, 多项式环的模数 X^N + 1
        m_list: list of np.ndarray, 包含n个多项式，每个是长度为N的一维数组
        
    返回:
        list of np.ndarray: 变换后的多项式 m'_0 到 m'_{n-1}
    """
    # 初始化结果列表
    m_prime_list = []
    
    # 对于每个j从0到n-1
    for j in range(n):
        # 初始化m'_j为全零多项式
        m_prime_j = np.zeros(N, dtype=m_list[0].dtype)
        
        # 对于每个i从0到n-1
        for i in range(n):
            
            # 计算指数 2ij(N/n) mod 2N (因为X^N ≡ -1)
            exponent = 2 * i * j * (N // n)
            # 由于X^N ≡ -1，我们可以将指数模2N
            exponent_mod = exponent % (2 * N)
            
            # 如果指数小于N，直接使用X^exponent_mod
            if exponent_mod < N:
                shifted = np.roll(m_list[i], exponent_mod)
                shifted[:exponent_mod] *= -1
            else:
                # 否则是X^(exponent_mod-N) * X^N ≡ -X^(exponent_mod-N)
                shifted = -np.roll(m_list[i], exponent_mod - N)
                shifted[:exponent_mod - N] *= -1
            
            # 将结果加到m'_j上
            assert (shifted == polynomial_shift_vector(m_list[i], 2 * i * j * (N // n))).all()
            m_prime_j += shifted
            
        
        m_prime_list.append(m_prime_j)
    
    return m_prime_list


def tweak_test():
    from .park_scheme_basic import PlainText, ParkContext
    from .park_key import secret_key_gen, public_key_gen
    from .enc_dec import encrypt_row_wise, decrypt_row_wise
    N = 16
    mat = np.random.randint(0, 1000, (N,N))
    # mat = [[1,2,3,4],[1,2,3,4],[1,2,3,4],[1,2,3,4]]
    # mat = np.array(mat)

    # 先求出朴素结果
    result_naive = tweak_naive(N, N, [i for i in mat])
    result_plain = tweak_for_pt_row(N, N, mat)
    # 加密
    ctx = ParkContext(N, 8, 4, [999999])
    pt = PlainText(mat, ctx)
    sk = secret_key_gen(ctx)
    pk = public_key_gen(sk, ctx, False)
    # row
    ct = encrypt_row_wise(pt, pk, False)
    ct = tweak_for_ct_row(ct)
    result_row = decrypt_row_wise(ct, sk)
    # 对比结果
    print("plain-naive:", np.max(np.abs(result_plain-result_naive)))
    print("row  -naive:", np.max(np.abs(result_row-result_naive)))
    print("row  -plain:", np.max(np.abs(result_row-result_plain)))



if __name__ == "__main__":
    tweak_test()