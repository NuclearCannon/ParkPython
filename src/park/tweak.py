from . import math_utils, BigIntMatrix
from . park_scheme_basic import CiphertextCol, CiphertextRow


def polynomial_shift_vector(vector: BigIntMatrix, k: int) -> BigIntMatrix:

    n = vector.shape[0]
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
    shifted_vector = vector.roll(k)
    shifted_vector[:k] *= -1
    if negative:
        shifted_vector *= -1
    
    return shifted_vector


def tweak_core(N, n, cts: list[BigIntMatrix]) -> list[BigIntMatrix]:
    """Park方案中的TWEAK算法，尊重原文，传入n个密文行，而不是一整个矩阵"""
    logn = math_utils.log2(n)
    if n == 1:
        return cts.copy()
    # cts2是结果
    cts2 = [None]*N # 返回结果。初始为N个None
    cts2[0] = cts[0]
    for l in range(logn):
        aux = [cts[(2*j+1)*n//(2**(l+1))] for j in range(2**l)]  # 构造子输入
        aux = tweak_core(N, 2**l, aux)
        aux = [polynomial_shift_vector(aux[j], N*j//(2**l)) for j in range(2**l)]
        for j in range(2**l):
            if cts2[j] is None:
                cts2[j+2**l] = - aux[j]
                cts2[j] = aux[j]
            else:
                cts2[j+2**l] = cts2[j] - aux[j]
                cts2[j] = cts2[j] + aux[j]
    return cts2


def tweak_for_pt_row(N, n, cts: BigIntMatrix) -> BigIntMatrix:
    """Park方案中的TWEAK算法。注意，它是为行编码明文准备的，但是列编码也可以通过转置间接tweak"""
    rows = [cts.get_row(i) for i in range(n)]
    results = tweak_core(N, n, rows)
    return BigIntMatrix.stack(results)


def tweak_for_pt_col(N, n, cts: BigIntMatrix) -> BigIntMatrix:
    return tweak_for_pt_row(N, n, cts.T).T


def tweak_for_ct_row(ct: CiphertextRow) -> CiphertextRow:
    a = ct.a
    b = ct.b
    N = ct.context.N
    a = tweak_for_pt_row(N, N, a)
    b = tweak_for_pt_row(N, N, b)
    return CiphertextRow(a,b,ct.context,ct.mod)

def tweak_for_ct_col(ct: CiphertextCol) -> CiphertextCol:
    a = ct.a
    b = ct.b
    N = ct.context.N
    a = tweak_for_pt_col(N, N, a)
    b = tweak_for_pt_col(N, N, b)
    return CiphertextCol(a,b,ct.context,ct.mod)


