from . import math_utils, BigIntMatrix
from . park_scheme_basic import CryptedTextCol, CryptedTextRow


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
        m_list: list of BigIntMatrix, 包含n个多项式，每个是长度为N的一维数组
        
    返回:
        list of BigIntMatrix: 变换后的多项式 m'_0 到 m'_{n-1}
    """
    # 初始化结果列表
    m_prime_list = []
    
    # 对于每个j从0到n-1
    for j in range(n):
        # 初始化m'_j为全零多项式
        m_prime_j = BigIntMatrix.zeros((N,))
        
        # 对于每个i从0到n-1
        for i in range(n):
            
            # 计算指数 2ij(N/n) mod 2N (因为X^N ≡ -1)
            exponent = 2 * i * j * (N // n)
            # 由于X^N ≡ -1，我们可以将指数模2N
            exponent_mod = exponent % (2 * N)
            
            # 如果指数小于N，直接使用X^exponent_mod
            if exponent_mod < N:
                shifted = m_list[i].roll(exponent_mod)
                shifted[:exponent_mod] *= -1
            else:
                # 否则是X^(exponent_mod-N) * X^N ≡ -X^(exponent_mod-N)
                shifted = -m_list[i].roll(exponent_mod - N)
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
    mat = BigIntMatrix.randint(0, 1000, (N,N))

    # 先求出朴素结果
    result_naive = tweak_naive(N, N, [i for i in mat])
    result_naive = BigIntMatrix.stack(result_naive)


    result_plain = tweak_for_pt_row(N, N, mat)
    # 加密
    ctx = ParkContext(N, 8, 4, [999999])
    pt = PlainText(mat, ctx)
    sk = secret_key_gen(ctx)
    pk = public_key_gen(sk, ctx, add_noise=False)
    # row
    ct = encrypt_row_wise(pt, pk, add_noise=False)
    ct = tweak_for_ct_row(ct)
    result_row = decrypt_row_wise(ct, sk)
    # 对比结果
    print("plain-naive:", (result_plain-result_naive))
    print("row  -naive:", (result_row-result_naive))
    print("row  -plain:", (result_row-result_plain))



if __name__ == "__main__":
    tweak_test()