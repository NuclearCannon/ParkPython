import sys
import os


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import numpy as np
import math
from src.park.park_scheme_basic import ParkContext, PlainText
from src.park.park_key import secret_key_gen, public_key_gen
from src.park.enc_dec import encrypt_row_wise, decrypt_row_wise
from src.big_int_matrix import BigIntMatrix
from src.park.tweak import polynomial_shift_vector, tweak_for_ct_row, tweak_for_pt_row

def tweak_naive(n, N, m_list):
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