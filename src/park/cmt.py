# Park方案中的密文矩阵转置，基于TWEAK

# 从TWEAK中借用向量左移
from .tweak import polynomial_shift_vector, tweak_for_pt_row
from .park_scheme_basic import CryptedTextCol, CryptedTextRow, row2col
from .key_switch import KeySwitchingKey, key_switch
from . import math_utils, BigIntMatrix
    



def plaintext_transpose(mat: BigIntMatrix):
    """Park CMT的明文版本，理论上应当返回N*mat.T，仅用于算法演示，不作实际用途"""
    # 1: aux1[i] = m_i(X) * X^i
    assert mat.ndim == 2
    assert mat.shape[0] == mat.shape[1]
    N = mat.shape[0]
    aux1 = BigIntMatrix.stack([polynomial_shift_vector(mat.get_row(i), i) for i in range(N)])
    # 2: aux2 = TWEAK(N, aux1)
    aux2 = tweak_for_pt_row(N, N, aux1)
    # 3.1: 重排下标
    aux3 = [aux2.get_row((math_utils.mod_inverse(2*t+1, 2*N)-1)//2) for t in range(N)]
    # 3.2：除N（略）
    # 4: m_t = m_t(X^{2t+1})
    aux4 = [math_utils.automorphism(aux3[t], 2*t+1) for t in range(N)]    # 这一步对于CMT来说是困难的
    # 5: TWEAK
    aux5 = tweak_for_pt_row(N, N, BigIntMatrix.stack(aux4))
    # 6 final
    aux6 = [aux5[0]]
    for j in range(1,N):
        aux6.append(polynomial_shift_vector(-aux5.get_row(N-j), N-j))
    return BigIntMatrix.stack(aux6)


def pmt_test():
    N = 8
    mat = BigIntMatrix.randint(0, 100, (N,N))
    mat_t = plaintext_transpose(mat)
    error = (mat.T * N) - mat_t
    error = error.abs_max()
    print("PMT result:",error, "(0 is expected)")


def ciphertext_transpose_c2r(ct: CryptedTextCol, ksks: list[KeySwitchingKey]):
    """
    将一个列优先密文转化为行优先密文，副作用是会乘以N。这个过程涉及Key Switching，因此存在额外的噪声
    ct: 你要转置的那个密文
    ksks: 一个ksk的列表，ksks[i]是s(X^{2i+1})->s(X)的KeySwitcingKey
    
    """
    
    N = ct.context.N
    assert ct.ct_num == N == len(ksks)
    
    # 1: aux1[i] = m_i(X) * X^i
    # (分别乘即可)
    aux1_a = BigIntMatrix.stack([polynomial_shift_vector(ct.a.get_col(i), i) for i in range(N)])
    aux1_b = BigIntMatrix.stack([polynomial_shift_vector(ct.b.get_col(i), i) for i in range(N)])
    # 2: aux2 = TWEAK(N, aux1)(对密文分别TWEAK即可)
    aux2_a = tweak_for_pt_row(N, N, aux1_a)
    aux2_b = tweak_for_pt_row(N, N, aux1_b)
    # 3.1: 重排下标
    aux3_a = [aux2_a.get_row((math_utils.mod_inverse(2*t+1, 2*N)-1)//2) for t in range(N)]
    aux3_b = [aux2_b.get_row((math_utils.mod_inverse(2*t+1, 2*N)-1)//2) for t in range(N)]
    # 3.2：除N（略）
    # 4: m_t = m_t(X^{2t+1})，这一步对于CMT来说是困难的
    

    aux4_a = []
    aux4_b = []
    for i in range(N):
        # 操作第i个密文，它需要代入X^{2t+1}
        a = aux3_a[i]
        b = aux3_b[i]
        # 分别代入
        a = math_utils.automorphism(a, 2*i+1)
        b = math_utils.automorphism(b, 2*i+1)
        # 现在(a,b)是一个用sk'=sk(X^{2i+1})加密的密钥
        # 需要切换密钥
        # TODO: 有没有可能，i==0的时候不需要切换密钥？
        a, b = key_switch(a, b, ksks[i])
        aux4_a.append(a)
        aux4_b.append(b)

    aux4_a = BigIntMatrix.stack(aux4_a)
    aux4_b = BigIntMatrix.stack(aux4_b)
    # 5: TWEAK(分别TWEAK即可)
    aux5_a = tweak_for_pt_row(N, N, aux4_a)
    aux5_b = tweak_for_pt_row(N, N, aux4_b)
    # 6 final
    aux6_a = [aux5_a[0]]
    aux6_b = [aux5_b[0]]
    for j in range(1,N):
        aux6_a.append(polynomial_shift_vector(-aux5_a.get_row(N-j), N-j))
        aux6_b.append(polynomial_shift_vector(-aux5_b.get_row(N-j), N-j))
    aux6_a = BigIntMatrix.stack(aux6_a)
    aux6_b = BigIntMatrix.stack(aux6_b)
    # 构造结果
    return CryptedTextRow(
        a=aux6_a,
        b=aux6_b,
        context=ct.context,
        mod=ct.mod
    )


def ciphertext_transpose_r2c(ct: CryptedTextRow, ksks: list[KeySwitchingKey]) -> CryptedTextCol:
    return row2col(ciphertext_transpose_c2r(row2col(ct),ksks))
    
    
    

def cmt_test():
    from .park_scheme_basic import ParkContext, PlainText
    from .park_key import SecretKey
    from .enc_dec import encrypt_col_wise, secret_key_gen, public_key_gen, decrypt_row_wise, decrypt_col_wise
    from . import math_utils
    from .key_switch import ksk_gen
    N = 4
    mat = BigIntMatrix.randint(0, 100, (N,N))
    ctx = ParkContext(
        N=N,
        h=N//2,
        sigma=4,
        mod_chain=[999999]
    )
    pt = PlainText(mat, ctx)
    sk = secret_key_gen(ctx)
    sks = [math_utils.automorphism(sk.s, 2*i+1) for i in range(N)]
    sks = [SecretKey(s) for s in sks]
    ksks = [ksk_gen(sks[i], sk, 0, 2, 30, ctx, add_noise=False) for i in range(N)]
    pk = public_key_gen(sk, ctx, add_noise=False)
    ct = encrypt_col_wise(pt, pk, add_noise=False, b_only=False)
    assert decrypt_col_wise(ct, sk) == mat  # 确保加密本身没问题
    # CMT
    ct2 = ciphertext_transpose_c2r(ct, ksks)
    res = decrypt_row_wise(ct2, sk)
    error = res-mat*N
    print("res-N*mat:", error.abs_max(), "(0 is expected)")
    


if __name__ == "__main__":
    pmt_test()
    cmt_test()
    


