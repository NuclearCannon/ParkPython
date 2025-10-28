# Park方案中的密文矩阵转置，基于TWEAK

# 从TWEAK中借用向量左移
from .tweak import polynomial_shift_vector, tweak_for_pt_row
from .park_scheme_basic import CiphertextCol, CiphertextRow, row2col
from .key_switch import KeySwitchingKey, key_switch
from . import math_utils, BigIntMatrix
    

def ciphertext_transpose_c2r(ct: CiphertextCol, ksks: list[KeySwitchingKey]):
    """
    将一个列优先密文转化为行优先密文，副作用是会乘以N。这个过程涉及Key Switching，因此存在额外的噪声
    ct: 你要转置的那个密文
    ksks: 一个ksk的列表，ksks[i]是s(X^{2i+1})->s(X)的KeySwitcingKey
    
    """
    
    N = ct.context.N
    assert ct.ct_num == N == len(ksks)
    # 0:为了抵消CMT的“乘以N”这一副作用，在CMT之前先乘以N的乘法逆元
    ct = ct.scale(1, N)
    
    # 1: aux1[i] = m_i(X) * X^i
    # (分别乘即可)
    aux1_a = BigIntMatrix.stack([polynomial_shift_vector(ct.a.get_col(i), i) for i in range(N)])
    aux1_b = BigIntMatrix.stack([polynomial_shift_vector(ct.b.get_col(i), i) for i in range(N)])
    # 2: aux2 = TWEAK(N, aux1)(对密文分别TWEAK即可)
    aux2_a = tweak_for_pt_row(N, N, aux1_a)
    aux2_b = tweak_for_pt_row(N, N, aux1_b)
    # 3: 重排下标
    aux3_a = [aux2_a.get_row((math_utils.mod_inverse(2*t+1, 2*N)-1)//2) for t in range(N)]
    aux3_b = [aux2_b.get_row((math_utils.mod_inverse(2*t+1, 2*N)-1)//2) for t in range(N)]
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
        a, b = key_switch(a, b, ksks[i])    # 这一步是耗时大头！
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
    return CiphertextRow(
        a=aux6_a,
        b=aux6_b,
        context=ct.context,
        mod=ct.mod
    )


def ciphertext_transpose_r2c(ct: CiphertextRow, ksks: list[KeySwitchingKey]) -> CiphertextCol:
    return row2col(ciphertext_transpose_c2r(row2col(ct),ksks))
    
    
    