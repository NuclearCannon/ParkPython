# 矩阵乘法
from .park_scheme_basic import CryptedTextCol, CryptedTextRow, row2col, col2row
from .cmt import ciphertext_transpose_r2c, ciphertext_transpose_c2r
from .key_switch import KeySwitchingKey, key_switch
from . import math_utils, BigIntMatrix


def ciphertext_mult_crr(
        ct_u: CryptedTextCol, 
        ct_v: CryptedTextRow,
        ksks_transpose: list[KeySwitchingKey],
        ksk_s2_to_s: KeySwitchingKey,
    ) -> CryptedTextRow:
    N = ct_u.context.N
    Q = ct_u.mod
    Au = ct_u.a
    Bu = ct_u.b
    Av = ct_v.a
    Bv = ct_v.b
    M00 = Au @ Av % Q
    M01 = Au @ Bv % Q
    M10 = Bu @ Av % Q
    M11 = Bu @ Bv % Q

    # hat{A}, hat{B} = CMT(A=M00, B=[0])
    ct_1 = ciphertext_transpose_c2r(
        CryptedTextCol(
            a=M00, b=BigIntMatrix.zeros((N,N)), context=ct_u.context, mod=ct_u.mod
        ),
        ksks=ksks_transpose
    ).scale(1,N)
    A1, B1 = ct_1.a, ct_1.b

    # check{A}, check{B} = CMT(A=M01, B=[0])
    ct_2 = ciphertext_transpose_c2r(
        CryptedTextCol(
            a=M01, b=BigIntMatrix.zeros((N,N)), context=ct_u.context, mod=ct_u.mod
        ),
        ksks=ksks_transpose
    ).scale(1,N)

    A2, B2 = ct_2.a, ct_2.b

    A3 = []
    B3 = []
    for i in range(N):
        A3row, B3row = key_switch(
            ct_a=A1.get_row(i),
            ct_b=BigIntMatrix.zeros((N,)),
            ksk=ksk_s2_to_s,
        )
        A3.append(A3row)
        B3.append(B3row)
    A3 = BigIntMatrix.stack(A3)
    B3 = BigIntMatrix.stack(B3)

    Aw = A3+B1+A2+M10
    Bw = B2+M11+B3
    ct_w = CryptedTextRow(
        a=Aw, b=Bw, context=ct_u.context, mod=ct_u.mod
    )
    return ct_w

def ciphertext_mult_rrr(
        ct_u: CryptedTextRow, 
        ct_v: CryptedTextRow,
        ksks_transpose: list[KeySwitchingKey],
        ksk_s2_to_s: KeySwitchingKey,
    ) -> CryptedTextRow:
    N = ct_u.context.N
    ct_u_c = ciphertext_transpose_r2c(ct_u, ksks_transpose).scale(1, N)
    return ciphertext_mult_crr(
        ct_u=ct_u_c,
        ct_v=ct_v,
        ksks_transpose=ksks_transpose,
        ksk_s2_to_s=ksk_s2_to_s
    )



def ccmm_test():
    from .park_scheme_basic import ParkContext, PlainText
    from .park_key import secret_key_gen, SecretKey, public_key_gen
    from .key_switch import ksk_gen
    from .enc_dec import encrypt_col_wise, decrypt_col_wise, encrypt_row_wise, decrypt_row_wise
    from . import math_utils
    N = 4
    mat1 = BigIntMatrix.randint(0, 100, (N,N))
    mat2 = BigIntMatrix.randint(0, 100, (N,N))
    ctx = ParkContext(
        N=N,
        h=N//2,
        sigma=4,
        mod_chain=[999999]
    )
    pt1 = PlainText(mat1, ctx)
    pt2 = PlainText(mat2, ctx)
    sk = secret_key_gen(ctx)

    sks = [math_utils.automorphism(sk.s, 2*i+1) for i in range(N)]
    sks = [SecretKey(s) for s in sks]
    ksks = [ksk_gen(sks[i], sk, 0, 2, 30, ctx, add_noise=False) for i in range(N)]
    pk = public_key_gen(sk, ctx, add_noise=False)
    ct1 = encrypt_row_wise(
        pt1, 
        pk, 
        add_noise=False, 
        b_only=False
    )
    ct2 = encrypt_row_wise(pt2, pk, add_noise=False, b_only=False)   
    # 
    ksk_s2 = ksk_gen(
        SecretKey(sk.s.poly_mult(sk.s)),
        sk,
        0, 2, 30, ctx, add_noise=False
    )

    ct3 = ciphertext_mult_rrr(ct1, ct2, ksks, ksk_s2)
    res = decrypt_row_wise(ct3, sk)

    print("error:", (res - (mat1 @ mat2)).abs_max())

    



if __name__ == "__main__":
    ccmm_test()