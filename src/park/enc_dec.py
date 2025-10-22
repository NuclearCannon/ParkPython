# 定义加密和解密
from . import math_utils, BigIntMatrix
from .park_scheme_basic import ParkContext, PlainText, CryptedTextCol, CryptedTextRow
from .park_key import PublicKey, SecretKey, secret_key_gen, public_key_gen


def encrypt_row_wise(pt: PlainText, pk: PublicKey, add_noise=True, b_only=False):
    """加密-行优先"""
    N = pt.context.N
    Q = pt.context.mod_chain[pk.layer]
    pt_size = pt.size()
    pt_shape = pt.shape()   # (条数, N)
    assert pt_shape[1] == N
    if b_only:
        A = BigIntMatrix.zeros(pt_shape)
        B = pt.mat.copy()
    else:
        V = math_utils.zo(n=pt_size, rho=0.5).reshape(pt_shape)
        V = BigIntMatrix.from_numpy(V)
        A = V @ pk.a_toep
        B = V @ pk.b_toep + pt.mat
    if add_noise:
        E = math_utils.discrete_gaussian(pt_size, sigma=pt.context.sigma, R=pt.context.error_bound).reshape(pt_shape)
        E = BigIntMatrix.from_numpy(E)
        A += E
        E = math_utils.discrete_gaussian(pt_size, sigma=pt.context.sigma, R=pt.context.error_bound).reshape(pt_shape)
        E = BigIntMatrix.from_numpy(E)
        B += E
    A = A % Q
    B = B % Q
    return CryptedTextRow(A, B, pt.context, pt.context.input_layer_mod())

def encrypt_col_wise(pt: PlainText, pk: PublicKey, add_noise=True, b_only=False):
    """加密-列优先"""
    # 间接实现以提高代码复用
    pt_t = PlainText(pt.mat.T, pt.context)
    ct_r = encrypt_row_wise(pt_t, pk, add_noise, b_only)
    return CryptedTextCol(ct_r.a.T, ct_r.b.T, pt.context, pt.context.input_layer_mod())


def decrypt_row_wise(ct: CryptedTextRow, sk: SecretKey):
    """解密-行优先"""
    res = ct.a @ sk.s_toep + ct.b
    res = res.mod_to(ct.mod)
    return res

def decrypt_col_wise(ct: CryptedTextCol, sk: SecretKey):
    """解密-列优先"""
    res = sk.s_toep.T @ ct.a + ct.b
    res = res.mod_to(ct.mod)
    return res


def enc_dec_test():


    ctx = ParkContext(16, h=5, sigma=4, mod_chain=[9999])

    for i in range(100):
        mat = BigIntMatrix.randint(0, 1000, (16, 16))
        pt = PlainText(mat, ctx)
        sk = secret_key_gen(ctx)
        pk = public_key_gen(sk, ctx, add_noise=False)
        ct1 = encrypt_row_wise(pt, pk, add_noise=False)
        ct2 = encrypt_col_wise(pt, pk, add_noise=False)
        r1 = decrypt_row_wise(ct1, sk)
        r2 = decrypt_col_wise(ct2, sk)
        e1 = (r1-mat).abs_max()
        e2 = (r2-mat).abs_max()
        if e1 != 0 or e1 != 0:
            print(e1, e2)
            raise ValueError("error is too high!")
        


def enc_dec_test_2():
    ctx = ParkContext(16, h=5, sigma=4, mod_chain=[9999])
    for i in range(100):
        mat = BigIntMatrix.randint(0, 1000, (10, 16))
        pt = PlainText(mat, ctx)
        sk = secret_key_gen(ctx)
        pk = public_key_gen(sk, ctx, add_noise=False)
        ct = encrypt_row_wise(pt, pk, add_noise=False)
        r = decrypt_row_wise(ct, sk)
        e = (r-mat).abs_max()
        if e != 0:
            print(e)
            raise ValueError("error is too high!")
    for i in range(100):
        mat = BigIntMatrix.randint(0, 1000, (16, 10))
        pt = PlainText(mat, ctx)
        sk = secret_key_gen(ctx)
        pk = public_key_gen(sk, ctx, add_noise=False)
        ct = encrypt_col_wise(pt, pk, add_noise=False)
        r = decrypt_col_wise(ct, sk)
        e = (r-mat).abs_max()
        if e != 0:
            print(e)
            raise ValueError("error is too high!")


if __name__ == '__main__':
    enc_dec_test()
    enc_dec_test_2()