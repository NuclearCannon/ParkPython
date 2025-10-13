# 定义加密和解密
import numpy as np

from . import math_utils
from .park_scheme_basic import ParkContext, PlainText, CryptedTextCol, CryptedTextRow
from .park_key import PublicKey, SecretKey, secret_key_gen, public_key_gen


def encrypt_row_wise(pt: PlainText, pk: PublicKey, add_noise=True):
    """加密-行优先"""
    N = pt.context.N
    Q = pt.context.input_layer_mod()
    V = math_utils.zo(n=N*N, rho=0.5).reshape((N, N))
    A = V @ pk.a_toep
    B = V @ pk.b_toep + pt.mat
    if add_noise:
        A += math_utils.discrete_gaussian(N*N, sigma=pt.context.sigma, R=pt.context.error_bound).reshape((N,N))
        B += math_utils.discrete_gaussian(N*N, sigma=pt.context.sigma, R=pt.context.error_bound).reshape((N,N))
    A = math_utils.mod_to(A, Q)
    B = math_utils.mod_to(B, Q)
    return CryptedTextRow(A, B, pt.context, pt.context.input_layer_mod())

def encrypt_col_wise(pt: PlainText, pk: PublicKey, add_noise=True):
    """加密-列优先"""
    N = pt.context.N
    Q = pt.context.input_layer_mod()
    V = math_utils.zo(n=N * N, rho=0.5).reshape((N, N))
    A = pk.a_toep.T @ V
    B = pk.b_toep.T @ V  + pt.mat
    if add_noise:
        A += math_utils.discrete_gaussian(N*N, sigma=pt.context.sigma, R=pt.context.error_bound).reshape((N,N))
        B += math_utils.discrete_gaussian(N*N, sigma=pt.context.sigma, R=pt.context.error_bound).reshape((N,N))
    A = math_utils.mod_to(A, Q)
    A = math_utils.mod_to(A, Q)
    B = math_utils.mod_to(B, Q)
    return CryptedTextCol(A, B, pt.context, pt.context.input_layer_mod())


def decrypt_row_wise(ct: CryptedTextRow, sk: SecretKey):
    """解密-行优先"""
    res = ct.a @ sk.s_toep + ct.b
    res = math_utils.mod_to(res, ct.mod)
    return res

def decrypt_col_wise(ct: CryptedTextCol, sk: SecretKey):
    """解密-列优先"""
    res = sk.s_toep.T @ ct.a + ct.b
    res = math_utils.mod_to(res, ct.mod)
    return res


def enc_dec_test():


    ctx = ParkContext(16, h=5, sigma=4, mod_chain=[9999])

    for i in range(100):
        mat = np.random.randint(0, 1000, (16, 16))
        pt = PlainText(mat, ctx)
        sk = secret_key_gen(ctx)
        pk = public_key_gen(sk, ctx, False)
        ct1 = encrypt_row_wise(pt, pk, False)
        ct2 = encrypt_col_wise(pt, pk, False)
        r1 = decrypt_row_wise(ct1, sk)
        r2 = decrypt_col_wise(ct2, sk)
        e1 = np.max(np.abs(r1 - mat))
        e2 = np.max(np.abs(r2 - mat))
        print(e1, e2)


if __name__ == '__main__':
    enc_dec_test()