import numpy as np
from .park_key import SecretKey, public_key_gen
from .enc_dec import encrypt_row_wise
from .park_scheme_basic import PlainText, ParkContext, CryptedTextRow
from . import math_utils
import math

class KeySwitchingKey:
    def __init__(self, T, L, Q, ct: CryptedTextRow) -> None:
        self.T = T
        self.L = L
        self.ct = ct
        self.Q = Q


def ksk_gen(sk_from: SecretKey, sk_to: SecretKey, layer, T, L, ctx: ParkContext, add_noise):
    """
    生成Key Switching Key
    T: 分解基。系数会被分解为{1,T,T^2,...,T^{L-1}}
    L: 如上。
    必须有T^L>=Q以确保系数能被分解
    """
        
    # 生成规则：生成L个密文，用sk_to加密，第i个密文加密的内容是sk_from * T^i
    s = sk_from.s.copy()
    pt = []
    for i in range(L):
        pt.append(s.copy())
        s *= T
    pt = np.stack(pt)
    pt = PlainText(pt, ctx)
    pk = public_key_gen(sk_to, ctx, layer, add_noise)
    ct = encrypt_row_wise(pt, pk, add_noise)
    return KeySwitchingKey(T,L,ctx.mod_chain[layer],ct)


def key_switch(ct_a: np.ndarray, ct_b: np.ndarray, ksk: KeySwitchingKey):
    """执行Key Switch"""
    T = ksk.T
    L = ksk.L
    # 我们会对ct中的第i条密文使用第i个ksk
    assert ct_a.shape[0] == ct_b.shape[0] == ksk.ct.a.shape[1]
    N = ct_a.shape[0]
    # 分解ct_a
    ct_a_split = []
    a = ct_a.copy()
    # 这里必须得往上模才行，用[0,Q-1]而不是[-Q/2,Q/2]
    a %= ksk.Q
    assert (0<=a).all()
    assert (a<ksk.Q).all()

    for i in range(L):
        # 提取ct_a在T^i上的分量
        ct_a_split.append(a % T)
        a //= T
    assert (a==0).all() # 确认被完全分解
    
    # 构造新密文
    a_new = np.zeros((N,))
    b_new = ct_b.copy()
    for i in range(L):
        # TODO: 性能优化点？
        a_new += math_utils.poly_mult(ct_a_split[i], ksk.ct.a[i])
        b_new += math_utils.poly_mult(ct_a_split[i], ksk.ct.b[i])

    return a_new, b_new



def key_switch_test():
    # 构造一个单行密文
    from .park_key import secret_key_gen, public_key_gen
    from .enc_dec import decrypt_row_wise



    N = 8
    mat = np.random.randint(0, 100, (1,N))
    ctx = ParkContext(N, 8, 4, [999])
    pt = PlainText(mat, ctx)
    sk1 = secret_key_gen(ctx)
    sk2 = secret_key_gen(ctx)
    pk1 = public_key_gen(sk1, ctx, -1, False)   # 无噪声公钥
    ksk = ksk_gen(sk1, sk2, -1, 2, 22, ctx, False)
    ct1 = encrypt_row_wise(pt, pk1, False)   # 无噪声加密
    assert (decrypt_row_wise(ct1, sk1) == mat).all()    # 确认加密本身正确
    ct1_a, ct1_b = ct1.a.reshape((N,)), ct1.b.reshape((N,))
    ct2_a, ct2_b = key_switch(ct1_a, ct1_b, ksk)
    ct2_a = ct2_a.reshape((1,N))
    ct2_b = ct2_b.reshape((1,N))
    ct2 = CryptedTextRow(ct2_a,ct2_b,ctx,ct1.mod)
    res = decrypt_row_wise(ct2, sk2)
    print(np.max(np.abs(mat-res)))
    print(mat)
    print(res)
    if np.max(np.abs(mat-res))==0:
        print("success")
    else:
        print("fail")

if __name__ == "__main__":
    key_switch_test()