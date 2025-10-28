from .park_key import SecretKey, public_key_gen
from .enc_dec import encrypt_row_wise
from .park_scheme_basic import PlainText, ParkContext, CiphertextRow
from . import BigIntMatrix


class KeySwitchingKey:
    def __init__(self, T, L, Q, ct: CiphertextRow) -> None:
        self.T = T
        self.L = L
        self.ct = ct
        self.Q = Q
        # 保存ct的每一行的Toep
        a_toep = []
        b_toep = []
        for i in range(L):
            a_toep.append(self.ct.a.get_row(i).toep())
            b_toep.append(self.ct.b.get_row(i).toep())
        self.a_toep = a_toep
        self.b_toep = b_toep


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
    pt = BigIntMatrix.stack(pt)
    pt = PlainText(pt, ctx)
    pk = public_key_gen(sk_to, ctx, layer, add_noise)
    ct = encrypt_row_wise(pt, pk, add_noise)
    return KeySwitchingKey(T,L,ctx.mod_chain[layer],ct)


def key_switch(ct_a: BigIntMatrix, ct_b: BigIntMatrix, ksk: KeySwitchingKey):
    """执行Key Switch"""
    T = ksk.T
    L = ksk.L
    assert ct_a.shape[0] == ct_b.shape[0] == ksk.ct.a.shape[1]
    N = ct_a.shape[0]
    # 分解ct_a
    ct_a_split = []
    a = ct_a.copy()
    # 这里必须得往上模才行，用[0,Q-1]而不是[-Q/2,Q/2]
    a %= ksk.Q

    for i in range(L):
        # 提取ct_a在T^i上的分量
        ct_a_split.append(a % T)
        a = a // T
    assert (a==0).all() # 确认被完全分解
    
    # 构造新密文
    a_new = BigIntMatrix.zeros((N,))
    b_new = ct_b.copy()
    for i in range(L):
        # TODO: 性能优化点？
        # 与其让ct_a_split[i]多项式地乘以ksk中第i条a，不如让后者成为Toep
        # a_new += ct_a_split[i].poly_mult(ksk.ct.a[i,:])
        # b_new += ct_a_split[i].poly_mult(ksk.ct.b[i,:])
        a_new += ct_a_split[i] @ ksk.a_toep[i]
        b_new += ct_a_split[i] @ ksk.b_toep[i]

    return a_new, b_new

def key_switch_batch(ct_a: BigIntMatrix, ct_b: BigIntMatrix, ksk: KeySwitchingKey):
    """执行Key Switch"""
    T = ksk.T
    L = ksk.L
    assert ct_a.shape[1] == ct_b.shape[1] == ksk.ct.a.shape[1]
    ctn = ct_a.shape[0]     # 密文数量
    
    N = ct_a.shape[1]
    # 分解ct_a
    ct_a_split = []
    a = ct_a.copy()
    # 这里必须得往上模才行，用[0,Q-1]而不是[-Q/2,Q/2]
    a %= ksk.Q

    for i in range(L):
        # 提取ct_a在T^i上的分量
        ct_a_split.append(a % T)
        a = a // T
    assert (a==0).all() # 确认被完全分解
    
    # 构造新密文
    a_new = BigIntMatrix.zeros((ctn, N))
    b_new = ct_b.copy()
    for i in range(L):
        # TODO: 性能优化点？
        # 与其让ct_a_split[i]多项式地乘以ksk中第i条a，不如让后者成为Toep
        # a_new += ct_a_split[i].poly_mult(ksk.ct.a[i,:])
        # b_new += ct_a_split[i].poly_mult(ksk.ct.b[i,:])
        a_new += ct_a_split[i] @ ksk.a_toep[i]
        b_new += ct_a_split[i] @ ksk.b_toep[i]

    return a_new, b_new

def key_switch_test():
    # 构造一个单行密文
    from .park_key import secret_key_gen, public_key_gen
    from .enc_dec import decrypt_row_wise



    N = 8
    mat = BigIntMatrix.randint(0, 100, (1,N))
    ctx = ParkContext(N, 8, 4, [999])
    pt = PlainText(mat, ctx)
    sk1 = secret_key_gen(ctx)
    sk2 = secret_key_gen(ctx)
    pk1 = public_key_gen(sk1, ctx, -1, False)   # 无噪声公钥
    ksk = ksk_gen(sk1, sk2, -1, 2, 22, ctx, False)
    ct1 = encrypt_row_wise(pt, pk1, False)   # 无噪声加密
    assert decrypt_row_wise(ct1, sk1) == mat    # 确认加密本身正确
    ct1_a, ct1_b = ct1.a.reshape((N,)), ct1.b.reshape((N,))
    ct2_a, ct2_b = key_switch(ct1_a, ct1_b, ksk)
    ct2_a = ct2_a.reshape((1,N))
    ct2_b = ct2_b.reshape((1,N))
    ct2 = CiphertextRow(ct2_a,ct2_b,ctx,ct1.mod)
    res = decrypt_row_wise(ct2, sk2)
    print((mat-res).abs_max())
    print(mat)
    print(res)
    if (mat-res).abs_max()==0:
        print("success")
    else:
        print("fail")

if __name__ == "__main__":
    key_switch_test()