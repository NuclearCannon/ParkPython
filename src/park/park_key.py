from .park_scheme_basic import *
import numpy as np
from . import math_utils, BigIntMatrix

def toep(poly: BigIntMatrix) -> BigIntMatrix:
    assert poly.ndim == 1
    n = poly.size
    res = BigIntMatrix.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if j>=i:
                res[i,j] = poly[j-i]
            else:
                res[i,j] = -poly[j-i+n]
    return res



class SecretKey:
    def __init__(self, s: BigIntMatrix):
        self.s = s
        self.s_toep = toep(self.s)


class PublicKey:
    def __init__(self, a, b, layer):
        self.a = a
        self.b = b
        self.a_toep = toep(self.a)
        self.b_toep = toep(self.b)
        self.layer = layer


def secret_key_gen(context: ParkContext):
    """生成钥匙"""
    s = math_utils.hwt(context.h, context.N)
    s = BigIntMatrix.from_numpy(s)
    sk = SecretKey(s)
    return sk

def public_key_gen(sk: SecretKey, context: ParkContext, layer=-1, add_noise=True):
    """从私钥中生成公钥"""
    Q = context.mod_chain[layer]
    a = math_utils.uniform_mod_q(context.N, Q)
    a = BigIntMatrix.from_numpy(a)
    b = - (a.poly_mult(sk.s))
    if add_noise:
        e = math_utils.discrete_gaussian(context.N, context.sigma, context.error_bound)
        e = BigIntMatrix.from_numpy(e)
        b += e
    a = a % Q
    b = b % Q
    pk = PublicKey(a, b, layer)
    return pk

