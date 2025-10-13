from .park_scheme_basic import *
import numpy as np
from . import math_utils


class SecretKey:
    def __init__(self, s):
        self.s = s
        self.s_toep = math_utils.toep(self.s)


class PublicKey:
    def __init__(self, a, b, layer):
        self.a = a
        self.b = b
        self.a_toep = math_utils.toep(self.a)
        self.b_toep = math_utils.toep(self.b)
        self.layer = layer


def secret_key_gen(context: ParkContext):
    """生成钥匙"""
    s = math_utils.hwt(context.h, context.N)
    sk = SecretKey(s)
    return sk

def public_key_gen(sk: SecretKey, context: ParkContext, layer=-1, add_noise=True):
    """从私钥中生成公钥"""
    Q = context.mod_chain[layer]
    a = math_utils.uniform_mod_q(context.N, Q)
    b = - math_utils.poly_mult(a, sk.s)
    if add_noise:
        e = math_utils.discrete_gaussian(context.N, context.sigma, context.error_bound)
        b += e
    a = math_utils.mod_to(a, Q)
    b = math_utils.mod_to(b, Q)
    pk = PublicKey(a, b, layer)
    return pk

