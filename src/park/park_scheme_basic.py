# 定义明文和密文类
import numpy as np
from . import math_utils

class ParkContext(object):
    """定义Park方案下的上下文定义，如N的取值"""
    def __init__(self, N, h, sigma, mod_chain):
        self.N = N      # 多项式长度、矩阵边长
        self.h = h   # 密钥稀疏程度
        self.sigma = sigma        # 噪声标准差
        self.error_bound = 6*sigma    # 离散高斯分布上界
        self.mod_chain = mod_chain

    def input_layer_mod(self):
        return self.mod_chain[-1]



class PlainText(object):
    """明文矩阵"""
    def __init__(self, mat: np.ndarray, context: ParkContext):
        assert mat.ndim == 2
        self.mat = mat
        self.context = context

    def shape(self):
        return tuple(self.mat.shape)

    def size(self):
        return self.mat.size

class CryptedTextRow(object):
    """密文矩阵-行优先"""
    def __init__(self, a: np.ndarray, b: np.ndarray, context: ParkContext, mod: int):
        assert a.ndim == b.ndim == 2
        assert a.shape[0] == b.shape[0]
        assert a.shape[1] == b.shape[1] == context.N
        self.a = a
        self.b = b
        self.context = context
        self.mod = mod
        self.ct_num = a.shape[0]


class CryptedTextCol(object):
    """密文矩阵-列优先"""
    def __init__(self, a: np.ndarray, b: np.ndarray, context: ParkContext, mod: int):
        assert a.ndim == b.ndim == 2
        assert a.shape[1] == b.shape[1]
        assert a.shape[0] == b.shape[0] == context.N
        self.a = a
        self.b = b
        self.context = context
        self.mod = mod
        self.ct_num = a.shape[1]


def row2col(ct: CryptedTextRow) -> CryptedTextCol:
    return CryptedTextCol(
        a=ct.a.T,
        b=ct.b.T,
        context=ct.context,
        mod=ct.mod
    )

def col2row(ct: CryptedTextCol) -> CryptedTextRow:
    return CryptedTextRow(
        a=ct.a.T,
        b=ct.b.T,
        context=ct.context,
        mod=ct.mod
    )