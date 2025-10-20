# 定义明文和密文类
from . import math_utils, BigIntMatrix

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
    def __init__(self, mat: BigIntMatrix, context: ParkContext):
        assert mat.ndim == 2
        self.mat = mat
        self.context = context

    def shape(self):
        return tuple(self.mat.shape)

    def size(self):
        return self.mat.size

class CryptedText:
    """密文矩阵"""
    def __init__(self, a: BigIntMatrix, b: BigIntMatrix, context: ParkContext, mod: int):
        assert a.ndim == b.ndim == 2
        assert a.shape[0] == b.shape[0]
        assert a.shape[1] == b.shape[1]
        self.a = a
        self.b = b
        self.context = context
        self.mod = mod
        self.ct_num = a.shape[0]

    def module(self) -> int:
        return self.mod
    
    def scale_inplace(self, mult, div):
        """乘以mult再除以div（原地操作）"""
        Q = self.module()
        K = math_utils.mod_inverse(div, Q) * mult % Q
        self.a *= K
        self.a %= Q
        self.b *= K
        self.b %= Q

    def scale(self, mult, div):
        """乘以mult再除以div（返回新对象）"""
        Q = self.module()
        K = math_utils.mod_inverse(div, Q) * mult % Q
        return self.__class__(self.a * K % Q,self.b * K % Q,self.context, self.mod)




class CryptedTextRow(CryptedText):
    """密文矩阵-行优先"""
    def __init__(self, a: BigIntMatrix, b: BigIntMatrix, context: ParkContext, mod: int):
        assert a.shape[1] == b.shape[1] == context.N
        super().__init__(a,b,context,mod)



class CryptedTextCol(CryptedText):
    """密文矩阵-列优先"""
    def __init__(self, a: BigIntMatrix, b: BigIntMatrix, context: ParkContext, mod: int):
        assert a.shape[0] == b.shape[0] == context.N
        super().__init__(a,b,context,mod)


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