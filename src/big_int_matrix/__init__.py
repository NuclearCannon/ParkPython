"""
# Big Int Matrix

在这个模块中，我们实现一个class BigIntMatrix，
它类似于ndarray(dtype=object)，以有符号无限长度整数为元素，并且有类似ndarray的shape, 切片等方法
之所以要设置这样一个类，是为了在numpy和其他业务代码之间加上一个中间层，
避免其他代码不小心使用了int64或者float64的ndarray来表示本该由无限长整数矩阵表示的数据。
而且，这也有助于后来将底层改为gmpy2


"""

from .matrix import BigIntMatrix