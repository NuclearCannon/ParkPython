import numpy as np
from numbers import Integral
import math
from itertools import product
import random

from . import poly_mult

def check_all_int(array: np.ndarray):
    return True # 忽视check_all_int
    # assert array.dtype == object
    # if array.size == 0:
    #     return True
    # is_int_array = np.vectorize(lambda x: isinstance(x, int))(array)
    # return is_int_array.all()


class BigIntMatrix:
    def __init__(self, buf: np.ndarray):
        assert buf.dtype == object, f"buf.dtype == \"{buf.dtype}\".You must use np.ndaray(dtype=object) to init a BigIntMatrix!"
        assert check_all_int(buf)
        self.buf = buf

    @property
    def ndim(self) -> int:
        return self.buf.ndim

    @property
    def shape(self) -> tuple:
        return tuple(self.buf.shape)
    
    @property
    def size(self) -> int:
        size = self.buf.size
        assert size == math.prod(self.shape)
        return size
    
    @property
    def T(self):
        assert self.ndim == 2
        return BigIntMatrix(self.buf.T)
    
    @classmethod
    def zeros(cls, shape: tuple):
        return BigIntMatrix(np.zeros(shape=shape, dtype=object))
    
    @classmethod
    def randint(cls, low, high, shape: tuple):
        r = BigIntMatrix.zeros(shape)
        for indices in product(*[range(dim) for dim in shape]):
            r[indices] = random.randint(low, high-1)
        return r
    
    @classmethod
    def from_numpy(cls, array: np.ndarray):
        if not array.dtype in [np.int64, np.int32]:
            raise ValueError(f"from numpy: dtype is {array.dtype}")
        shape = tuple(array.shape)
        res = np.zeros(shape=shape, dtype=object)
        for indices in product(*[range(dim) for dim in shape]):
            res[indices] = int(array[indices])
        return BigIntMatrix(res)
    
    @classmethod
    def stack(cls, rows: list):
        for row in rows:
            assert isinstance(row, BigIntMatrix)
            assert row.ndim == 1
        rows_np = [row.buf for row in rows]
        return BigIntMatrix(np.stack(rows_np))
    
    def __getitem__(self, key):
        """
        获取元素或子矩阵
        
        参数:
            key: 
                int: 仅当self.ndim()==1时有效，表示取这个下标上的元素
                tuple: 仅当len(type)==self.ndim()时有效，表示取这个坐标上的元素
                slice: 这会返回一个新的BigIntMatrix对象，它和本对象共享缓冲区
        返回:
            单个元素或子矩阵
        """
        # TODO: 改进实现？
        if isinstance(key, (Integral, tuple)):
            result = self.buf[key]
            if isinstance(result, int):
                return result
            elif isinstance(result, np.ndarray):
                return BigIntMatrix(result)
            else:
                assert False, "Panic!"
            
        if isinstance(key, slice):
            return BigIntMatrix(self.buf[key])
        raise TypeError(f"BigIntMatrix.__getitem__: type(key)=={type(key)}")
    
    def get_row(self, row_idx: int):
        """如果getitem[i,:]会导致类型识别问题，可以使用这个"""
        assert self.ndim == 2
        return BigIntMatrix(self.buf[row_idx, :])
    
    def get_col(self, col_idx: int):
        """如果getitem[:,i]会导致类型识别问题，可以使用这个"""
        assert self.ndim == 2
        return BigIntMatrix(self.buf[:, col_idx])
    

    def __setitem__(self, key, value):
        """
        修改元素或子矩阵
        
        参数:
            key: 
                int: 仅当self.ndim()==1时有效，表示修改这个下标上的元素
                tuple: 仅当len(type)==self.ndim()时有效，表示修改这个坐标上的元素
                slice: 这会返回一个新的BigIntMatrix对象，它和本对象共享缓冲区，然后它会从目标位置拷贝
        """
        if isinstance(value, int):
            self.buf[key] = value
        elif isinstance(value, np.ndarray):
            assert check_all_int(value)
            self.buf[key] = value
        elif isinstance(value, BigIntMatrix):
            self.buf[key] = value.buf
        else:
            raise TypeError(f"BigIntMatrix.__setitem__: type(value)=={type(value)}")
    
    def __matmul__(self, other) -> "BigIntMatrix":
        """矩阵乘法"""
        assert isinstance(other, BigIntMatrix), f"type(other)={type(other)}"
        return BigIntMatrix(self.buf @ other.buf)
    

    def __mod__(self, q: int):
        """取余整数"""
        assert isinstance(q, int)
        assert q>=1
        return BigIntMatrix(self.buf % q)

    def __mul__(self, q: int):
        """乘以整数"""
        assert isinstance(q, int)
        return BigIntMatrix(self.buf * q)
    
    def __floordiv__(self, q: int):
        """除以整数"""
        assert isinstance(q, int)
        return BigIntMatrix(self.buf // q)

    def __add__(self, q: "int|BigIntMatrix"):
        """加上整数或者矩阵"""
        if isinstance(q, int):
            return BigIntMatrix(self.buf + q)
        elif isinstance(q, BigIntMatrix):
            assert self.shape == q.shape, f"left.shape={self.shape} but right.shape={q.shape}"
            return BigIntMatrix(self.buf + q.buf)
        else:
            raise TypeError(f"type(q)=={type(q)}")
    
    def __sub__(self, q: "int|BigIntMatrix"):
        """减去整数或者矩阵"""
        if isinstance(q, int):
            return BigIntMatrix(self.buf - q)
        elif isinstance(q, BigIntMatrix):
            assert self.shape == q.shape
            return BigIntMatrix(self.buf - q.buf)
        else:
            raise TypeError(f"type(q)=={type(q)}")
    
    def __neg__(self):
        return BigIntMatrix(-self.buf)
    def mod_to(self, q: int):
        half = q//2
        return (self+half)%q - half
    
    



    def abs_max(self) -> int:
        return np.max(np.abs(self.buf))

    def poly_mult(self, other: "BigIntMatrix") -> "BigIntMatrix":
        assert self.ndim == other.ndim == 1
        assert self.shape == other.shape
        a = self.buf    # np.ndarray, dtype=object(实为Python原生int，使用原生int是因为它无限长度)
        b = other.buf   # 同上
        # c = poly_mult.poly_mult_np_roll(a, b, None)
        c = poly_mult.poly_mult_np_convolve(a, b, None)
        # c = poly_mult.poly_mult_naive(a, b, None)

        return BigIntMatrix(c)

    def __str__(self):
        return f"BigIntMatrix(\n{self.buf}\n)"
    
    def copy(self):
        return BigIntMatrix(self.buf.copy())
    
    def reshape(self, shape):
        return BigIntMatrix(self.buf.reshape(shape))
    
    def __eq__(self, value: "int|BigIntMatrix") -> bool:
        if isinstance(value, int):
            return (self.buf == value).all()
        elif isinstance(value, BigIntMatrix):
            return (self.buf == value.buf).all()
        else:
            raise TypeError("")
        
    def to_list(self) -> list[int]:
        """转为列表，方便多项式操作"""
        return self.buf.tolist()
    
    @classmethod
    def from_list(cls, list_ints: list):
        return BigIntMatrix(np.array(list_ints, dtype=object))
    
    def roll(self, k):
        return BigIntMatrix(np.roll(self.buf, k))
    

    def toep(self):
        assert self.ndim == 1
        n = self.size
        poly_np = self.buf  # 获取底层 numpy 数组
        
        # 生成所有 j - i 的索引
        i, j = np.indices((n, n))
        idx = (j - i) % (2 * n)  # 处理负索引
        
        # 根据索引填充矩阵
        mask = (j >= i)          # j >= i 的位置填 poly[j-i]，否则填 -poly[j-i+n]
        values = np.where(mask, poly_np[idx % n], -poly_np[idx % n])
        
        return BigIntMatrix(values)