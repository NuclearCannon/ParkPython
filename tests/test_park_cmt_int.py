# 方法2：或者先修改sys.path
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import numpy as np
import math
from src.park.park_scheme_basic import ParkContext, PlainText
from src.park.park_key import secret_key_gen, SecretKey, public_key_gen
from src.park.key_switch import ksk_gen
from src.park.enc_dec import encrypt_col_wise, decrypt_col_wise, encrypt_row_wise, decrypt_row_wise
from src.park import math_utils
from src.park.ccmm import ciphertext_mult_rrr
from src.park.cmt import ciphertext_transpose_r2c
from src.big_int_matrix import BigIntMatrix
print("test park ccmm")

# 配置各参数


N = 4          # 矩阵边长
mat_bound = 100  # 原始浮点数明文的每一位的绝对值的上限
add_noise_pk = False
add_noise_ksks = True
add_noise_enc = False
# Q = 999999   # 模数。本代码仅做一次矩阵乘法，不切换模数
Q = 999_999_999   # 模数。本代码仅做一次矩阵乘法，不切换模数
ksk_T = 2
ksk_L = int(math.log(Q, ksk_T))+3

ctx = ParkContext(
    N=N,
    h=N//2,
    sigma=4,
    mod_chain=[Q]
)

# 生成各钥

sk = secret_key_gen(ctx)


ksks = []
for i in range(N):
    # 生成s(X^{2i+1})->s(X)的Key Switching Key
    s = sk.s
    s = math_utils.automorphism(s, 2*i+1)
    s = SecretKey(s)
    ksk = ksk_gen(s, sk, 0, ksk_T, ksk_L, ctx, add_noise=add_noise_ksks)
    ksks.append(ksk)

pk = public_key_gen(sk, ctx, add_noise=add_noise_pk)



mat1_f = np.random.randint(0, mat_bound, (N,N), dtype=int)
mat1 = BigIntMatrix.from_numpy(mat1_f)

# 构造明文对象
pt1 = PlainText(mat1, ctx)

# 加密
ct1 = encrypt_row_wise(pt1, pk, add_noise=add_noise_enc, b_only=False)  # if b_only, then error = 0
ct2 = ciphertext_transpose_r2c(ct1.scale(1, N), ksks)

mat_result = decrypt_col_wise(ct2, sk)
mat_result = np.array(mat_result.to_list(), dtype=int)

error = mat_result - mat1_f

print("error:")
print(error)
print("max(error):", np.max(np.abs(error)))
