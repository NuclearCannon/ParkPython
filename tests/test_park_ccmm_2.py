import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import numpy as np
import math
from src.park.park_scheme_basic import ParkContext, PlainText
from src.park.park_key import secret_key_gen, SecretKey, public_key_gen
from src.park.key_switch import ksk_gen
from src.park.enc_dec import encrypt_col_wise, decrypt_col_wise, encrypt_row_wise, decrypt_row_wise
from src.park import math_utils
from src.park.ccmm import ciphertext_mult_rrr
from src.big_int_matrix import BigIntMatrix
print("test park ccmm")

# 配置各参数


N = 128          # 矩阵边长
mat_bound = 100  # 原始浮点数明文的每一位的绝对值的上限
Delta = 10000000
add_noise_pk = True
add_noise_ksks = True
add_noise_s2 = True
add_noise_enc = True
# Q = 999999   # 模数。本代码仅做一次矩阵乘法，不切换模数
Q = 999_999_999_999_999_999_999_999   # 模数。本代码仅做一次矩阵乘法，不切换模数
# HXC: 如果误差太大，那就是Delta太小；如果Delta调大了误差反而更大，那说明爆模数了，把模数调大！
ksk_T = 2
ksk_L = int(math.log(Q, ksk_T))+3

ctx = ParkContext(
    N=N,
    h=N//4,
    sigma=4,
    mod_chain=[Q]
)

# 生成各钥

print("gen keys")
time_last = time.time()
sk = secret_key_gen(ctx)
sks = [math_utils.automorphism(sk.s, 2*i+1) for i in range(N)]
sks = [SecretKey(s) for s in sks]
ksks = [ksk_gen(sks[i], sk, 0, ksk_T, ksk_L, ctx, add_noise=add_noise_ksks) for i in range(N)]  # 有问题啊
pk = public_key_gen(sk, ctx, add_noise=add_noise_pk)
ksk_s2 = ksk_gen(
    SecretKey(
        sk.s.poly_mult(sk.s)
    ),
    sk,
    0, ksk_T, ksk_L, ctx, add_noise=add_noise_s2
)
print("time cost: ", time.time()-time_last)
time_last = time.time()
# 生成初始矩阵
print("gen mats")
# mat1_f = np.random.randint(0, mat_bound, (N,N)).astype(float)
# mat2_f = np.random.randint(0, mat_bound, (N,N)).astype(float)

mat1_f = (2*np.random.random((N,N))-1)*mat_bound
mat2_f = (2*np.random.random((N,N))-1)*mat_bound

mat1_r = np.round(mat1_f * Delta).astype(int)
mat2_r = np.round(mat2_f * Delta).astype(int)

assert np.max(np.abs(mat1_r.astype(float)/Delta - mat1_f)) < 0.1    # 确保四舍五入过程不引发问题
assert np.max(np.abs(mat2_r.astype(float)/Delta - mat2_f)) < 0.1


mat1 = BigIntMatrix.from_numpy(mat1_r)
mat2 = BigIntMatrix.from_numpy(mat2_r)
print("time cost: ", time.time()-time_last)
time_last = time.time()
# 构造明文对象
print("gen pts")
pt1 = PlainText(mat1, ctx)
pt2 = PlainText(mat2, ctx)
print("time cost: ", time.time()-time_last)
time_last = time.time()
# 加密
print("enc")
ct1 = encrypt_row_wise(pt1, pk, add_noise=add_noise_enc, b_only=False)
ct2 = encrypt_row_wise(pt2, pk, add_noise=add_noise_enc, b_only=False)
print("time cost: ", time.time()-time_last)
time_last = time.time()
print("ccmm")

# 相乘

ct3 = ciphertext_mult_rrr(ct1, ct2, ksks, ksk_s2)
print("time cost: ", time.time()-time_last)
time_last = time.time()

print("dec")
print("time cost: ", time.time()-time_last)
time_last = time.time()
mat_result = decrypt_row_wise(ct3, sk)
mat_result = np.array(mat_result.to_list(), dtype=float)
mat_result /= (Delta**2)

mat_correct = mat1_f @ mat2_f               # 标准结果
error = mat_result - mat_correct

print("time cost: ", time.time()-time_last)
print("max(error):", np.max(np.abs(error)))
