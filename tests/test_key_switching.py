import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import numpy as np
import math
from src.park.park_scheme_basic import ParkContext, PlainText, CryptedTextRow
from src.park.park_key import secret_key_gen, SecretKey, public_key_gen
from src.park.key_switch import ksk_gen, key_switch
from src.park.enc_dec import encrypt_col_wise, decrypt_col_wise, encrypt_row_wise, decrypt_row_wise
from src.park import math_utils
from src.park.ccmm import ciphertext_mult_rrr
from src.big_int_matrix import BigIntMatrix



N = 8
mat = BigIntMatrix.randint(0, 100, (1,N))
ctx = ParkContext(N, 8, 4, [999999])
pt = PlainText(mat, ctx)
sk1 = secret_key_gen(ctx)
sk2 = secret_key_gen(ctx)
pk1 = public_key_gen(sk1, ctx, -1, add_noise=True)
ksk = ksk_gen(sk1, sk2, -1, 2, 22, ctx, add_noise=True)
ct1 = encrypt_row_wise(pt, pk1, add_noise=True)


ct1_a, ct1_b = ct1.a.reshape((N,)), ct1.b.reshape((N,))
ct2_a, ct2_b = key_switch(ct1_a, ct1_b, ksk)
ct2_a = ct2_a.reshape((1,N))
ct2_b = ct2_b.reshape((1,N))
ct2 = CryptedTextRow(ct2_a,ct2_b,ctx,ct1.mod)
res = decrypt_row_wise(ct2, sk2)
res2 = decrypt_row_wise(ct1, sk1)

print(mat)
print(res2)
print(res)
