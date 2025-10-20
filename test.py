import numpy as np

a = np.zeros(shape=(5,5), dtype=object)

print(a)
print(type(a[0,0]))
a[0,0] = "123"
print(a)
print(a.dtype)
a = a.astype(int)

print(a)
print(a.dtype)