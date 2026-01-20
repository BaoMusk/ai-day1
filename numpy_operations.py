import numpy as np

# 1. 创建两个Numpy张量（二维，方便演示矩阵乘法）
np_tensor1 = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
np_tensor2 = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32)
np_tensor3 = np.array([[1, 2], [3, 4]], dtype=np.float32)

print("=== Numpy 张量运算 ===")
print("张量1：")
print(np_tensor1)
print("张量2：")
print(np_tensor2)
print("张量3：")
print(np_tensor3)

# 2. 元素级加减乘除（注意：形状需一致，这里用张量3演示）
np_add = np_tensor3 + np_tensor3  # 加法
np_sub = np_tensor3 - np_tensor3  # 减法
np_mul = np_tensor3 * np_tensor3  # 乘法（元素级，非矩阵乘法）
np_div = np_tensor3 / np_tensor3  # 除法

print("\n元素级加法结果：")
print(np_add)
print("元素级减法结果：")
print(np_sub)
print("元素级乘法结果：")
print(np_mul)
print("元素级除法结果：")
print(np_div)

# 3. 矩阵乘法（张量1：2x3，张量2：3x2，结果为2x2）
np_matmul = np.matmul(np_tensor1, np_tensor2)
print("\n矩阵乘法结果（2x3 * 3x2）：")
print(np_matmul)