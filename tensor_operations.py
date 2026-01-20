import torch

# 1. 创建两个PyTorch张量（与Numpy张量对应）
torch_tensor1 = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
torch_tensor2 = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.float32)
torch_tensor3 = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)

print("\n=== PyTorch 张量运算 ===")
print("张量1：")
print(torch_tensor1)
print("张量2：")
print(torch_tensor2)
print("张量3：")
print(torch_tensor3)

# 2. 元素级加减乘除
torch_add = torch_tensor3 + torch_tensor3
torch_sub = torch_tensor3 - torch_tensor3
torch_mul = torch_tensor3 * torch_tensor3
torch_div = torch_tensor3 / torch_tensor3

print("\n元素级加法结果：")
print(torch_add)
print("元素级减法结果：")
print(torch_sub)
print("元素级乘法结果：")
print(torch_mul)
print("元素级除法结果：")
print(torch_div)

# 3. 矩阵乘法
torch_matmul = torch.matmul(torch_tensor1, torch_tensor2)
print("\n矩阵乘法结果（2x3 * 3x2）：")
print(torch_matmul)