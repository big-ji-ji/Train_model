import torch.cuda

# 默认没有设置过cuda时,CUDA available结果是False,如果设置后是True
print("CUDA是否可用:", torch.cuda.is_available())  # True
print("CUDA版本:", torch.version.cuda)  # 12.1
print("PyTorch版本:", torch.__version__)  # 2.2.0+cu121
print("电脑上GPU数量:", torch.cuda.device_count())  # 1
if torch.cuda.is_available():
    # NVIDIA GeForce RTX 3060 Laptop GPU
    print("当前使用的GPU版本:", torch.cuda.get_device_name(torch.cuda.current_device()))

# 测试 NumPy是否兼容
import numpy as np

print(f"NumPy 版本: {np.__version__}")  # 1.26.4

# 测试 NumPy 和 PyTorch 互操作性
x = torch.tensor([1, 2, 3])
y = x.numpy()  # 转换为 NumPy 数组
print(f"转换测试成功: {type(y)}") # 转换测试成功: <class 'numpy.ndarray'>
