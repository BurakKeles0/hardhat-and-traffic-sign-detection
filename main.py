import torch

print(torch.__version__)
print("CUDA Kullanılabiliyor mu?", torch.cuda.is_available())
print("CUDA Sürümü:", torch.version.cuda)

print("finished")
