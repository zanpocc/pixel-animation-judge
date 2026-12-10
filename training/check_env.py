"""在训练机上跑一遍，确认环境就绪。用法：python3 check_env.py"""
import platform
import sys

print(f"Python: {sys.version.split()[0]} ({platform.system()} {platform.machine()})")

try:
    import torch
except ImportError:
    print("PyTorch: 未安装 -> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    sys.exit(1)

print(f"PyTorch: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"显存: {total:.1f}G")
    x = torch.randn(16, 3, 128, 128, device="cuda", dtype=torch.float16)
    print(f"混合精度试算通过: batch 16 x 128x128 张量已建好，{x.shape}")
    print("结论: 环境就绪，可以训 Judge 小模型。")
else:
    print("CUDA 不可用：检查显卡驱动，或改用 CPU / MPS 跑小规模验证。")
    try:
        print(f"MPS 可用: {torch.backends.mps.is_available()}")
    except Exception:
        pass
