# setup.py
#
# Build recipe for the compiled part of nano-serve. Lists the C++/CUDA files
# and names the module they become. PyTorch's helpers handle all the compiler
# flags, include paths, and nvcc calls.
#
# Build (venv active, from the project folder):
#   TORCH_CUDA_ARCH_LIST=8.9 python setup.py build_ext --inplace
#
# 8.9 = my RTX 4070's architecture, so it only compiles for my GPU (faster).
# --inplace drops the .so into nanoserve/ so `from nanoserve import _core` works.

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="nanoserve",
    packages=["nanoserve"],
    ext_modules=[
        CUDAExtension(
            name="nanoserve._core",  # ends up as nanoserve/_core....so
            # Each file compiles to a .o, then they're all linked into one .so.
            # New C++/CUDA files (scheduler, allocator, kernels) go here.
            sources=[
                "csrc/bindings.cpp",
                "csrc/add_kernel.cu",
            ],
        ),
    ],
    # PyTorch's build step: nvcc for .cu, g++ for .cpp, ninja for parallel builds.
    cmdclass={"build_ext": BuildExtension},
)
