// add_kernel.cu
//
// My first CUDA kernel: out = a + b on the GPU. The math doesn't matter. It's
// here to prove the toolchain works (nvcc + g++ + PyTorch + Python).
//
// Two parts:
//   - add_kernel: runs on the GPU, once per thread. Each thread adds one element.
//   - add: the launcher. Runs on the CPU, checks inputs, allocates the output,
//     and queues the kernel on the GPU.
//
// nvcc compiles this file. GPU code (__global__) goes to the GPU compiler, and
// everything else goes to g++.

#include <torch/extension.h>        // torch::Tensor, TORCH_CHECK
#include <ATen/cuda/CUDAContext.h>  // getCurrentCUDAStream()
#include <c10/cuda/CUDAException.h> // C10_CUDA_KERNEL_LAUNCH_CHECK()


// __global__ = a GPU function the CPU can launch. Kernels return void and write
// results into memory the caller allocated. They only get raw pointers (VRAM
// addresses), not Tensors.
__global__ void add_kernel(const float* a,
                           const float* b,
                           float* out,
                           int64_t n) {
    // Global index: block 0 -> 0..255, block 1 -> 256..511, ...
    // Cast to 64-bit so huge tensors don't overflow.
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    // The last block usually has extra threads with no element. Without this
    // check they'd write past the end of `out`.
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}


// Launcher. pybind11 converts Python tensors <-> torch::Tensor for me.
torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    // Fail with a clear error (a RuntimeError in Python) instead of crashing.
    TORCH_CHECK(a.is_cuda() && b.is_cuda(),
                "add: both tensors must be on the GPU (device='cuda')");
    TORCH_CHECK(a.device() == b.device(),
                "add: both tensors must be on the same GPU");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32,
                "add: both tensors must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(),
                "add: tensors must have the same shape, got ",
                a.sizes(), " and ", b.sizes());

    // The kernel assumes element i is at start + i. Views like x.t() break
    // that, so I make a reordered copy if needed (no-op if already contiguous).
    a = a.contiguous();
    b = b.contiguous();

    // Same shape/dtype/device as a, contents uninitialized. The kernel fills it.
    torch::Tensor out = torch::empty_like(a);

    int64_t n = a.numel();  // total elements, any shape
    if (n == 0) {
        return out;  // 0 blocks is a CUDA error, so skip the launch
    }

    const int threads = 256;                               // multiple of 32 (warp size)
    const int64_t blocks = (n + threads - 1) / threads;    // ceil(n / 256)

    // Launch on PyTorch's current stream so this stays in order with the
    // PyTorch ops around it. (Matters once I use multiple streams in M8.)
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // <<<blocks, threads, shared mem bytes, stream>>>
    // Async: this queues the work and returns right away. Anything that reads
    // `out` later is on the same stream, so it waits its turn.
    add_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        n);

    // Catch a bad launch now instead of getting silent garbage.
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
