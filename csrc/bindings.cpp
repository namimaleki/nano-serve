// bindings.cpp
//
// The bridge to Python. pybind11 turns my C++ functions into things Python can
// call. Whatever I register here shows up as nanoserve._core.<name>.
//
// This is a .cpp file (compiled by g++), so no GPU code here. I only declare
// add. Its body is in add_kernel.cu, and the linker joins them.

#include <torch/extension.h>

// Declaration only. Has to match the definition exactly, or I get
// "undefined symbol" on import.
torch::Tensor add(torch::Tensor a, torch::Tensor b);

// TORCH_EXTENSION_NAME comes from setup.py ("nanoserve._core" -> "_core").
// It has to match the .so name or Python won't import it.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-serve C++/CUDA core (Phase 0: toolchain test)";

    // m.def(python name, C++ function, docstring, arg names)
    m.def("add", &add,
          "Elementwise a + b on the GPU. Both must be float32 CUDA tensors "
          "with the same shape.",
          py::arg("a"), py::arg("b"));
}
