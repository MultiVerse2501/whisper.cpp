// Queries the OpenCL buffer type in the same order as the weight planner,
// and does not call ggml_backend_dev_init or supports_op. Those call
// ggml_cl_init first and would hide a null backend_ctx read (#3935).

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kSkip = 77;

void stage(const char * name) {
    std::printf("test-opencl-buft-init: %s\n", name);
    std::fflush(stdout);
}

bool is_pow2(size_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

ggml_context * new_no_alloc_ctx(int n_tensors) {
    ggml_init_params params = {
        /*.mem_size   =*/ (size_t) n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    return ggml_init(params);
}

}  // namespace

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("GPUOpenCL");
    if (dev == nullptr) {
        std::printf("test-opencl-buft-init: skipped: no OpenCL device\n");
        return kSkip;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (buft == nullptr) {
        std::fprintf(stderr, "test-opencl-buft-init: OpenCL device has no buffer type\n");
        return EXIT_FAILURE;
    }

    stage("get_alignment");
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    std::printf("test-opencl-buft-init: alignment = %zu\n", alignment);
    if (!is_pow2(alignment)) {
        std::fprintf(stderr, "test-opencl-buft-init: alignment is not a non-zero power of two\n");
        return EXIT_FAILURE;
    }

    stage("get_max_size");
    const size_t max_size = ggml_backend_buft_get_max_size(buft);
    std::printf("test-opencl-buft-init: max_size = %zu\n", max_size);
    if (max_size == 0) {
        std::fprintf(stderr, "test-opencl-buft-init: max_size is 0\n");
        return EXIT_FAILURE;
    }

    stage("get_alloc_size q4_0");
    ggml_context * qctx = new_no_alloc_ctx(1);
    if (qctx == nullptr) {
        std::fprintf(stderr, "test-opencl-buft-init: failed to create q4_0 context\n");
        return EXIT_FAILURE;
    }
    ggml_tensor * q = ggml_new_tensor_2d(qctx, GGML_TYPE_Q4_0, 64, 64);
    const size_t q_nbytes = ggml_nbytes(q);
    const size_t q_alloc = ggml_backend_buft_get_alloc_size(buft, q);
    std::printf("test-opencl-buft-init: q4_0 nbytes = %zu alloc = %zu\n", q_nbytes, q_alloc);
    ggml_free(qctx);
    if (q_alloc < q_nbytes) {
        std::fprintf(stderr, "test-opencl-buft-init: q4_0 alloc size is smaller than nbytes\n");
        return EXIT_FAILURE;
    }

    stage("alloc_ctx_tensors_from_buft f16");
    ggml_context * fctx = new_no_alloc_ctx(1);
    if (fctx == nullptr) {
        std::fprintf(stderr, "test-opencl-buft-init: failed to create f16 context\n");
        return EXIT_FAILURE;
    }
    ggml_new_tensor_2d(fctx, GGML_TYPE_F16, 64, 64);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(fctx, buft);
    if (buf == nullptr) {
        std::fprintf(stderr, "test-opencl-buft-init: alloc_buffer failed after the alignment query succeeded\n");
        ggml_free(fctx);
        return EXIT_FAILURE;
    }
    std::printf("test-opencl-buft-init: buffer = %zu bytes\n", ggml_backend_buffer_get_size(buf));
    ggml_backend_buffer_free(buf);
    ggml_free(fctx);

    std::printf("test-opencl-buft-init: OK\n");
    return EXIT_SUCCESS;
}
