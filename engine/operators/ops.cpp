#include "engine/operators/ops.hpp"

#include <string>

#include "engine/core/error.hpp"

namespace aurel::ops {

namespace {

const Backend& resolve_backend(std::optional<BackendType> requested) {
    const BackendType bt = requested.value_or(BackendRegistry::instance().default_backend());
    return BackendRegistry::instance().get(bt);
}

void ensure_device_compatible(const Tensor& t, const Backend& backend, const char* op_name, const char* arg_name) {
    AUREL_CHECK(t.is_defined(), ErrorCode::InvalidArgument,
                std::string(op_name) + ": input '" + arg_name + "' is undefined");
    AUREL_CHECK(t.device() == backend.device(), ErrorCode::UnsupportedOperation,
                std::string(op_name) + ": tensor '" + arg_name + "' resides on " +
                device_name(t.device()) + " but backend '" + backend.name() + "' executes on " +
                device_name(backend.device()) + "; explicit to_device() transfer required");
}

} // namespace

Tensor add(const Tensor& a, const Tensor& b, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::add", "a");
    ensure_device_compatible(b, be, "ops::add", "b");
    return be.add(a, b);
}

Tensor sub(const Tensor& a, const Tensor& b, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::sub", "a");
    ensure_device_compatible(b, be, "ops::sub", "b");
    return be.sub(a, b);
}

Tensor mul(const Tensor& a, const Tensor& b, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::mul", "a");
    ensure_device_compatible(b, be, "ops::mul", "b");
    return be.mul(a, b);
}

Tensor div(const Tensor& a, const Tensor& b, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::div", "a");
    ensure_device_compatible(b, be, "ops::div", "b");
    return be.div(a, b);
}

Tensor scale(const Tensor& a, float factor, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::scale", "a");
    return be.scale(a, factor);
}

Tensor matmul(const Tensor& a, const Tensor& b, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::matmul", "a");
    ensure_device_compatible(b, be, "ops::matmul", "b");
    return be.matmul(a, b);
}

Tensor linear(const Tensor& x,
              const Tensor& weight,
              const std::optional<Tensor>& bias,
              std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::linear", "x");
    ensure_device_compatible(weight, be, "ops::linear", "weight");
    if (bias.has_value()) {
        ensure_device_compatible(*bias, be, "ops::linear", "bias");
    }
    return be.linear(x, weight, bias);
}

Tensor transpose_2d(const Tensor& a, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(a, be, "ops::transpose_2d", "a");
    return be.transpose_2d(a);
}

Tensor softmax(const Tensor& x, int64_t axis, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::softmax", "x");
    return be.softmax(x, axis);
}

Tensor silu(const Tensor& x, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::silu", "x");
    return be.silu(x);
}

Tensor gelu(const Tensor& x, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::gelu", "x");
    return be.gelu(x);
}

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::rmsnorm", "x");
    ensure_device_compatible(weight, be, "ops::rmsnorm", "weight");
    return be.rmsnorm(x, weight, eps);
}

Tensor layernorm(const Tensor& x,
                 const Tensor& weight,
                 const std::optional<Tensor>& bias,
                 float eps,
                 std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::layernorm", "x");
    ensure_device_compatible(weight, be, "ops::layernorm", "weight");
    if (bias.has_value()) {
        ensure_device_compatible(*bias, be, "ops::layernorm", "bias");
    }
    return be.layernorm(x, weight, bias, eps);
}

Tensor rope(const Tensor& x,
            int64_t position_offset,
            float rope_theta,
            bool interleaved,
            std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(x, be, "ops::rope", "x");
    return be.rope(x, position_offset, rope_theta, interleaved);
}

Tensor embedding(const Tensor& indices,
                 const Tensor& weight,
                 std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(indices, be, "ops::embedding", "indices");
    ensure_device_compatible(weight, be, "ops::embedding", "weight");
    return be.embedding(indices, weight);
}

Tensor swiglu(const Tensor& gate, const Tensor& up, std::optional<BackendType> backend) {
    const Backend& be = resolve_backend(backend);
    ensure_device_compatible(gate, be, "ops::swiglu", "gate");
    ensure_device_compatible(up, be, "ops::swiglu", "up");
    return be.mul(be.silu(gate), up);
}

} // namespace aurel::ops
