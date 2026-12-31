#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "engine/architectures/architecture.hpp"
#include "engine/backends/backend.hpp"
#include "engine/core/device.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/error.hpp"
#include "engine/core/profiler.hpp"
#include "engine/core/tensor.hpp"
#include "engine/loaders/config.hpp"
#include "engine/loaders/tensor_registry.hpp"
#include "engine/memory/memory_pool.hpp"
#include "engine/operators/attention.hpp"
#include "engine/operators/ops.hpp"
#include "engine/operators/quantization.hpp"
#include "engine/runtime/inference_engine.hpp"
#include "engine/runtime/sampler.hpp"
#include "engine/runtime/tokenizer.hpp"

namespace py = pybind11;

namespace {

static PyObject* g_aurel_native_error = nullptr;

constexpr size_t MAX_PY_TENSOR_NDIM = 16;

struct PyCancelToken {
    std::shared_ptr<std::atomic<bool>> flag = std::make_shared<std::atomic<bool>>(false);
    void cancel() noexcept { flag->store(true, std::memory_order_relaxed); }
    bool is_cancelled() const noexcept { return flag->load(std::memory_order_relaxed); }
};

void validate_py_shape(const std::vector<int64_t>& shape) {
    if (shape.size() > MAX_PY_TENSOR_NDIM) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "Tensor rank exceeds maximum allowed rank");
    }
    for (int64_t d : shape) {
        if (d < 0) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    "Tensor dimension cannot be negative");
        }
    }
    (void)aurel::checked_numel(shape);
}

void validate_finite_float(float val, const char* name) {
    if (!std::isfinite(val)) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string(name) + " must be a finite float");
    }
}

void validate_positive_finite_float(float val, const char* name) {
    if (!std::isfinite(val) || val <= 0.0f) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                std::string(name) + " must be a positive finite float");
    }
}

void validate_sampling_params_py(const aurel::SamplingParams& params) {
    if (params.max_new_tokens < 0) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "max_new_tokens must be >= 0");
    }
    validate_finite_float(params.temperature, "temperature");
    if (params.temperature < 0.0f) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "temperature must be >= 0");
    }
    if (params.top_k < 0) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "top_k must be >= 0");
    }
    validate_finite_float(params.top_p, "top_p");
    if (params.top_p <= 0.0f || params.top_p > 1.0f) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "top_p must be in (0.0, 1.0]");
    }
    validate_positive_finite_float(params.repetition_penalty, "repetition_penalty");
    params.validate();
}

void validate_token_ids_py(const std::vector<int64_t>& ids) {
    if (ids.empty()) {
        throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                "token_ids must not be empty");
    }
    for (int64_t id : ids) {
        if (id < 0) {
            throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                    "token_ids must contain non-negative integer IDs");
        }
    }
}

// Converts a C++ byte string to a Python str using UTF-8 with "replace" error handling
// so partial/malformed byte sequences from byte-level BPE tokens never crash Python callers.
py::str py_utf8_replace(const std::string& s) {
    PyObject* obj = PyUnicode_DecodeUTF8(
        s.data(), static_cast<Py_ssize_t>(s.size()), "replace");
    if (!obj) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::str>(obj);
}

// Safely bridges an optional Python callable into a C++ StreamCallback.
// Re-acquires the GIL before touching any Python object and catches Python
// exceptions cleanly so generation terminates without UB or interpreter crashes.
struct SafeStreamBridge {
    py::object callback;
    bool has_callback = false;
    bool callback_failed = false;
    std::string callback_error;

    explicit SafeStreamBridge(py::object cb) : callback(std::move(cb)) {
        if (!callback.is_none()) {
            if (!PyCallable_Check(callback.ptr())) {
                throw aurel::AurelError(aurel::ErrorCode::InvalidArgument,
                                        "stream_cb must be callable or None");
            }
            has_callback = true;
        }
    }

    aurel::StreamCallback make_cpp_callback() {
        if (!has_callback) {
            return nullptr;
        }
        return [this](const aurel::StreamToken& tok) -> bool {
            py::gil_scoped_acquire acquire;
            try {
                py::object res = callback(tok);
                if (res.is_none()) {
                    return true;
                }
                return res.cast<bool>();
            } catch (py::error_already_set& e) {
                callback_failed = true;
                callback_error = aurel::sanitize_display_string(e.what(), 512);
                return false;
            } catch (const std::exception& e) {
                callback_failed = true;
                callback_error = aurel::sanitize_display_string(e.what(), 512);
                return false;
            } catch (...) {
                callback_failed = true;
                callback_error = "Unknown exception inside Python stream_cb";
                return false;
            }
        };
    }
};

} // namespace

PYBIND11_MODULE(_aurel_native, m) {
    m.doc() = "AUREL native C++20 inference engine extension module";

    // Register custom exception translating aurel::AurelError safely without leaking internals.
    // Hold a dedicated strong reference via module-owned capsule so deleting
    // _aurel_native.AurelNativeError + gc.collect() cannot dangle g_aurel_native_error.
    PyObject* raw_exc = PyErr_NewException(
        "_aurel_native.AurelNativeError", PyExc_RuntimeError, nullptr);
    if (!raw_exc) {
        throw py::error_already_set();
    }
    Py_INCREF(raw_exc);
    g_aurel_native_error = raw_exc;
    m.add_object("_aurel_native_error_ref", py::capsule(
        static_cast<const void*>(raw_exc),
        static_cast<void (*)(void*)>([](void* ptr) {
            if (g_aurel_native_error == ptr) {
                g_aurel_native_error = nullptr;
            }
            if (ptr != nullptr && Py_IsInitialized()) {
                Py_DECREF(static_cast<PyObject*>(ptr));
            }
        })));
    m.attr("AurelNativeError") = py::reinterpret_steal<py::object>(raw_exc);

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) {
                std::rethrow_exception(p);
            }
        } catch (const aurel::AurelError& e) {
            const std::string safe_detail = aurel::sanitize_display_string(e.detail(), 1024);
            const std::string msg =
                std::string("[") + aurel::error_code_name(e.code()) + "] " + safe_detail;
            if (g_aurel_native_error != nullptr) {
                py::handle exc_cls(g_aurel_native_error);
                py::object err_obj = exc_cls(msg);
                err_obj.attr("code") = py::cast(e.code());
                err_obj.attr("code_name") = py::str(aurel::error_code_name(e.code()));
                err_obj.attr("detail") = py::str(safe_detail);
                PyErr_SetObject(g_aurel_native_error, err_obj.ptr());
            } else {
                PyErr_SetString(PyExc_RuntimeError, msg.c_str());
            }
        }
    });

    // -------------------------------------------------------------------------
    // Enums
    // -------------------------------------------------------------------------
    py::enum_<aurel::DType>(m, "DType")
        .value("FP32", aurel::DType::FP32)
        .value("FP16", aurel::DType::FP16)
        .value("BF16", aurel::DType::BF16)
        .value("INT8", aurel::DType::INT8)
        .value("INT4", aurel::DType::INT4)
        .value("Q8_0", aurel::DType::Q8_0)
        .value("Q4_0", aurel::DType::Q4_0)
        .value("INT32", aurel::DType::INT32)
        .value("INT64", aurel::DType::INT64)
        .value("UINT8", aurel::DType::UINT8);

    py::enum_<aurel::DeviceType>(m, "DeviceType")
        .value("CPU", aurel::DeviceType::CPU)
        .value("CUDA", aurel::DeviceType::CUDA);

    py::enum_<aurel::BackendType>(m, "BackendType")
        .value("CpuScalar", aurel::BackendType::CpuScalar)
        .value("CpuAvx2", aurel::BackendType::CpuAvx2)
        .value("Cuda", aurel::BackendType::Cuda);

    py::enum_<aurel::ErrorCode>(m, "ErrorCode")
        .value("InvalidArgument", aurel::ErrorCode::InvalidArgument)
        .value("ShapeMismatch", aurel::ErrorCode::ShapeMismatch)
        .value("OutOfBounds", aurel::ErrorCode::OutOfBounds)
        .value("IntegerOverflow", aurel::ErrorCode::IntegerOverflow)
        .value("UnsupportedDType", aurel::ErrorCode::UnsupportedDType)
        .value("UnsupportedOperation", aurel::ErrorCode::UnsupportedOperation)
        .value("UnsupportedBackend", aurel::ErrorCode::UnsupportedBackend)
        .value("UnsupportedArchitecture", aurel::ErrorCode::UnsupportedArchitecture)
        .value("FormatError", aurel::ErrorCode::FormatError)
        .value("SecurityViolation", aurel::ErrorCode::SecurityViolation)
        .value("ResourceLimitExceeded", aurel::ErrorCode::ResourceLimitExceeded)
        .value("IoError", aurel::ErrorCode::IoError)
        .value("RuntimeError", aurel::ErrorCode::RuntimeError)
        .value("Cancelled", aurel::ErrorCode::Cancelled);

    py::enum_<aurel::ModelFormat>(m, "ModelFormat")
        .value("Unknown", aurel::ModelFormat::Unknown)
        .value("Safetensors", aurel::ModelFormat::Safetensors)
        .value("Gguf", aurel::ModelFormat::Gguf);

    // -------------------------------------------------------------------------
    // Core & Runtime Structs
    // -------------------------------------------------------------------------
    py::class_<aurel::BackendCapabilities>(m, "BackendCapabilities")
        .def(py::init<>())
        .def_readonly("cpu_scalar", &aurel::BackendCapabilities::cpu_scalar)
        .def_readonly("cpu_avx2", &aurel::BackendCapabilities::cpu_avx2)
        .def_readonly("cpu_fma", &aurel::BackendCapabilities::cpu_fma)
        .def_readonly("cpu_f16c", &aurel::BackendCapabilities::cpu_f16c)
        .def_readonly("cuda_compiled", &aurel::BackendCapabilities::cuda_compiled)
        .def_readonly("cuda_runtime_available", &aurel::BackendCapabilities::cuda_runtime_available)
        .def_readonly("cuda_device_count", &aurel::BackendCapabilities::cuda_device_count)
        .def_readonly("cpu_brand", &aurel::BackendCapabilities::cpu_brand)
        .def_readonly("cuda_status_message", &aurel::BackendCapabilities::cuda_status_message)
        .def("__repr__", [](const aurel::BackendCapabilities& c) {
            return "<BackendCapabilities cpu_avx2=" + std::string(c.cpu_avx2 ? "True" : "False") +
                   " cpu_fma=" + std::string(c.cpu_fma ? "True" : "False") +
                   " cuda_runtime_available=" +
                   std::string(c.cuda_runtime_available ? "True" : "False") + ">";
        });

    py::class_<aurel::ResourceLimits>(m, "ResourceLimits")
        .def(py::init<>())
        .def_readwrite("max_header_bytes", &aurel::ResourceLimits::max_header_bytes)
        .def_readwrite("max_file_bytes", &aurel::ResourceLimits::max_file_bytes)
        .def_readwrite("max_tensor_count", &aurel::ResourceLimits::max_tensor_count)
        .def_readwrite("max_tensor_ndim", &aurel::ResourceLimits::max_tensor_ndim)
        .def_readwrite("max_host_memory_bytes", &aurel::ResourceLimits::max_host_memory_bytes)
        .def_readwrite("max_gguf_metadata_kv", &aurel::ResourceLimits::max_gguf_metadata_kv)
        .def_readwrite("max_gguf_string_bytes", &aurel::ResourceLimits::max_gguf_string_bytes)
        .def_readwrite("max_gguf_array_elements", &aurel::ResourceLimits::max_gguf_array_elements)
        .def_readwrite("max_context_length", &aurel::ResourceLimits::max_context_length)
        .def_readwrite("max_batch_size", &aurel::ResourceLimits::max_batch_size);

    py::class_<aurel::MemoryEstimate>(m, "MemoryEstimate")
        .def(py::init<>())
        .def_readonly("weight_bytes", &aurel::MemoryEstimate::weight_bytes)
        .def_readonly("kv_cache_bytes", &aurel::MemoryEstimate::kv_cache_bytes)
        .def_readonly("activation_scratch_bytes", &aurel::MemoryEstimate::activation_scratch_bytes)
        .def_readonly("total_estimated_bytes", &aurel::MemoryEstimate::total_estimated_bytes)
        .def_readonly("exceeds_host_limit", &aurel::MemoryEstimate::exceeds_host_limit)
        .def_readonly("note", &aurel::MemoryEstimate::note);

    py::class_<aurel::ModelConfig>(m, "ModelConfig")
        .def(py::init<>())
        .def_readwrite("architecture", &aurel::ModelConfig::architecture)
        .def_readwrite("model_type", &aurel::ModelConfig::model_type)
        .def_readwrite("architectures_raw", &aurel::ModelConfig::architectures_raw)
        .def_readwrite("variant_tag", &aurel::ModelConfig::variant_tag)
        .def_readwrite("vocab_size", &aurel::ModelConfig::vocab_size)
        .def_readwrite("hidden_size", &aurel::ModelConfig::hidden_size)
        .def_readwrite("intermediate_size", &aurel::ModelConfig::intermediate_size)
        .def_readwrite("num_hidden_layers", &aurel::ModelConfig::num_hidden_layers)
        .def_readwrite("num_attention_heads", &aurel::ModelConfig::num_attention_heads)
        .def_readwrite("num_key_value_heads", &aurel::ModelConfig::num_key_value_heads)
        .def_readwrite("head_dim", &aurel::ModelConfig::head_dim)
        .def_readwrite("max_position_embeddings", &aurel::ModelConfig::max_position_embeddings)
        .def_readwrite("rms_norm_eps", &aurel::ModelConfig::rms_norm_eps)
        .def_readwrite("rope_theta", &aurel::ModelConfig::rope_theta)
        .def_readwrite("rope_interleaved", &aurel::ModelConfig::rope_interleaved)
        .def_readwrite("tie_word_embeddings", &aurel::ModelConfig::tie_word_embeddings)
        .def_readwrite("attention_bias", &aurel::ModelConfig::attention_bias)
        .def_readwrite("attention_output_bias", &aurel::ModelConfig::attention_output_bias)
        .def_readwrite("qk_norm", &aurel::ModelConfig::qk_norm)
        .def_readwrite("use_layernorm", &aurel::ModelConfig::use_layernorm)
        .def_readwrite("hidden_act", &aurel::ModelConfig::hidden_act)
        .def_readwrite("bos_token_id", &aurel::ModelConfig::bos_token_id)
        .def_readwrite("eos_token_id", &aurel::ModelConfig::eos_token_id)
        .def_readwrite("eos_token_ids", &aurel::ModelConfig::eos_token_ids)
        .def_readwrite("pad_token_id", &aurel::ModelConfig::pad_token_id)
        .def_readwrite("extra_metadata", &aurel::ModelConfig::extra_metadata)
        .def("validate", &aurel::ModelConfig::validate)
        .def("estimate_memory",
             &aurel::ModelConfig::estimate_memory,
             py::arg("weight_bytes"),
             py::arg("context_length"),
             py::arg("batch_size") = 1,
             py::arg("limits") = aurel::ResourceLimits{});

    py::class_<aurel::TensorDescriptor>(m, "TensorDescriptor")
        .def(py::init<>())
        .def_readonly("name", &aurel::TensorDescriptor::name)
        .def_readonly("shape", &aurel::TensorDescriptor::shape)
        .def_readonly("dtype", &aurel::TensorDescriptor::dtype)
        .def_readonly("data_offset", &aurel::TensorDescriptor::data_offset)
        .def_readonly("byte_size", &aurel::TensorDescriptor::byte_size)
        .def_readonly("source_file", &aurel::TensorDescriptor::source_file);

    py::class_<aurel::ModelInspectionReport>(m, "ModelInspectionReport")
        .def(py::init<>())
        .def_readonly("source_path", &aurel::ModelInspectionReport::source_path)
        .def_readonly("format", &aurel::ModelInspectionReport::format)
        .def_property_readonly("format_name", [](const aurel::ModelInspectionReport& r) {
            return std::string(aurel::model_format_name(r.format));
        })
        .def_readonly("format_version", &aurel::ModelInspectionReport::format_version)
        .def_readonly("config", &aurel::ModelInspectionReport::config)
        .def_readonly("has_config", &aurel::ModelInspectionReport::has_config)
        .def_readonly("total_tensor_count", &aurel::ModelInspectionReport::total_tensor_count)
        .def_readonly("total_parameter_count", &aurel::ModelInspectionReport::total_parameter_count)
        .def_readonly("total_weight_bytes", &aurel::ModelInspectionReport::total_weight_bytes)
        .def_readonly("memory_estimate", &aurel::ModelInspectionReport::memory_estimate)
        .def_readonly("tensors", &aurel::ModelInspectionReport::tensors)
        .def_readonly("metadata", &aurel::ModelInspectionReport::metadata)
        .def_readonly("warnings", &aurel::ModelInspectionReport::warnings);

    py::class_<aurel::MemoryPoolStats>(m, "MemoryPoolStats")
        .def(py::init<>())
        .def_readonly("current_in_use_bytes", &aurel::MemoryPoolStats::current_in_use_bytes)
        .def_readonly("cached_free_bytes", &aurel::MemoryPoolStats::cached_free_bytes)
        .def_readonly("peak_in_use_bytes", &aurel::MemoryPoolStats::peak_in_use_bytes)
        .def_readonly("total_allocated_bytes", &aurel::MemoryPoolStats::total_allocated_bytes)
        .def_readonly("pool_hits", &aurel::MemoryPoolStats::pool_hits)
        .def_readonly("pool_misses", &aurel::MemoryPoolStats::pool_misses);

    py::class_<aurel::SamplingParams>(m, "SamplingParams")
        .def(py::init<>())
        .def_readwrite("max_new_tokens", &aurel::SamplingParams::max_new_tokens)
        .def_readwrite("temperature", &aurel::SamplingParams::temperature)
        .def_readwrite("top_k", &aurel::SamplingParams::top_k)
        .def_readwrite("top_p", &aurel::SamplingParams::top_p)
        .def_readwrite("repetition_penalty", &aurel::SamplingParams::repetition_penalty)
        .def_readwrite("seed", &aurel::SamplingParams::seed)
        .def_readwrite("stop_token_ids", &aurel::SamplingParams::stop_token_ids)
        .def_readwrite("stop_sequences", &aurel::SamplingParams::stop_sequences)
        .def_readwrite("ignore_eos", &aurel::SamplingParams::ignore_eos)
        .def("validate", [](const aurel::SamplingParams& p) { validate_sampling_params_py(p); });

    py::class_<PyCancelToken>(m, "CancelToken")
        .def(py::init<>())
        .def("cancel", &PyCancelToken::cancel)
        .def("is_cancelled", &PyCancelToken::is_cancelled);

    py::class_<aurel::StreamToken>(m, "StreamToken")
        .def(py::init<>())
        .def_readonly("token_id", &aurel::StreamToken::token_id)
        .def_property_readonly("text", [](const aurel::StreamToken& tok) {
            return py_utf8_replace(tok.text);
        })
        .def_readonly("step_index", &aurel::StreamToken::step_index)
        .def_readonly("is_final", &aurel::StreamToken::is_final)
        .def_readonly("finish_reason", &aurel::StreamToken::finish_reason);

    py::class_<aurel::GenerationResult>(m, "GenerationResult")
        .def(py::init<>())
        .def_property_readonly("text", [](const aurel::GenerationResult& res) {
            return py_utf8_replace(res.text);
        })
        .def_readonly("prompt_token_ids", &aurel::GenerationResult::prompt_token_ids)
        .def_readonly("generated_token_ids", &aurel::GenerationResult::generated_token_ids)
        .def_readonly("prompt_tokens", &aurel::GenerationResult::prompt_tokens)
        .def_readonly("generated_tokens", &aurel::GenerationResult::generated_tokens)
        .def_readonly("prefill_ms", &aurel::GenerationResult::prefill_ms)
        .def_readonly("decode_ms", &aurel::GenerationResult::decode_ms)
        .def_readonly("total_ms", &aurel::GenerationResult::total_ms)
        .def_readonly("tokens_per_second", &aurel::GenerationResult::tokens_per_second)
        .def_readonly("finish_reason", &aurel::GenerationResult::finish_reason);

    py::class_<aurel::RuntimeLoadOptions>(m, "RuntimeLoadOptions")
        .def(py::init<>())
        .def_readwrite("backend", &aurel::RuntimeLoadOptions::backend)
        .def_readwrite("auto_select_backend", &aurel::RuntimeLoadOptions::auto_select_backend)
        .def_readwrite("max_context_length", &aurel::RuntimeLoadOptions::max_context_length)
        .def_readwrite("max_batch_size", &aurel::RuntimeLoadOptions::max_batch_size)
        .def_readwrite("limits", &aurel::RuntimeLoadOptions::limits);

    // -------------------------------------------------------------------------
    // Profiling & Memory Diagnostics Structs
    // -------------------------------------------------------------------------
    py::class_<aurel::ProcessMemoryInfo>(m, "ProcessMemoryInfo")
        .def(py::init<>())
        .def_readonly("available", &aurel::ProcessMemoryInfo::available)
        .def_readonly("current_rss_bytes", &aurel::ProcessMemoryInfo::current_rss_bytes)
        .def_readonly("peak_rss_bytes", &aurel::ProcessMemoryInfo::peak_rss_bytes)
        .def_readonly("private_bytes", &aurel::ProcessMemoryInfo::private_bytes)
        .def_readonly("pagefile_bytes", &aurel::ProcessMemoryInfo::pagefile_bytes)
        .def_readonly("peak_pagefile_bytes", &aurel::ProcessMemoryInfo::peak_pagefile_bytes);

    py::class_<aurel::ModelWeightMemoryStats>(m, "ModelWeightMemoryStats")
        .def(py::init<>())
        .def_readonly("registry_weight_bytes", &aurel::ModelWeightMemoryStats::registry_weight_bytes)
        .def_readonly("mapped_weight_bytes", &aurel::ModelWeightMemoryStats::mapped_weight_bytes)
        .def_readonly("owned_weight_bytes", &aurel::ModelWeightMemoryStats::owned_weight_bytes)
        .def_readonly("total_resident_weight_bytes",
                      &aurel::ModelWeightMemoryStats::total_resident_weight_bytes)
        .def_readonly("tensor_count", &aurel::ModelWeightMemoryStats::tensor_count)
        .def_readonly("tied_tensor_count", &aurel::ModelWeightMemoryStats::tied_tensor_count);

    py::class_<aurel::ModelLoadProfile>(m, "ModelLoadProfile")
        .def(py::init<>())
        .def_readonly("total_ms", &aurel::ModelLoadProfile::total_ms)
        .def_readonly("registry_open_ms", &aurel::ModelLoadProfile::registry_open_ms)
        .def_readonly("tokenizer_load_ms", &aurel::ModelLoadProfile::tokenizer_load_ms)
        .def_readonly("architecture_init_ms", &aurel::ModelLoadProfile::architecture_init_ms)
        .def_readonly("weight_memory", &aurel::ModelLoadProfile::weight_memory)
        .def_readonly("memory_before", &aurel::ModelLoadProfile::memory_before)
        .def_readonly("memory_after", &aurel::ModelLoadProfile::memory_after);

    py::class_<aurel::LayerPhaseMetrics>(m, "LayerPhaseMetrics")
        .def(py::init<>())
        .def_readonly("layer_idx", &aurel::LayerPhaseMetrics::layer_idx)
        .def_readonly("calls", &aurel::LayerPhaseMetrics::calls)
        .def_readonly("total_ms", &aurel::LayerPhaseMetrics::total_ms)
        .def_readonly("input_norm_ms", &aurel::LayerPhaseMetrics::input_norm_ms)
        .def_readonly("attn_block_ms", &aurel::LayerPhaseMetrics::attn_block_ms)
        .def_readonly("attn_q_proj_ms", &aurel::LayerPhaseMetrics::attn_q_proj_ms)
        .def_readonly("attn_k_proj_ms", &aurel::LayerPhaseMetrics::attn_k_proj_ms)
        .def_readonly("attn_v_proj_ms", &aurel::LayerPhaseMetrics::attn_v_proj_ms)
        .def_readonly("attn_qk_norm_ms", &aurel::LayerPhaseMetrics::attn_qk_norm_ms)
        .def_readonly("rope_ms", &aurel::LayerPhaseMetrics::rope_ms)
        .def_readonly("kv_cache_update_ms", &aurel::LayerPhaseMetrics::kv_cache_update_ms)
        .def_readonly("kv_cache_read_ms", &aurel::LayerPhaseMetrics::kv_cache_read_ms)
        .def_readonly("attention_kernel_ms", &aurel::LayerPhaseMetrics::attention_kernel_ms)
        .def_readonly("attn_o_proj_ms", &aurel::LayerPhaseMetrics::attn_o_proj_ms)
        .def_readonly("attn_residual_add_ms", &aurel::LayerPhaseMetrics::attn_residual_add_ms)
        .def_readonly("post_attn_norm_ms", &aurel::LayerPhaseMetrics::post_attn_norm_ms)
        .def_readonly("mlp_block_ms", &aurel::LayerPhaseMetrics::mlp_block_ms)
        .def_readonly("mlp_gate_proj_ms", &aurel::LayerPhaseMetrics::mlp_gate_proj_ms)
        .def_readonly("mlp_up_proj_ms", &aurel::LayerPhaseMetrics::mlp_up_proj_ms)
        .def_readonly("mlp_activation_ms", &aurel::LayerPhaseMetrics::mlp_activation_ms)
        .def_readonly("mlp_down_proj_ms", &aurel::LayerPhaseMetrics::mlp_down_proj_ms)
        .def_readonly("mlp_residual_add_ms", &aurel::LayerPhaseMetrics::mlp_residual_add_ms)
        .def_property_readonly("rmsnorm_ms", &aurel::LayerPhaseMetrics::rmsnorm_ms)
        .def_property_readonly("kv_cache_ms", &aurel::LayerPhaseMetrics::kv_cache_ms)
        .def_property_readonly("attn_qkv_proj_ms", &aurel::LayerPhaseMetrics::attn_qkv_proj_ms)
        .def_property_readonly("attn_projections_ms", &aurel::LayerPhaseMetrics::attn_projections_ms)
        .def_property_readonly("attention_disjoint_ms", &aurel::LayerPhaseMetrics::attention_disjoint_ms)
        .def_property_readonly("mlp_components_ms", &aurel::LayerPhaseMetrics::mlp_components_ms)
        .def_property_readonly("residual_add_ms", &aurel::LayerPhaseMetrics::residual_add_ms)
        .def_property_readonly("accounted_leaf_ms", &aurel::LayerPhaseMetrics::accounted_leaf_ms);

    py::class_<aurel::ForwardPhaseSummary>(m, "ForwardPhaseSummary")
        .def(py::init<>())
        .def_readonly("forward_calls", &aurel::ForwardPhaseSummary::forward_calls)
        .def_readonly("tokens_processed", &aurel::ForwardPhaseSummary::tokens_processed)
        .def_readonly("total_forward_ms", &aurel::ForwardPhaseSummary::total_forward_ms)
        .def_readonly("embedding_ms", &aurel::ForwardPhaseSummary::embedding_ms)
        .def_readonly("layers_total_ms", &aurel::ForwardPhaseSummary::layers_total_ms)
        .def_readonly("final_norm_ms", &aurel::ForwardPhaseSummary::final_norm_ms)
        .def_readonly("output_projection_ms", &aurel::ForwardPhaseSummary::output_projection_ms)
        .def_readonly("kv_cache_commit_ms", &aurel::ForwardPhaseSummary::kv_cache_commit_ms)
        .def_readonly("rmsnorm_ms", &aurel::ForwardPhaseSummary::rmsnorm_ms)
        .def_readonly("rope_ms", &aurel::ForwardPhaseSummary::rope_ms)
        .def_readonly("kv_cache_ops_ms", &aurel::ForwardPhaseSummary::kv_cache_ops_ms)
        .def_readonly("attention_q_proj_ms", &aurel::ForwardPhaseSummary::attention_q_proj_ms)
        .def_readonly("attention_k_proj_ms", &aurel::ForwardPhaseSummary::attention_k_proj_ms)
        .def_readonly("attention_v_proj_ms", &aurel::ForwardPhaseSummary::attention_v_proj_ms)
        .def_readonly("attention_qkv_proj_ms", &aurel::ForwardPhaseSummary::attention_qkv_proj_ms)
        .def_readonly("attention_o_proj_ms", &aurel::ForwardPhaseSummary::attention_o_proj_ms)
        .def_readonly("attention_kernel_ms", &aurel::ForwardPhaseSummary::attention_kernel_ms)
        .def_readonly("attention_total_ms", &aurel::ForwardPhaseSummary::attention_total_ms)
        .def_readonly("attention_block_inclusive_ms",
                      &aurel::ForwardPhaseSummary::attention_block_inclusive_ms)
        .def_readonly("mlp_gate_proj_ms", &aurel::ForwardPhaseSummary::mlp_gate_proj_ms)
        .def_readonly("mlp_up_proj_ms", &aurel::ForwardPhaseSummary::mlp_up_proj_ms)
        .def_readonly("mlp_activation_ms", &aurel::ForwardPhaseSummary::mlp_activation_ms)
        .def_readonly("mlp_down_proj_ms", &aurel::ForwardPhaseSummary::mlp_down_proj_ms)
        .def_readonly("mlp_total_ms", &aurel::ForwardPhaseSummary::mlp_total_ms)
        .def_readonly("mlp_components_ms", &aurel::ForwardPhaseSummary::mlp_components_ms)
        .def_readonly("residual_add_ms", &aurel::ForwardPhaseSummary::residual_add_ms)
        .def_readonly("accounted_leaf_ms", &aurel::ForwardPhaseSummary::accounted_leaf_ms)
        .def_readonly("unaccounted_ms", &aurel::ForwardPhaseSummary::unaccounted_ms)
        .def_readonly("layers", &aurel::ForwardPhaseSummary::layers)
        .def_readonly("temp_tensor_alloc_count", &aurel::ForwardPhaseSummary::temp_tensor_alloc_count)
        .def_readonly("temp_tensor_alloc_bytes", &aurel::ForwardPhaseSummary::temp_tensor_alloc_bytes)
        .def_readonly("scratch_pool_alloc_count", &aurel::ForwardPhaseSummary::scratch_pool_alloc_count)
        .def_readonly("scratch_pool_alloc_bytes", &aurel::ForwardPhaseSummary::scratch_pool_alloc_bytes)
        .def_readonly("host_scratch_alloc_count", &aurel::ForwardPhaseSummary::host_scratch_alloc_count)
        .def_readonly("host_scratch_alloc_bytes", &aurel::ForwardPhaseSummary::host_scratch_alloc_bytes);

    py::class_<aurel::DecodeStepProfile>(m, "DecodeStepProfile")
        .def(py::init<>())
        .def_readonly("step_index", &aurel::DecodeStepProfile::step_index)
        .def_readonly("position", &aurel::DecodeStepProfile::position)
        .def_readonly("token_id", &aurel::DecodeStepProfile::token_id)
        .def_readonly("total_ms", &aurel::DecodeStepProfile::total_ms)
        .def_readonly("logit_extract_ms", &aurel::DecodeStepProfile::logit_extract_ms)
        .def_readonly("sampling_ms", &aurel::DecodeStepProfile::sampling_ms)
        .def_readonly("detokenize_ms", &aurel::DecodeStepProfile::detokenize_ms)
        .def_readonly("forward_ms", &aurel::DecodeStepProfile::forward_ms)
        .def_readonly("temp_tensor_alloc_count", &aurel::DecodeStepProfile::temp_tensor_alloc_count)
        .def_readonly("temp_tensor_alloc_bytes", &aurel::DecodeStepProfile::temp_tensor_alloc_bytes);

    py::class_<aurel::MemoryProfile>(m, "MemoryProfile")
        .def(py::init<>())
        .def_readonly("process_before", &aurel::MemoryProfile::process_before)
        .def_readonly("process_after_prefill", &aurel::MemoryProfile::process_after_prefill)
        .def_readonly("process_after", &aurel::MemoryProfile::process_after)
        .def_readonly("process_rss_delta_bytes", &aurel::MemoryProfile::process_rss_delta_bytes)
        .def_readonly("process_private_delta_bytes", &aurel::MemoryProfile::process_private_delta_bytes)
        .def_readonly("model_weight_registry_bytes", &aurel::MemoryProfile::model_weight_registry_bytes)
        .def_readonly("model_weight_mapped_bytes", &aurel::MemoryProfile::model_weight_mapped_bytes)
        .def_readonly("model_weight_owned_bytes", &aurel::MemoryProfile::model_weight_owned_bytes)
        .def_readonly("model_weight_total_bytes", &aurel::MemoryProfile::model_weight_total_bytes)
        .def_readonly("estimated_total_memory_bytes", &aurel::MemoryProfile::estimated_total_memory_bytes)
        .def_readonly("kv_cache_allocated_bytes", &aurel::MemoryProfile::kv_cache_allocated_bytes)
        .def_readonly("kv_cache_tensor_alloc_count", &aurel::MemoryProfile::kv_cache_tensor_alloc_count)
        .def_readonly("scratch_pool_in_use_before_bytes",
                      &aurel::MemoryProfile::scratch_pool_in_use_before_bytes)
        .def_readonly("scratch_pool_in_use_after_bytes",
                      &aurel::MemoryProfile::scratch_pool_in_use_after_bytes)
        .def_readonly("scratch_pool_cached_free_before_bytes",
                      &aurel::MemoryProfile::scratch_pool_cached_free_before_bytes)
        .def_readonly("scratch_pool_cached_free_after_bytes",
                      &aurel::MemoryProfile::scratch_pool_cached_free_after_bytes)
        .def_readonly("scratch_pool_peak_in_use_bytes",
                      &aurel::MemoryProfile::scratch_pool_peak_in_use_bytes)
        .def_readonly("scratch_pool_request_peak_live_bytes",
                      &aurel::MemoryProfile::scratch_pool_request_peak_live_bytes)
        .def_readonly("scratch_pool_new_alloc_bytes", &aurel::MemoryProfile::scratch_pool_new_alloc_bytes)
        .def_readonly("scratch_pool_hits", &aurel::MemoryProfile::scratch_pool_hits)
        .def_readonly("scratch_pool_misses", &aurel::MemoryProfile::scratch_pool_misses)
        .def_readonly("scratch_pool_tensor_alloc_count",
                      &aurel::MemoryProfile::scratch_pool_tensor_alloc_count)
        .def_readonly("scratch_pool_tensor_alloc_bytes",
                      &aurel::MemoryProfile::scratch_pool_tensor_alloc_bytes)
        .def_readonly("host_scratch_alloc_count", &aurel::MemoryProfile::host_scratch_alloc_count)
        .def_readonly("host_scratch_alloc_bytes", &aurel::MemoryProfile::host_scratch_alloc_bytes)
        .def_readonly("temp_tensor_alloc_count", &aurel::MemoryProfile::temp_tensor_alloc_count)
        .def_readonly("temp_tensor_alloc_bytes", &aurel::MemoryProfile::temp_tensor_alloc_bytes)
        .def_readonly("temp_tensor_peak_live_bytes", &aurel::MemoryProfile::temp_tensor_peak_live_bytes)
        .def_readonly("temp_tensor_unfreed_bytes", &aurel::MemoryProfile::temp_tensor_unfreed_bytes);

    py::class_<aurel::InferenceProfile>(m, "InferenceProfile")
        .def(py::init<>())
        .def_readonly("enabled", &aurel::InferenceProfile::enabled)
        .def_readonly("architecture", &aurel::InferenceProfile::architecture)
        .def_readonly("variant", &aurel::InferenceProfile::variant)
        .def_readonly("backend", &aurel::InferenceProfile::backend)
        .def_readonly("model_path", &aurel::InferenceProfile::model_path)
        .def_readonly("num_layers", &aurel::InferenceProfile::num_layers)
        .def_readonly("hidden_size", &aurel::InferenceProfile::hidden_size)
        .def_readonly("intermediate_size", &aurel::InferenceProfile::intermediate_size)
        .def_readonly("vocab_size", &aurel::InferenceProfile::vocab_size)
        .def_readonly("num_attention_heads", &aurel::InferenceProfile::num_attention_heads)
        .def_readonly("num_key_value_heads", &aurel::InferenceProfile::num_key_value_heads)
        .def_readonly("head_dim", &aurel::InferenceProfile::head_dim)
        .def_readonly("max_context_length", &aurel::InferenceProfile::max_context_length)
        .def_readonly("use_layernorm", &aurel::InferenceProfile::use_layernorm)
        .def_readonly("prompt_tokens", &aurel::InferenceProfile::prompt_tokens)
        .def_readonly("generated_tokens", &aurel::InferenceProfile::generated_tokens)
        .def_readonly("finish_reason", &aurel::InferenceProfile::finish_reason)
        .def_readonly("model_load_ms", &aurel::InferenceProfile::model_load_ms)
        .def_readonly("tokenization_ms", &aurel::InferenceProfile::tokenization_ms)
        .def_readonly("kv_cache_alloc_ms", &aurel::InferenceProfile::kv_cache_alloc_ms)
        .def_readonly("prefill_ms", &aurel::InferenceProfile::prefill_ms)
        .def_readonly("decode_ms", &aurel::InferenceProfile::decode_ms)
        .def_readonly("total_generation_ms", &aurel::InferenceProfile::total_generation_ms)
        .def_readonly("total_request_ms", &aurel::InferenceProfile::total_request_ms)
        .def_readonly("sampling_total_ms", &aurel::InferenceProfile::sampling_total_ms)
        .def_readonly("logit_extract_total_ms", &aurel::InferenceProfile::logit_extract_total_ms)
        .def_readonly("detokenize_total_ms", &aurel::InferenceProfile::detokenize_total_ms)
        .def_readonly("prefill_tokens_per_second", &aurel::InferenceProfile::prefill_tokens_per_second)
        .def_readonly("decode_tokens_per_second", &aurel::InferenceProfile::decode_tokens_per_second)
        .def_readonly("mean_decode_step_ms", &aurel::InferenceProfile::mean_decode_step_ms)
        .def_readonly("min_decode_step_ms", &aurel::InferenceProfile::min_decode_step_ms)
        .def_readonly("max_decode_step_ms", &aurel::InferenceProfile::max_decode_step_ms)
        .def_readonly("median_decode_step_ms", &aurel::InferenceProfile::median_decode_step_ms)
        .def_readonly("p95_decode_step_ms", &aurel::InferenceProfile::p95_decode_step_ms)
        .def_readonly("model_load", &aurel::InferenceProfile::model_load)
        .def_readonly("prefill", &aurel::InferenceProfile::prefill)
        .def_readonly("decode_forward", &aurel::InferenceProfile::decode_forward)
        .def_readonly("total_forward", &aurel::InferenceProfile::total_forward)
        .def_readonly("decode_steps", &aurel::InferenceProfile::decode_steps)
        .def_readonly("memory", &aurel::InferenceProfile::memory)
        .def_readonly("prefill_accounted_ms", &aurel::InferenceProfile::prefill_accounted_ms)
        .def_readonly("prefill_unaccounted_ms", &aurel::InferenceProfile::prefill_unaccounted_ms)
        .def_readonly("decode_accounted_ms", &aurel::InferenceProfile::decode_accounted_ms)
        .def_readonly("decode_unaccounted_ms", &aurel::InferenceProfile::decode_unaccounted_ms)
        .def_readonly("request_accounted_ms", &aurel::InferenceProfile::request_accounted_ms)
        .def_readonly("request_unaccounted_ms", &aurel::InferenceProfile::request_unaccounted_ms);

    // -------------------------------------------------------------------------
    // Tokenizer & PreToken
    // -------------------------------------------------------------------------
    py::class_<aurel::PreToken>(m, "PreToken")
        .def(py::init<>())
        .def_readonly("text", &aurel::PreToken::text)
        .def_readonly("start", &aurel::PreToken::start)
        .def_readonly("end", &aurel::PreToken::end)
        .def_readonly("char_start", &aurel::PreToken::char_start)
        .def_readonly("char_end", &aurel::PreToken::char_end)
        .def("__eq__", [](const aurel::PreToken& a, const aurel::PreToken& b) {
            return a.text == b.text && a.start == b.start && a.end == b.end &&
                   a.char_start == b.char_start && a.char_end == b.char_end;
        })
        .def("__repr__", [](const aurel::PreToken& pt) {
            std::string text_repr;
            try {
                py::object s = py::str(pt.text);
                if (py::len(s) > 64) {
                    s = s[py::slice(py::ssize_t{0}, py::ssize_t{64}, py::ssize_t{1})];
                    text_repr = py::repr(s).cast<std::string>() + "...";
                } else {
                    text_repr = py::repr(s).cast<std::string>();
                }
            } catch (...) {
                text_repr = "'" + aurel::sanitize_display_string(pt.text, 64) + "'";
            }
            return "<PreToken text=" + text_repr +
                   " start=" + std::to_string(pt.start) +
                   " end=" + std::to_string(pt.end) +
                   " char_start=" + std::to_string(pt.char_start) +
                   " char_end=" + std::to_string(pt.char_end) + ">";
        });

    py::class_<aurel::Tokenizer>(m, "Tokenizer")
        .def(py::init<>())
        .def_static(
            "from_tokenizer_json",
            [](const std::string& path, const aurel::ResourceLimits& limits) {
                AUREL_CHECK(!path.empty(), aurel::ErrorCode::InvalidArgument,
                            "path must not be empty");
                AUREL_CHECK(path.find('\0') == std::string::npos,
                            aurel::ErrorCode::InvalidArgument,
                            "path must not contain embedded null bytes");
                const aurel::ResourceLimits limits_copy = limits;
                py::gil_scoped_release release;
                return aurel::Tokenizer::from_tokenizer_json(path, limits_copy);
            },
            py::arg("path"),
            py::arg("limits") = aurel::ResourceLimits{})
        .def_static(
            "from_vocab",
            [](std::vector<std::string> id_to_token,
               std::vector<std::pair<std::string, std::string>> bpe_merges,
               int64_t bos_id,
               int64_t eos_id,
               int64_t unk_id,
               int64_t pad_id) {
                AUREL_CHECK(!id_to_token.empty(), aurel::ErrorCode::InvalidArgument,
                            "id_to_token must not be empty");
                py::gil_scoped_release release;
                return aurel::Tokenizer::from_vocab(
                    std::move(id_to_token), std::move(bpe_merges),
                    bos_id, eos_id, unk_id, pad_id);
            },
            py::arg("id_to_token"),
            py::arg("bpe_merges") = std::vector<std::pair<std::string, std::string>>{},
            py::arg("bos_id") = int64_t{1},
            py::arg("eos_id") = int64_t{2},
            py::arg("unk_id") = int64_t{0},
            py::arg("pad_id") = int64_t{0})
        .def(
            "pre_tokenize",
            [](const aurel::Tokenizer& self, const std::string& text) {
                py::gil_scoped_release release;
                return self.pre_tokenize(text);
            },
            py::arg("text"))
        .def(
            "encode",
            [](const aurel::Tokenizer& self, const std::string& text, bool add_bos) {
                py::gil_scoped_release release;
                return self.encode(text, add_bos);
            },
            py::arg("text"),
            py::arg("add_bos") = true)
        .def(
            "decode",
            [](const aurel::Tokenizer& self,
               const std::vector<int64_t>& ids,
               bool skip_special_tokens) {
                std::string out;
                {
                    py::gil_scoped_release release;
                    out = self.decode(ids, skip_special_tokens);
                }
                return py_utf8_replace(out);
            },
            py::arg("ids"),
            py::arg("skip_special_tokens") = true)
        .def(
            "decode_token",
            [](const aurel::Tokenizer& self, int64_t id) {
                std::string out;
                {
                    py::gil_scoped_release release;
                    out = self.decode_token(id);
                }
                return py_utf8_replace(out);
            },
            py::arg("id"))
        .def_property_readonly("vocab_size", &aurel::Tokenizer::vocab_size)
        .def_property_readonly("bos_id", &aurel::Tokenizer::bos_id)
        .def_property_readonly("eos_id", &aurel::Tokenizer::eos_id)
        .def_property_readonly("unk_id", &aurel::Tokenizer::unk_id)
        .def_property_readonly("pad_id", &aurel::Tokenizer::pad_id)
        .def_property_readonly("is_loaded", &aurel::Tokenizer::is_loaded)
        .def("__repr__", [](const aurel::Tokenizer& t) {
            return "<Tokenizer is_loaded=" + std::string(t.is_loaded() ? "True" : "False") +
                   " vocab_size=" + std::to_string(t.vocab_size()) +
                   " bos_id=" + std::to_string(t.bos_id()) +
                   " eos_id=" + std::to_string(t.eos_id()) + ">";
        });

    // -------------------------------------------------------------------------
    // Tensor
    // -------------------------------------------------------------------------
    py::class_<aurel::Tensor>(m, "Tensor")
        .def(py::init<>())
        .def_static(
            "zeros",
            [](const std::vector<int64_t>& shape, aurel::DType dtype, aurel::DeviceType device) {
                validate_py_shape(shape);
                return aurel::Tensor::zeros(shape, dtype, device);
            },
            py::arg("shape"),
            py::arg("dtype") = aurel::DType::FP32,
            py::arg("device") = aurel::DeviceType::CPU)
        .def_static(
            "empty",
            [](const std::vector<int64_t>& shape, aurel::DType dtype, aurel::DeviceType device) {
                validate_py_shape(shape);
                return aurel::Tensor::empty(shape, dtype, device, nullptr);
            },
            py::arg("shape"),
            py::arg("dtype") = aurel::DType::FP32,
            py::arg("device") = aurel::DeviceType::CPU)
        .def_static(
            "from_list",
            [](const std::vector<int64_t>& shape, const std::vector<float>& floats) {
                validate_py_shape(shape);
                return aurel::Tensor::from_vector(shape, floats);
            },
            py::arg("shape"),
            py::arg("floats"))
        .def_static(
            "from_int64_list",
            [](const std::vector<int64_t>& shape, const std::vector<int64_t>& values) {
                validate_py_shape(shape);
                const size_t expected = aurel::checked_numel(shape);
                AUREL_CHECK(values.size() == expected,
                            aurel::ErrorCode::ShapeMismatch,
                            "from_int64_list element count does not match shape");
                const size_t nbytes = aurel::checked_mul_size(expected, sizeof(int64_t), "int64 tensor bytes");
                return aurel::Tensor::from_raw_copy(
                    shape, aurel::DType::INT64, values.empty() ? nullptr : values.data(), nbytes,
                    aurel::DeviceType::CPU);
            },
            py::arg("shape"),
            py::arg("values"))
        .def_static(
            "from_int32_list",
            [](const std::vector<int64_t>& shape, const std::vector<int32_t>& values) {
                validate_py_shape(shape);
                const size_t expected = aurel::checked_numel(shape);
                AUREL_CHECK(values.size() == expected,
                            aurel::ErrorCode::ShapeMismatch,
                            "from_int32_list element count does not match shape");
                const size_t nbytes = aurel::checked_mul_size(expected, sizeof(int32_t), "int32 tensor bytes");
                return aurel::Tensor::from_raw_copy(
                    shape, aurel::DType::INT32, values.empty() ? nullptr : values.data(), nbytes,
                    aurel::DeviceType::CPU);
            },
            py::arg("shape"),
            py::arg("values"))
        .def_static(
            "from_uint8_list",
            [](const std::vector<int64_t>& shape, const std::vector<uint8_t>& values) {
                validate_py_shape(shape);
                const size_t expected = aurel::checked_numel(shape);
                AUREL_CHECK(values.size() == expected,
                            aurel::ErrorCode::ShapeMismatch,
                            "from_uint8_list element count does not match shape");
                return aurel::Tensor::from_raw_copy(
                    shape, aurel::DType::UINT8, values.empty() ? nullptr : values.data(), expected,
                    aurel::DeviceType::CPU);
            },
            py::arg("shape"),
            py::arg("values"))
        .def_property_readonly("shape", &aurel::Tensor::shape)
        .def_property_readonly("strides", &aurel::Tensor::strides)
        .def_property_readonly("ndim", &aurel::Tensor::ndim)
        .def_property_readonly("numel", &aurel::Tensor::numel)
        .def_property_readonly("nbytes", &aurel::Tensor::nbytes)
        .def_property_readonly("dtype", &aurel::Tensor::dtype)
        .def_property_readonly("device", &aurel::Tensor::device)
        .def_property_readonly("is_contiguous", &aurel::Tensor::is_contiguous)
        .def_property_readonly("is_read_only", &aurel::Tensor::is_read_only)
        .def_property_readonly("is_defined", &aurel::Tensor::is_defined)
        .def(
            "at",
            [](const aurel::Tensor& t, int64_t flat_idx) {
                AUREL_CHECK(flat_idx >= 0, aurel::ErrorCode::OutOfBounds,
                            "Flat index cannot be negative");
                return t.at(static_cast<size_t>(flat_idx));
            },
            py::arg("flat"))
        .def(
            "at2d",
            [](const aurel::Tensor& t, int64_t r, int64_t c) {
                AUREL_CHECK(r >= 0 && c >= 0, aurel::ErrorCode::OutOfBounds,
                            "2D indices cannot be negative");
                return t.at(static_cast<size_t>(r), static_cast<size_t>(c));
            },
            py::arg("r"),
            py::arg("c"))
        .def(
            "to_list",
            [](const aurel::Tensor& t) -> py::object {
                AUREL_CHECK(t.is_defined(), aurel::ErrorCode::InvalidArgument,
                            "Cannot convert undefined Tensor to list");
                AUREL_CHECK(t.device() == aurel::DeviceType::CPU, aurel::ErrorCode::UnsupportedOperation,
                            "to_list() requires a CPU tensor; call to_device(DeviceType::CPU) explicitly");
                if (t.dtype() == aurel::DType::INT32) {
                    if (t.numel() == 0) {
                        return py::list();
                    }
                    aurel::Tensor src = t.is_contiguous() ? t : t.contiguous();
                    const int32_t* p = src.data<int32_t>();
                    return py::cast(std::vector<int32_t>(p, p + src.numel()));
                }
                if (t.dtype() == aurel::DType::INT64) {
                    if (t.numel() == 0) {
                        return py::list();
                    }
                    aurel::Tensor src = t.is_contiguous() ? t : t.contiguous();
                    const int64_t* p = src.data<int64_t>();
                    return py::cast(std::vector<int64_t>(p, p + src.numel()));
                }
                if (t.dtype() == aurel::DType::UINT8) {
                    if (t.numel() == 0) {
                        return py::list();
                    }
                    aurel::Tensor src = t.is_contiguous() ? t : t.contiguous();
                    const uint8_t* p = src.data<uint8_t>();
                    return py::cast(std::vector<uint8_t>(p, p + src.numel()));
                }
                return py::cast(t.to_float_vector());
            })
        .def(
            "view",
            [](const aurel::Tensor& t, const std::vector<int64_t>& new_shape) {
                validate_py_shape(new_shape);
                return t.view(new_shape);
            },
            py::arg("new_shape"))
        .def(
            "reshape",
            [](const aurel::Tensor& t, const std::vector<int64_t>& new_shape) {
                validate_py_shape(new_shape);
                return t.reshape(new_shape);
            },
            py::arg("new_shape"))
        .def(
            "slice",
            [](const aurel::Tensor& t, int64_t axis, int64_t start, int64_t end) {
                AUREL_CHECK(axis >= 0, aurel::ErrorCode::InvalidArgument,
                            "slice axis cannot be negative");
                return t.slice(static_cast<size_t>(axis), start, end);
            },
            py::arg("axis"),
            py::arg("start"),
            py::arg("end"))
        .def(
            "transpose_view",
            [](const aurel::Tensor& t, int64_t dim0, int64_t dim1) {
                AUREL_CHECK(dim0 >= 0 && dim1 >= 0, aurel::ErrorCode::InvalidArgument,
                            "transpose_view dimensions cannot be negative");
                return t.transpose_view(static_cast<size_t>(dim0), static_cast<size_t>(dim1));
            },
            py::arg("dim0"),
            py::arg("dim1"))
        .def("contiguous", &aurel::Tensor::contiguous)
        .def("clone", &aurel::Tensor::clone)
        .def("to_dtype", &aurel::Tensor::to_dtype, py::arg("target_dtype"))
        .def("to_device", &aurel::Tensor::to_device, py::arg("target_device"))
        .def("shape_string", &aurel::Tensor::shape_string)
        .def("__repr__", [](const aurel::Tensor& t) {
            return "<Tensor shape=" + t.shape_string() +
                   " dtype=" + std::string(aurel::dtype_name(t.dtype())) +
                   " device=" + std::string(aurel::device_name(t.device())) + ">";
        });

    // -------------------------------------------------------------------------
    // InferenceEngine
    // -------------------------------------------------------------------------
    py::class_<aurel::InferenceEngine>(m, "InferenceEngine")
        .def(py::init<>())
        .def_static(
            "inspect_model",
            [](const std::string& model_path,
               const aurel::ResourceLimits& limits,
               int64_t context_length) {
                AUREL_CHECK(!model_path.empty(), aurel::ErrorCode::InvalidArgument,
                            "model_path must not be empty");
                AUREL_CHECK(context_length >= 0, aurel::ErrorCode::InvalidArgument,
                            "context_length must be >= 0");
                const aurel::ResourceLimits limits_copy = limits;
                py::gil_scoped_release release;
                return aurel::InferenceEngine::inspect_model(model_path, limits_copy, context_length);
            },
            py::arg("model_path"),
            py::arg("limits") = aurel::ResourceLimits{},
            py::arg("context_length") = 0)
        .def(
            "load",
            [](aurel::InferenceEngine& self,
               const std::string& model_path,
               const aurel::RuntimeLoadOptions& options) {
                AUREL_CHECK(!model_path.empty(), aurel::ErrorCode::InvalidArgument,
                            "model_path must not be empty");
                const aurel::RuntimeLoadOptions options_copy = options;
                AUREL_CHECK(options_copy.max_context_length >= 0, aurel::ErrorCode::InvalidArgument,
                            "max_context_length must be >= 0");
                AUREL_CHECK(options_copy.max_batch_size > 0, aurel::ErrorCode::InvalidArgument,
                            "max_batch_size must be > 0");
                py::gil_scoped_release release;
                self.load(model_path, options_copy);
            },
            py::arg("model_path"),
            py::arg("options") = aurel::RuntimeLoadOptions{})
        .def("unload", [](aurel::InferenceEngine& self) {
            py::gil_scoped_release release;
            self.unload();
        })
        .def("is_loaded", &aurel::InferenceEngine::is_loaded)
        .def("config", &aurel::InferenceEngine::config)
        .def("backend_type", &aurel::InferenceEngine::backend_type)
        .def("load_time_ms", &aurel::InferenceEngine::load_time_ms)
        .def("max_context_length", &aurel::InferenceEngine::max_context_length)
        .def("estimated_memory_bytes", &aurel::InferenceEngine::estimated_memory_bytes)
        .def(
            "forward_logits",
            [](const aurel::InferenceEngine& self, const std::vector<int64_t>& token_ids) {
                validate_token_ids_py(token_ids);
                py::gil_scoped_release release;
                return self.forward_logits(token_ids);
            },
            py::arg("token_ids"))
        .def(
            "generate",
            [](aurel::InferenceEngine& self,
               const std::string& prompt,
               const aurel::SamplingParams& params,
               py::object stream_cb) {
                const aurel::SamplingParams params_copy = params;
                validate_sampling_params_py(params_copy);
                SafeStreamBridge bridge(std::move(stream_cb));
                aurel::StreamCallback cpp_cb = bridge.make_cpp_callback();
                aurel::GenerationResult result;
                {
                    py::gil_scoped_release release;
                    result = self.generate(prompt, params_copy, cpp_cb, nullptr);
                }
                if (bridge.callback_failed) {
                    throw aurel::AurelError(aurel::ErrorCode::Cancelled,
                                            "Stream callback raised error: " + bridge.callback_error);
                }
                return result;
            },
            py::arg("prompt"),
            py::arg("params") = aurel::SamplingParams{},
            py::arg("stream_cb") = py::none())
        .def(
            "generate_tokens",
            [](aurel::InferenceEngine& self,
               const std::vector<int64_t>& prompt_ids,
               const aurel::SamplingParams& params,
               py::object stream_cb) {
                validate_token_ids_py(prompt_ids);
                const aurel::SamplingParams params_copy = params;
                validate_sampling_params_py(params_copy);
                SafeStreamBridge bridge(std::move(stream_cb));
                aurel::StreamCallback cpp_cb = bridge.make_cpp_callback();
                aurel::GenerationResult result;
                {
                    py::gil_scoped_release release;
                    result = self.generate_tokens(prompt_ids, params_copy, cpp_cb, nullptr);
                }
                if (bridge.callback_failed) {
                    throw aurel::AurelError(aurel::ErrorCode::Cancelled,
                                            "Stream callback raised error: " + bridge.callback_error);
                }
                return result;
            },
            py::arg("prompt_ids"),
            py::arg("params") = aurel::SamplingParams{},
            py::arg("stream_cb") = py::none())
        .def(
            "generate_batch",
            [](aurel::InferenceEngine& self,
               const std::vector<std::string>& prompts,
               const aurel::SamplingParams& params,
               const std::optional<PyCancelToken>& cancel_token) {
                AUREL_CHECK(!prompts.empty(), aurel::ErrorCode::InvalidArgument,
                            "prompts list must not be empty");
                const aurel::SamplingParams params_copy = params;
                validate_sampling_params_py(params_copy);
                std::shared_ptr<std::atomic<bool>> cancel_flag =
                    cancel_token.has_value() ? cancel_token->flag : nullptr;
                py::gil_scoped_release release;
                return self.generate_batch(prompts, params_copy, cancel_flag.get());
            },
            py::arg("prompts"),
            py::arg("params") = aurel::SamplingParams{},
            py::arg("cancel_token") = std::nullopt)
        .def(
            "pre_tokenize",
            [](const aurel::InferenceEngine& self, const std::string& text) {
                py::gil_scoped_release release;
                auto tok = self.tokenizer();
                AUREL_CHECK(tok != nullptr && tok->is_loaded(),
                            aurel::ErrorCode::RuntimeError,
                            "Tokenizer is not loaded");
                return tok->pre_tokenize(text);
            },
            py::arg("text"))
        .def(
            "encode",
            [](const aurel::InferenceEngine& self, const std::string& text, bool add_bos) {
                py::gil_scoped_release release;
                return self.encode(text, add_bos);
            },
            py::arg("text"),
            py::arg("add_bos") = true)
        .def(
            "decode",
            [](const aurel::InferenceEngine& self,
               const std::vector<int64_t>& ids,
               bool skip_special) {
                std::string out;
                {
                    py::gil_scoped_release release;
                    out = self.decode(ids, skip_special);
                }
                return py_utf8_replace(out);
            },
            py::arg("ids"),
            py::arg("skip_special") = true)
        .def("weight_map", [](const aurel::InferenceEngine& self) {
            std::vector<aurel::WeightMappingEntry> entries;
            {
                py::gil_scoped_release release;
                entries = self.weight_map();
            }
            py::list out;
            for (const auto& entry : entries) {
                py::dict item;
                item["canonical_name"] = entry.canonical_name;
                item["source_name"] = entry.source_name;
                item["expected_shape"] = entry.expected_shape;
                item["optional"] = entry.optional;
                item["present"] = entry.present;
                out.append(std::move(item));
            }
            return out;
        })
        .def("set_profiling_enabled", &aurel::InferenceEngine::set_profiling_enabled,
             py::arg("enabled"))
        .def("profiling_enabled", &aurel::InferenceEngine::profiling_enabled)
        .def("last_profile", &aurel::InferenceEngine::last_profile)
        .def("last_load_profile", &aurel::InferenceEngine::last_load_profile)
        .def(
            "profile_forward_logits",
            [](const aurel::InferenceEngine& self, const std::vector<int64_t>& token_ids) {
                validate_token_ids_py(token_ids);
                py::gil_scoped_release release;
                return self.profile_forward_logits(token_ids);
            },
            py::arg("token_ids"))
        .def(
            "profile_generate",
            [](aurel::InferenceEngine& self,
               const std::string& prompt,
               const aurel::SamplingParams& params,
               py::object stream_cb) {
                const aurel::SamplingParams params_copy = params;
                validate_sampling_params_py(params_copy);
                SafeStreamBridge bridge(std::move(stream_cb));
                aurel::StreamCallback cpp_cb = bridge.make_cpp_callback();
                std::pair<aurel::GenerationResult, aurel::InferenceProfile> result;
                {
                    py::gil_scoped_release release;
                    result = self.profile_generate(prompt, params_copy, cpp_cb, nullptr);
                }
                if (bridge.callback_failed) {
                    throw aurel::AurelError(aurel::ErrorCode::Cancelled,
                                            "Stream callback raised error: " + bridge.callback_error);
                }
                return result;
            },
            py::arg("prompt"),
            py::arg("params") = aurel::SamplingParams{},
            py::arg("stream_cb") = py::none())
        .def(
            "profile_generate_tokens",
            [](aurel::InferenceEngine& self,
               const std::vector<int64_t>& prompt_ids,
               const aurel::SamplingParams& params,
               py::object stream_cb) {
                validate_token_ids_py(prompt_ids);
                const aurel::SamplingParams params_copy = params;
                validate_sampling_params_py(params_copy);
                SafeStreamBridge bridge(std::move(stream_cb));
                aurel::StreamCallback cpp_cb = bridge.make_cpp_callback();
                std::pair<aurel::GenerationResult, aurel::InferenceProfile> result;
                {
                    py::gil_scoped_release release;
                    result = self.profile_generate_tokens(prompt_ids, params_copy, cpp_cb, nullptr);
                }
                if (bridge.callback_failed) {
                    throw aurel::AurelError(aurel::ErrorCode::Cancelled,
                                            "Stream callback raised error: " + bridge.callback_error);
                }
                return result;
            },
            py::arg("prompt_ids"),
            py::arg("params") = aurel::SamplingParams{},
            py::arg("stream_cb") = py::none());

    // -------------------------------------------------------------------------
    // ops submodule
    // -------------------------------------------------------------------------
    py::module_ ops = m.def_submodule("ops", "Native AUREL tensor operators");

    ops.def("add", &aurel::ops::add,
            py::arg("a"), py::arg("b"), py::arg("backend") = std::nullopt);
    ops.def("sub", &aurel::ops::sub,
            py::arg("a"), py::arg("b"), py::arg("backend") = std::nullopt);
    ops.def("mul", &aurel::ops::mul,
            py::arg("a"), py::arg("b"), py::arg("backend") = std::nullopt);
    ops.def("div", &aurel::ops::div,
            py::arg("a"), py::arg("b"), py::arg("backend") = std::nullopt);
    ops.def(
        "scale",
        [](const aurel::Tensor& a, float factor, std::optional<aurel::BackendType> backend) {
            validate_finite_float(factor, "factor");
            return aurel::ops::scale(a, factor, backend);
        },
        py::arg("a"), py::arg("factor"), py::arg("backend") = std::nullopt);
    ops.def(
        "matmul",
        [](const aurel::Tensor& a, const aurel::Tensor& b,
           std::optional<aurel::BackendType> backend) {
            py::gil_scoped_release release;
            return aurel::ops::matmul(a, b, backend);
        },
        py::arg("a"), py::arg("b"), py::arg("backend") = std::nullopt);
    ops.def(
        "linear",
        [](const aurel::Tensor& x,
           const aurel::Tensor& weight,
           const std::optional<aurel::Tensor>& bias,
           std::optional<aurel::BackendType> backend) {
            py::gil_scoped_release release;
            return aurel::ops::linear(x, weight, bias, backend);
        },
        py::arg("x"), py::arg("weight"), py::arg("bias") = std::nullopt,
        py::arg("backend") = std::nullopt);
    ops.def("transpose_2d", &aurel::ops::transpose_2d,
            py::arg("a"), py::arg("backend") = std::nullopt);
    ops.def("softmax", &aurel::ops::softmax,
            py::arg("x"), py::arg("axis") = -1, py::arg("backend") = std::nullopt);
    ops.def("silu", &aurel::ops::silu,
            py::arg("x"), py::arg("backend") = std::nullopt);
    ops.def("gelu", &aurel::ops::gelu,
            py::arg("x"), py::arg("backend") = std::nullopt);
    ops.def(
        "rmsnorm",
        [](const aurel::Tensor& x, const aurel::Tensor& weight, float eps,
           std::optional<aurel::BackendType> backend) {
            validate_positive_finite_float(eps, "eps");
            return aurel::ops::rmsnorm(x, weight, eps, backend);
        },
        py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6f,
        py::arg("backend") = std::nullopt);
    ops.def(
        "layernorm",
        [](const aurel::Tensor& x,
           const aurel::Tensor& weight,
           const std::optional<aurel::Tensor>& bias,
           float eps,
           std::optional<aurel::BackendType> backend) {
            validate_positive_finite_float(eps, "eps");
            return aurel::ops::layernorm(x, weight, bias, eps, backend);
        },
        py::arg("x"), py::arg("weight"), py::arg("bias") = std::nullopt,
        py::arg("eps") = 1e-5f, py::arg("backend") = std::nullopt);
    ops.def(
        "rope",
        [](const aurel::Tensor& x,
           int64_t position_offset,
           float rope_theta,
           bool interleaved,
           std::optional<aurel::BackendType> backend) {
            AUREL_CHECK(position_offset >= 0, aurel::ErrorCode::InvalidArgument,
                        "position_offset must be >= 0");
            validate_positive_finite_float(rope_theta, "rope_theta");
            return aurel::ops::rope(x, position_offset, rope_theta, interleaved, backend);
        },
        py::arg("x"), py::arg("position_offset"), py::arg("rope_theta") = 10000.0f,
        py::arg("interleaved") = false, py::arg("backend") = std::nullopt);
    ops.def("embedding", &aurel::ops::embedding,
            py::arg("indices"), py::arg("weight"), py::arg("backend") = std::nullopt);
    ops.def("swiglu", &aurel::ops::swiglu,
            py::arg("gate"), py::arg("up"), py::arg("backend") = std::nullopt);
    ops.def(
        "attention_naive",
        [](const aurel::Tensor& q,
           const aurel::Tensor& k,
           const aurel::Tensor& v,
           bool causal,
           std::optional<float> scale_override,
           std::optional<aurel::BackendType> backend) {
            if (scale_override.has_value()) {
                validate_positive_finite_float(*scale_override, "scale_override");
            }
            py::gil_scoped_release release;
            return aurel::ops::attention_naive(q, k, v, causal, scale_override, backend);
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = true,
        py::arg("scale_override") = std::nullopt, py::arg("backend") = std::nullopt);
    ops.def(
        "attention_tiled",
        [](const aurel::Tensor& q,
           const aurel::Tensor& k,
           const aurel::Tensor& v,
           bool causal,
           std::optional<float> scale_override,
           int64_t block_size,
           std::optional<aurel::BackendType> backend) {
            if (scale_override.has_value()) {
                validate_positive_finite_float(*scale_override, "scale_override");
            }
            AUREL_CHECK(block_size > 0, aurel::ErrorCode::InvalidArgument,
                        "block_size must be > 0");
            py::gil_scoped_release release;
            return aurel::ops::attention_tiled(q, k, v, causal, scale_override, block_size, backend);
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = true,
        py::arg("scale_override") = std::nullopt, py::arg("block_size") = 64,
        py::arg("backend") = std::nullopt);

    // -------------------------------------------------------------------------
    // quant submodule
    // -------------------------------------------------------------------------
    py::module_ quant = m.def_submodule("quant", "Native AUREL quantization operators");

    quant.def("quantize_q8_0", &aurel::quant::quantize_q8_0, py::arg("src_fp32"));
    quant.def("dequantize_q8_0", &aurel::quant::dequantize_q8_0, py::arg("src_q8_0"));
    quant.def("quantize_q4_0", &aurel::quant::quantize_q4_0, py::arg("src_fp32"));
    quant.def("dequantize_q4_0", &aurel::quant::dequantize_q4_0, py::arg("src_q4_0"));
    quant.def("quantize_int8_per_row", &aurel::quant::quantize_int8_per_row, py::arg("src_fp32"));
    quant.def("dequantize_int8_per_row", &aurel::quant::dequantize_int8_per_row,
              py::arg("src_int8"), py::arg("scales_fp32"));
    quant.def("quantize_int4_per_row", &aurel::quant::quantize_int4_per_row, py::arg("src_fp32"));
    quant.def("dequantize_int4_per_row", &aurel::quant::dequantize_int4_per_row,
              py::arg("src_int4"), py::arg("scales_fp32"));
    quant.def(
        "quantized_linear",
        [](const aurel::Tensor& x_fp32,
           const aurel::Tensor& weight_q,
           const std::optional<aurel::Tensor>& bias,
           std::optional<aurel::BackendType> backend) {
            py::gil_scoped_release release;
            return aurel::quant::quantized_linear(x_fp32, weight_q, bias, backend);
        },
        py::arg("x_fp32"), py::arg("weight_q"), py::arg("bias") = std::nullopt,
        py::arg("backend") = std::nullopt);
    quant.def(
        "quantized_linear_per_row",
        [](const aurel::Tensor& x_fp32,
           const aurel::Tensor& weight_q,
           const aurel::Tensor& row_scales,
           const std::optional<aurel::Tensor>& bias,
           std::optional<aurel::BackendType> backend) {
            py::gil_scoped_release release;
            return aurel::quant::quantized_linear_per_row(x_fp32, weight_q, row_scales, bias, backend);
        },
        py::arg("x_fp32"), py::arg("weight_q"), py::arg("row_scales"),
        py::arg("bias") = std::nullopt, py::arg("backend") = std::nullopt);

    // -------------------------------------------------------------------------
    // Top-level helpers
    // -------------------------------------------------------------------------
    m.def("detect_capabilities", []() {
        return aurel::BackendRegistry::instance().detect_capabilities();
    });
    m.def("default_backend", []() {
        return aurel::BackendRegistry::instance().default_backend();
    });
    m.def(
        "set_default_backend",
        [](aurel::BackendType backend) {
            aurel::BackendRegistry::instance().set_default_backend(backend);
        },
        py::arg("backend"));
    m.def(
        "is_backend_available",
        [](aurel::BackendType backend) {
            return aurel::BackendRegistry::instance().is_backend_available(backend);
        },
        py::arg("backend"));
    m.def("memory_pool_stats", []() {
        return aurel::MemoryPool::global_scratch_pool().stats();
    });
    m.def("clear_memory_pool", []() {
        aurel::MemoryPool::global_scratch_pool().clear_free_blocks();
    });
    m.def("query_process_memory", &aurel::query_process_memory);
    m.def(
        "inspect_model",
        [](const std::string& path,
           const aurel::ResourceLimits& limits,
           int64_t context_length) {
            AUREL_CHECK(!path.empty(), aurel::ErrorCode::InvalidArgument,
                        "path must not be empty");
            AUREL_CHECK(context_length >= 0, aurel::ErrorCode::InvalidArgument,
                        "context_length must be >= 0");
            const aurel::ResourceLimits limits_copy = limits;
            py::gil_scoped_release release;
            return aurel::InferenceEngine::inspect_model(path, limits_copy, context_length);
        },
        py::arg("path"),
        py::arg("limits") = aurel::ResourceLimits{},
        py::arg("context_length") = 0);
    m.def("sanitize_display_string", &aurel::sanitize_display_string,
          py::arg("input"), py::arg("max_len") = 256);
    m.def("resolve_safe_path", &aurel::resolve_safe_path,
          py::arg("base_dir"), py::arg("relative_path"));
}
