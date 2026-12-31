#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace aurel::cuda_kernels {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr int kTileDim = 16;
constexpr unsigned int kMaxGridX = 65535u;
constexpr unsigned int kMaxGridYZ = 65535u;

inline unsigned int clamp_grid_blocks(size_t blocks, unsigned int max_blocks) {
    if (blocks == 0) return 1u;
    return static_cast<unsigned int>(blocks > max_blocks ? max_blocks : blocks);
}

inline unsigned int clamp_grid_1d(size_t work, unsigned int threads) {
    const size_t blocks = (work + threads - 1) / threads;
    return clamp_grid_blocks(blocks, kMaxGridX);
}

__device__ inline float dev_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

__global__ void kernel_add_f32(const float* a, const float* b, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

__global__ void kernel_sub_f32(const float* a, const float* b, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = a[i] - b[i];
    }
}

__global__ void kernel_mul_f32(const float* a, const float* b, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = a[i] * b[i];
    }
}

__global__ void kernel_div_f32(const float* a, const float* b, float* out, size_t n, int* d_div_zero) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float denom = b[i];
        if (denom == 0.0f) {
            atomicExch(d_div_zero, 1);
            out[i] = 0.0f;
        } else {
            out[i] = a[i] / denom;
        }
    }
}

__global__ void kernel_scale_f32(const float* a, float factor, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = a[i] * factor;
    }
}

__global__ void kernel_matmul_tiled_f32(const float* a,
                                        const float* b,
                                        float* c,
                                        int batches,
                                        int M,
                                        int K,
                                        int N) {
    __shared__ float As[kTileDim][kTileDim];
    __shared__ float Bs[kTileDim][kTileDim];

    const size_t batches_sz = static_cast<size_t>(batches);
    const size_t M_sz = static_cast<size_t>(M);
    const size_t K_sz = static_cast<size_t>(K);
    const size_t N_sz = static_cast<size_t>(N);
    const size_t num_tiles_m = (M_sz + kTileDim - 1) / kTileDim;
    const size_t num_tiles_n = (N_sz + kTileDim - 1) / kTileDim;
    const size_t num_tiles_k = (K_sz + kTileDim - 1) / kTileDim;

    for (size_t batch = blockIdx.z; batch < batches_sz; batch += gridDim.z) {
        const float* ab = a + batch * M_sz * K_sz;
        const float* bb = b + batch * K_sz * N_sz;
        float* cb = c + batch * M_sz * N_sz;

        for (size_t tile_y = blockIdx.y; tile_y < num_tiles_m; tile_y += gridDim.y) {
            const size_t row = tile_y * kTileDim + threadIdx.y;
            for (size_t tile_x = blockIdx.x; tile_x < num_tiles_n; tile_x += gridDim.x) {
                const size_t col = tile_x * kTileDim + threadIdx.x;
                float acc = 0.0f;
                for (size_t t = 0; t < num_tiles_k; ++t) {
                    const size_t a_col = t * kTileDim + threadIdx.x;
                    const size_t b_row = t * kTileDim + threadIdx.y;
                    As[threadIdx.y][threadIdx.x] =
                        (row < M_sz && a_col < K_sz) ? ab[row * K_sz + a_col] : 0.0f;
                    Bs[threadIdx.y][threadIdx.x] =
                        (b_row < K_sz && col < N_sz) ? bb[b_row * N_sz + col] : 0.0f;
                    __syncthreads();
                    for (int k = 0; k < kTileDim; ++k) {
                        acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
                    }
                    __syncthreads();
                }
                if (row < M_sz && col < N_sz) {
                    cb[row * N_sz + col] = acc;
                }
            }
        }
    }
}

__global__ void kernel_linear_f32(const float* x,
                                  const float* w,
                                  const float* bias,
                                  float* out,
                                  int rows,
                                  int K,
                                  int N) {
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t K_sz = static_cast<size_t>(K);
    const size_t N_sz = static_cast<size_t>(N);
    const size_t row_stride = static_cast<size_t>(gridDim.y) * blockDim.y;
    const size_t col_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
         row < rows_sz; row += row_stride) {
        const float* x_row = x + row * K_sz;
        for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             col < N_sz; col += col_stride) {
            float acc = (bias != nullptr) ? bias[col] : 0.0f;
            const float* w_row = w + col * K_sz;
            for (size_t k = 0; k < K_sz; ++k) {
                acc += x_row[k] * w_row[k];
            }
            out[row * N_sz + col] = acc;
        }
    }
}

__global__ void kernel_transpose_2d_f32(const float* src, float* dst, int rows, int cols) {
    __shared__ float tile[kTileDim][kTileDim + 1];
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t cols_sz = static_cast<size_t>(cols);
    const size_t num_tiles_x = (cols_sz + kTileDim - 1) / kTileDim;
    const size_t num_tiles_y = (rows_sz + kTileDim - 1) / kTileDim;

    for (size_t tile_y = blockIdx.y; tile_y < num_tiles_y; tile_y += gridDim.y) {
        for (size_t tile_x = blockIdx.x; tile_x < num_tiles_x; tile_x += gridDim.x) {
            const size_t x = tile_x * kTileDim + threadIdx.x;
            const size_t y = tile_y * kTileDim + threadIdx.y;
            if (x < cols_sz && y < rows_sz) {
                tile[threadIdx.y][threadIdx.x] = src[y * cols_sz + x];
            }
            __syncthreads();
            const size_t tx = tile_y * kTileDim + threadIdx.x;
            const size_t ty = tile_x * kTileDim + threadIdx.y;
            if (tx < rows_sz && ty < cols_sz) {
                dst[ty * rows_sz + tx] = tile[threadIdx.x][threadIdx.y];
            }
            __syncthreads();
        }
    }
}

__global__ void kernel_softmax_f32(const float* x, float* out, int outer, int dim_size, int inner) {
    extern __shared__ float smem_f32[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t tid_sz = static_cast<size_t>(threadIdx.x);
    const size_t bdim_sz = static_cast<size_t>(blockDim.x);
    const size_t inner_sz = static_cast<size_t>(inner);
    const size_t dim_sz = static_cast<size_t>(dim_size);
    const size_t total_slices = static_cast<size_t>(outer) * inner_sz;

    for (size_t slice_idx = blockIdx.x; slice_idx < total_slices; slice_idx += gridDim.x) {
        const size_t o = slice_idx / inner_sz;
        const size_t in = slice_idx % inner_sz;
        const size_t base = o * dim_sz * inner_sz + in;

        float local_max = -INFINITY;
        for (size_t d = tid_sz; d < dim_sz; d += bdim_sz) {
            const float v = x[base + d * inner_sz];
            if (v > local_max) local_max = v;
        }
        smem_f32[tid] = local_max;
        __syncthreads();
        for (int stride = bdim / 2; stride > 0; stride >>= 1) {
            if (tid < stride && smem_f32[tid + stride] > smem_f32[tid]) {
                smem_f32[tid] = smem_f32[tid + stride];
            }
            __syncthreads();
        }
        const float max_val = smem_f32[0];
        __syncthreads();

        float local_sum = 0.0f;
        for (size_t d = tid_sz; d < dim_sz; d += bdim_sz) {
            const float e = expf(x[base + d * inner_sz] - max_val);
            out[base + d * inner_sz] = e;
            local_sum += e;
        }
        smem_f32[tid] = local_sum;
        __syncthreads();
        for (int stride = bdim / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_f32[tid] += smem_f32[tid + stride];
            __syncthreads();
        }
        const float inv_sum = (smem_f32[0] > 0.0f) ? (1.0f / smem_f32[0]) : 0.0f;
        __syncthreads();

        for (size_t d = tid_sz; d < dim_sz; d += bdim_sz) {
            out[base + d * inner_sz] *= inv_sum;
        }
    }
}

__global__ void kernel_silu_f32(const float* x, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        if (v >= 0.0f) {
            out[i] = v / (1.0f + expf(-v));
        } else {
            const float e = expf(v);
            out[i] = v * (e / (1.0f + e));
        }
    }
}

__global__ void kernel_gelu_f32(const float* x, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        out[i] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
}

__global__ void kernel_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int D, float eps) {
    extern __shared__ double smem_f64[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t tid_sz = static_cast<size_t>(threadIdx.x);
    const size_t bdim_sz = static_cast<size_t>(blockDim.x);
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t D_sz = static_cast<size_t>(D);

    for (size_t r = blockIdx.x; r < rows_sz; r += gridDim.x) {
        const float* x_row = x + r * D_sz;
        float* o_row = out + r * D_sz;

        double sum_sq = 0.0;
        for (size_t i = tid_sz; i < D_sz; i += bdim_sz) {
            const double v = static_cast<double>(x_row[i]);
            sum_sq += v * v;
        }
        smem_f64[tid] = sum_sq;
        __syncthreads();
        for (int stride = bdim / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_f64[tid] += smem_f64[tid + stride];
            __syncthreads();
        }
        const double inv_rms = 1.0 / sqrt(smem_f64[0] / static_cast<double>(D) + static_cast<double>(eps));
        __syncthreads();
        for (size_t i = tid_sz; i < D_sz; i += bdim_sz) {
            o_row[i] = static_cast<float>(static_cast<double>(x_row[i]) * inv_rms * static_cast<double>(w[i]));
        }
    }
}

__global__ void kernel_layernorm_f32(const float* x,
                                     const float* w,
                                     const float* bias,
                                     float* out,
                                     int rows,
                                     int D,
                                     float eps) {
    extern __shared__ double smem_f64[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const size_t tid_sz = static_cast<size_t>(threadIdx.x);
    const size_t bdim_sz = static_cast<size_t>(blockDim.x);
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t D_sz = static_cast<size_t>(D);

    for (size_t r = blockIdx.x; r < rows_sz; r += gridDim.x) {
        const float* x_row = x + r * D_sz;
        float* o_row = out + r * D_sz;

        double local_sum = 0.0;
        for (size_t i = tid_sz; i < D_sz; i += bdim_sz) {
            local_sum += static_cast<double>(x_row[i]);
        }
        smem_f64[tid] = local_sum;
        __syncthreads();
        for (int stride = bdim / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_f64[tid] += smem_f64[tid + stride];
            __syncthreads();
        }
        const double mean = smem_f64[0] / static_cast<double>(D);
        __syncthreads();

        double local_var = 0.0;
        for (size_t i = tid_sz; i < D_sz; i += bdim_sz) {
            const double d = static_cast<double>(x_row[i]) - mean;
            local_var += d * d;
        }
        smem_f64[tid] = local_var;
        __syncthreads();
        for (int stride = bdim / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_f64[tid] += smem_f64[tid + stride];
            __syncthreads();
        }
        const double inv_std = 1.0 / sqrt(smem_f64[0] / static_cast<double>(D) + static_cast<double>(eps));
        __syncthreads();

        for (size_t i = tid_sz; i < D_sz; i += bdim_sz) {
            const double bval = (bias != nullptr) ? static_cast<double>(bias[i]) : 0.0;
            o_row[i] = static_cast<float>(
                (static_cast<double>(x_row[i]) - mean) * inv_std * static_cast<double>(w[i]) + bval);
        }
    }
}

__global__ void kernel_rope_f32(const float* x,
                                float* out,
                                int batch,
                                int seq_len,
                                int num_heads,
                                int head_dim,
                                int64_t position_offset,
                                float rope_theta,
                                bool interleaved) {
    const size_t half = static_cast<size_t>(head_dim) / 2;
    const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(seq_len) *
                         static_cast<size_t>(num_heads) * half;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t k = idx % half;
        const size_t tmp1 = idx / half;
        const size_t h = tmp1 % static_cast<size_t>(num_heads);
        const size_t tmp2 = tmp1 / static_cast<size_t>(num_heads);
        const size_t s = tmp2 % static_cast<size_t>(seq_len);
        const size_t b = tmp2 / static_cast<size_t>(seq_len);

        const double pos = static_cast<double>(position_offset + static_cast<int64_t>(s));
        const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta),
                                          static_cast<double>(2 * k) / static_cast<double>(head_dim));
        const double angle = pos * inv_freq;
        const float c = static_cast<float>(cos(angle));
        const float sn = static_cast<float>(sin(angle));

        const size_t base =
            ((b * static_cast<size_t>(seq_len) + s) * static_cast<size_t>(num_heads) + h) *
            static_cast<size_t>(head_dim);
        const size_t i0 = interleaved ? (base + 2 * k) : (base + k);
        const size_t i1 = interleaved ? (base + 2 * k + 1) : (base + k + half);

        const float x0 = x[i0];
        const float x1 = x[i1];
        out[i0] = x0 * c - x1 * sn;
        out[i1] = x0 * sn + x1 * c;
    }
}

__global__ void kernel_embedding_i32_f32(const int32_t* indices,
                                         const float* weight,
                                         float* out,
                                         int n_idx,
                                         int vocab_size,
                                         int hidden,
                                         int* d_oob_flag) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n_idx_sz = static_cast<size_t>(n_idx);
    const size_t hidden_sz = static_cast<size_t>(hidden);

    if (hidden == 0) {
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n_idx_sz; i += stride) {
            const int32_t tok = indices[i];
            if (tok < 0 || tok >= vocab_size) {
                atomicExch(d_oob_flag, 1);
            }
        }
        return;
    }

    const size_t total = n_idx_sz * hidden_sz;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const size_t i = idx / hidden_sz;
        const size_t d = idx % hidden_sz;
        const int32_t tok = indices[i];
        if (tok < 0 || tok >= vocab_size) {
            atomicExch(d_oob_flag, 1);
            out[idx] = 0.0f;
        } else {
            out[idx] = weight[static_cast<size_t>(tok) * hidden_sz + d];
        }
    }
}

__global__ void kernel_embedding_i64_f32(const int64_t* indices,
                                         const float* weight,
                                         float* out,
                                         int n_idx,
                                         int vocab_size,
                                         int hidden,
                                         int* d_oob_flag) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n_idx_sz = static_cast<size_t>(n_idx);
    const size_t hidden_sz = static_cast<size_t>(hidden);

    if (hidden == 0) {
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n_idx_sz; i += stride) {
            const int64_t tok = indices[i];
            if (tok < 0 || tok >= static_cast<int64_t>(vocab_size)) {
                atomicExch(d_oob_flag, 1);
            }
        }
        return;
    }

    const size_t total = n_idx_sz * hidden_sz;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const size_t i = idx / hidden_sz;
        const size_t d = idx % hidden_sz;
        const int64_t tok = indices[i];
        if (tok < 0 || tok >= static_cast<int64_t>(vocab_size)) {
            atomicExch(d_oob_flag, 1);
            out[idx] = 0.0f;
        } else {
            out[idx] = weight[static_cast<size_t>(tok) * hidden_sz + d];
        }
    }
}

__global__ void kernel_matmul_q8_0_f32(const float* x,
                                       const uint8_t* wq,
                                       float* out,
                                       int rows,
                                       int N,
                                       int K) {
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t N_sz = static_cast<size_t>(N);
    const size_t K_sz = static_cast<size_t>(K);
    const size_t num_blocks = K_sz / 32;
    const size_t row_bytes = num_blocks * 34;
    const size_t row_stride = static_cast<size_t>(gridDim.y) * blockDim.y;
    const size_t col_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
         row < rows_sz; row += row_stride) {
        const float* x_row = x + row * K_sz;
        for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             col < N_sz; col += col_stride) {
            const uint8_t* w_row = wq + col * row_bytes;
            float acc = 0.0f;
            for (size_t b = 0; b < num_blocks; ++b) {
                const uint8_t* blk = w_row + b * 34;
                const uint16_t d_bits =
                    static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const float d = dev_fp16_to_fp32(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const float* x_blk = x_row + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    bsum += x_blk[j] * static_cast<float>(qs[j]);
                }
                acc += d * bsum;
            }
            out[row * N_sz + col] = acc;
        }
    }
}

__global__ void kernel_matmul_q4_0_f32(const float* x,
                                       const uint8_t* wq,
                                       float* out,
                                       int rows,
                                       int N,
                                       int K) {
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t N_sz = static_cast<size_t>(N);
    const size_t K_sz = static_cast<size_t>(K);
    const size_t num_blocks = K_sz / 32;
    const size_t row_bytes = num_blocks * 18;
    const size_t row_stride = static_cast<size_t>(gridDim.y) * blockDim.y;
    const size_t col_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
         row < rows_sz; row += row_stride) {
        const float* x_row = x + row * K_sz;
        for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             col < N_sz; col += col_stride) {
            const uint8_t* w_row = wq + col * row_bytes;
            float acc = 0.0f;
            for (size_t b = 0; b < num_blocks; ++b) {
                const uint8_t* blk = w_row + b * 18;
                const uint16_t d_bits =
                    static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const float d = dev_fp16_to_fp32(d_bits);
                const uint8_t* qs = blk + 2;
                const float* x_blk = x_row + b * 32;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
                    const int hi = static_cast<int>(qs[j] >> 4) - 8;
                    bsum += x_blk[j] * static_cast<float>(lo) + x_blk[j + 16] * static_cast<float>(hi);
                }
                acc += d * bsum;
            }
            out[row * N_sz + col] = acc;
        }
    }
}

} // namespace

cudaError_t launch_add_f32(const float* a, const float* b, float* out, size_t n) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_add_f32<<<blocks, threads>>>(a, b, out, n);
    return cudaGetLastError();
}

cudaError_t launch_sub_f32(const float* a, const float* b, float* out, size_t n) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_sub_f32<<<blocks, threads>>>(a, b, out, n);
    return cudaGetLastError();
}

cudaError_t launch_mul_f32(const float* a, const float* b, float* out, size_t n) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_mul_f32<<<blocks, threads>>>(a, b, out, n);
    return cudaGetLastError();
}

cudaError_t launch_div_f32(const float* a, const float* b, float* out, size_t n, int* d_div_zero) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_div_f32<<<blocks, threads>>>(a, b, out, n, d_div_zero);
    return cudaGetLastError();
}

cudaError_t launch_scale_f32(const float* a, float factor, float* out, size_t n) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_scale_f32<<<blocks, threads>>>(a, factor, out, n);
    return cudaGetLastError();
}

cudaError_t launch_matmul_f32(const float* a, const float* b, float* c, int batches, int M, int K, int N) {
    if (batches == 0 || M == 0 || N == 0) return cudaSuccess;
    dim3 block(kTileDim, kTileDim);
    dim3 grid(clamp_grid_blocks((static_cast<size_t>(N) + kTileDim - 1) / kTileDim, kMaxGridX),
              clamp_grid_blocks((static_cast<size_t>(M) + kTileDim - 1) / kTileDim, kMaxGridYZ),
              clamp_grid_blocks(static_cast<size_t>(batches), kMaxGridYZ));
    kernel_matmul_tiled_f32<<<grid, block>>>(a, b, c, batches, M, K, N);
    return cudaGetLastError();
}

cudaError_t launch_linear_f32(const float* x, const float* w, const float* bias, float* out, int rows, int K, int N) {
    if (rows == 0 || N == 0) return cudaSuccess;
    dim3 block(16, 16);
    dim3 grid(clamp_grid_blocks((static_cast<size_t>(N) + 15) / 16, kMaxGridX),
              clamp_grid_blocks((static_cast<size_t>(rows) + 15) / 16, kMaxGridYZ));
    kernel_linear_f32<<<grid, block>>>(x, w, bias, out, rows, K, N);
    return cudaGetLastError();
}

cudaError_t launch_transpose_2d_f32(const float* src, float* dst, int rows, int cols) {
    if (rows == 0 || cols == 0) return cudaSuccess;
    dim3 block(kTileDim, kTileDim);
    dim3 grid(clamp_grid_blocks((static_cast<size_t>(cols) + kTileDim - 1) / kTileDim, kMaxGridX),
              clamp_grid_blocks((static_cast<size_t>(rows) + kTileDim - 1) / kTileDim, kMaxGridYZ));
    kernel_transpose_2d_f32<<<grid, block>>>(src, dst, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_softmax_f32(const float* x, float* out, int outer, int dim_size, int inner) {
    const size_t slices = static_cast<size_t>(outer) * static_cast<size_t>(inner);
    if (slices == 0 || dim_size == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_blocks(slices, kMaxGridX);
    kernel_softmax_f32<<<blocks, threads, threads * sizeof(float)>>>(x, out, outer, dim_size, inner);
    return cudaGetLastError();
}

cudaError_t launch_silu_f32(const float* x, float* out, size_t n) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_silu_f32<<<blocks, threads>>>(x, out, n);
    return cudaGetLastError();
}

cudaError_t launch_gelu_f32(const float* x, float* out, size_t n) {
    if (n == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(n, threads);
    kernel_gelu_f32<<<blocks, threads>>>(x, out, n);
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int D, float eps) {
    if (rows == 0 || D == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_blocks(static_cast<size_t>(rows), kMaxGridX);
    kernel_rmsnorm_f32<<<blocks, threads, threads * sizeof(double)>>>(x, w, out, rows, D, eps);
    return cudaGetLastError();
}

cudaError_t launch_layernorm_f32(const float* x, const float* w, const float* bias, float* out, int rows, int D, float eps) {
    if (rows == 0 || D == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_blocks(static_cast<size_t>(rows), kMaxGridX);
    kernel_layernorm_f32<<<blocks, threads, threads * sizeof(double)>>>(x, w, bias, out, rows, D, eps);
    return cudaGetLastError();
}

cudaError_t launch_rope_f32(const float* x,
                            float* out,
                            int batch,
                            int seq_len,
                            int num_heads,
                            int head_dim,
                            int64_t position_offset,
                            float rope_theta,
                            bool interleaved) {
    const size_t total = static_cast<size_t>(batch) * static_cast<size_t>(seq_len) *
                         static_cast<size_t>(num_heads) * (static_cast<size_t>(head_dim) / 2);
    if (total == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const unsigned int blocks = clamp_grid_1d(total, threads);
    kernel_rope_f32<<<blocks, threads>>>(x, out, batch, seq_len, num_heads, head_dim,
                                         position_offset, rope_theta, interleaved);
    return cudaGetLastError();
}

cudaError_t launch_embedding_i32_f32(const int32_t* indices, const float* weight, float* out,
                                     int n_idx, int vocab_size, int hidden, int* d_oob_flag) {
    if (n_idx == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const size_t work = (hidden == 0)
                            ? static_cast<size_t>(n_idx)
                            : (static_cast<size_t>(n_idx) * static_cast<size_t>(hidden));
    const unsigned int blocks = clamp_grid_1d(work, threads);
    kernel_embedding_i32_f32<<<blocks, threads>>>(indices, weight, out, n_idx, vocab_size, hidden, d_oob_flag);
    return cudaGetLastError();
}

cudaError_t launch_embedding_i64_f32(const int64_t* indices, const float* weight, float* out,
                                     int n_idx, int vocab_size, int hidden, int* d_oob_flag) {
    if (n_idx == 0) return cudaSuccess;
    const unsigned int threads = 256;
    const size_t work = (hidden == 0)
                            ? static_cast<size_t>(n_idx)
                            : (static_cast<size_t>(n_idx) * static_cast<size_t>(hidden));
    const unsigned int blocks = clamp_grid_1d(work, threads);
    kernel_embedding_i64_f32<<<blocks, threads>>>(indices, weight, out, n_idx, vocab_size, hidden, d_oob_flag);
    return cudaGetLastError();
}

cudaError_t launch_matmul_q8_0_f32(const float* x, const uint8_t* wq, float* out, int rows, int N, int K) {
    if (rows == 0 || N == 0) return cudaSuccess;
    dim3 block(16, 16);
    dim3 grid(clamp_grid_blocks((static_cast<size_t>(N) + 15) / 16, kMaxGridX),
              clamp_grid_blocks((static_cast<size_t>(rows) + 15) / 16, kMaxGridYZ));
    kernel_matmul_q8_0_f32<<<grid, block>>>(x, wq, out, rows, N, K);
    return cudaGetLastError();
}

cudaError_t launch_matmul_q4_0_f32(const float* x, const uint8_t* wq, float* out, int rows, int N, int K) {
    if (rows == 0 || N == 0) return cudaSuccess;
    dim3 block(16, 16);
    dim3 grid(clamp_grid_blocks((static_cast<size_t>(N) + 15) / 16, kMaxGridX),
              clamp_grid_blocks((static_cast<size_t>(rows) + 15) / 16, kMaxGridYZ));
    kernel_matmul_q4_0_f32<<<grid, block>>>(x, wq, out, rows, N, K);
    return cudaGetLastError();
}

} // namespace aurel::cuda_kernels
