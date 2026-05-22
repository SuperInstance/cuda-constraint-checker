#include "constraint_checker.cuh"
#include <cmath>
#include <cstring>
#include <algorithm>

// ===========================================================================
// CUDA Kernels
// ===========================================================================

__global__ void check_constraints_kernel(
    const int8_t* __restrict__ values,
    const int8_t* __restrict__ lo,
    const int8_t* __restrict__ hi,
    uint8_t* __restrict__ error_mask,
    uint8_t* __restrict__ severity,
    int n_constraints,
    bool broadcast_lo,
    bool broadcast_hi
) {
    // Each thread processes 8 constraints → 1 output byte.
    int byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int base     = byte_idx * 8;
    if (base >= n_constraints) return;

    uint8_t mask = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = base + i;
        if (idx >= n_constraints) break;

        int8_t v  = values[idx];
        int8_t lb = broadcast_lo ? lo[0] : lo[idx];
        int8_t hb = broadcast_hi ? hi[0] : hi[idx];

        uint8_t sev = SEVERITY_PASS;
        bool violated = false;

        if (v < lb) {
            violated = true;
            sev = SEVERITY_CRITICAL;
        } else if (v > hb) {
            violated = true;
            sev = SEVERITY_CRITICAL;
        } else {
            // warn if within 25% of either bound (deadband approach)
            int8_t range = hb - lb;
            int8_t margin = range >> 2; // range / 4
            if (margin > 0 && (v < lb + margin || v > hb - margin)) {
                sev = SEVERITY_WARN;
            }
        }

        if (violated) mask |= (1u << i);
        severity[idx] = sev;
    }
    error_mask[byte_idx] = mask;
}

__device__ __forceinline__ float d_distance_to(float x, float y, int a, int b) {
    float px = a + b * OMEGA_RE;
    float py = b * OMEGA_IM;
    float dx = x - px;
    float dy = y - py;
    return sqrtf(dx * dx + dy * dy);
}

__global__ void eisenstein_snap_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    int* __restrict__ a_out,
    int* __restrict__ b_out,
    float* __restrict__ error_out,
    int n_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float xv = x[idx];
    float yv = y[idx];

    // b = 2y / sqrt(3),  a = x + b/2
    float b_f = yv / OMEGA_IM;
    float a_f = xv + b_f * 0.5f;

    int a = int(roundf(a_f));
    int b = int(roundf(b_f));

    // Check 6 nearest-neighbor candidates
    float best_err = d_distance_to(xv, yv, a, b);
    int best_a = a, best_b = b;

    // Candidate offsets: (1,0), (-1,0), (0,1), (0,-1), (1,-1), (-1,1)
    const int das[6] = { 1, -1,  0,  0,  1, -1 };
    const int dbs[6] = { 0,  0,  1, -1, -1,  1 };

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int ca = a + das[k];
        int cb = b + dbs[k];
        float err = d_distance_to(xv, yv, ca, cb);
        if (err < best_err) {
            best_err = err;
            best_a = ca;
            best_b = cb;
        }
    }

    a_out[idx]   = best_a;
    b_out[idx]   = best_b;
    error_out[idx] = best_err;
}

__global__ void holonomy_verify_kernel(
    const uint8_t* __restrict__ directions,
    const int* __restrict__ cycle_offsets,
    const int* __restrict__ cycle_lengths,
    uint8_t* __restrict__ out,
    int n_cycles
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cycles) return;

    int offset = cycle_offsets[idx];
    int len    = cycle_lengths[idx];
    int sum    = 0;

    for (int i = 0; i < len; ++i) {
        sum += directions[offset + i];
    }
    out[idx] = (sum % DIRECTION_COUNT == 0) ? 1 : 0;
}

// ===========================================================================
// CPU Reference Implementations
// ===========================================================================

void cpu_check_constraints(
    const int8_t* values,
    const int8_t* lo,
    const int8_t* hi,
    uint8_t* error_mask,
    uint8_t* severity,
    int n_constraints,
    bool broadcast_lo,
    bool broadcast_hi
) {
    int n_bytes = (n_constraints + 7) / 8;
    memset(error_mask, 0, n_bytes);

    for (int i = 0; i < n_constraints; ++i) {
        int8_t v  = values[i];
        int8_t lb = broadcast_lo ? lo[0] : lo[i];
        int8_t hb = broadcast_hi ? hi[0] : hi[i];

        uint8_t sev = SEVERITY_PASS;
        bool violated = false;

        if (v < lb || v > hb) {
            violated = true;
            sev = SEVERITY_CRITICAL;
        } else {
            int8_t range = hb - lb;
            int8_t margin = range >> 2;
            if (margin > 0 && (v < lb + margin || v > hb - margin)) {
                sev = SEVERITY_WARN;
            }
        }

        if (violated) {
            int byte_idx = i / 8;
            int bit_idx  = i % 8;
            error_mask[byte_idx] |= (1u << bit_idx);
        }
        severity[i] = sev;
    }
}

static float cpu_distance_to(float x, float y, int a, int b) {
    float px = a + b * OMEGA_RE;
    float py = b * OMEGA_IM;
    float dx = x - px;
    float dy = y - py;
    return std::sqrt(dx * dx + dy * dy);
}

void cpu_eisenstein_snap(
    const float* x,
    const float* y,
    int* a_out,
    int* b_out,
    float* error_out,
    int n_points
) {
    for (int i = 0; i < n_points; ++i) {
        float xv = x[i];
        float yv = y[i];

        float b_f = yv / OMEGA_IM;
        float a_f = xv + b_f * 0.5f;

        int a = int(std::round(a_f));
        int b = int(std::round(b_f));

        float best_err = cpu_distance_to(xv, yv, a, b);
        int best_a = a, best_b = b;

        const int das[6] = { 1, -1,  0,  0,  1, -1 };
        const int dbs[6] = { 0,  0,  1, -1, -1,  1 };

        for (int k = 0; k < 6; ++k) {
            int ca = a + das[k];
            int cb = b + dbs[k];
            float err = cpu_distance_to(xv, yv, ca, cb);
            if (err < best_err) {
                best_err = err;
                best_a = ca;
                best_b = cb;
            }
        }

        a_out[i] = best_a;
        b_out[i] = best_b;
        error_out[i] = best_err;
    }
}

void cpu_holonomy_verify(
    const uint8_t* directions,
    const int* cycle_offsets,
    const int* cycle_lengths,
    uint8_t* out,
    int n_cycles
) {
    for (int c = 0; c < n_cycles; ++c) {
        int offset = cycle_offsets[c];
        int len    = cycle_lengths[c];
        int sum    = 0;
        for (int i = 0; i < len; ++i) {
            sum += directions[offset + i];
        }
        out[c] = (sum % DIRECTION_COUNT == 0) ? 1 : 0;
    }
}

// ===========================================================================
// GPU Wrappers (host-side memory management + kernel launch)
// ===========================================================================

void print_device_info() {
    int n_devices;
    cudaGetDeviceCount(&n_devices);
    if (n_devices == 0) {
        printf("  No CUDA devices found.\n");
        return;
    }
    for (int i = 0; i < n_devices; ++i) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printf("  GPU %d: %s (SM %d.%d, %d MPs, %dMB VRAM)\n",
               i, prop.name, prop.major, prop.minor,
               prop.multiProcessorCount,
               (int)(prop.totalGlobalMem / 1024 / 1024));
    }
}

void gpu_check_constraints(
    const int8_t* h_values,
    const int8_t* h_lo,
    const int8_t* h_hi,
    uint8_t* h_error_mask,
    uint8_t* h_severity,
    int n_constraints,
    bool broadcast_lo,
    bool broadcast_hi
) {
    int n_bytes = (n_constraints + 7) / 8;

    int8_t *d_values, *d_lo, *d_hi;
    uint8_t *d_mask, *d_sev;

    CUDA_CHECK(cudaMalloc(&d_values, n_constraints * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_lo,     broadcast_lo ? sizeof(int8_t) : n_constraints * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_hi,     broadcast_hi ? sizeof(int8_t) : n_constraints * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_mask,   n_bytes * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_sev,    n_constraints * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_values, h_values, n_constraints * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo, h_lo, broadcast_lo ? sizeof(int8_t) : n_constraints * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi, h_hi, broadcast_hi ? sizeof(int8_t) : n_constraints * sizeof(int8_t), cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks  = (n_bytes + threads - 1) / threads;

    check_constraints_kernel<<<blocks, threads>>>(
        d_values, d_lo, d_hi, d_mask, d_sev,
        n_constraints, broadcast_lo, broadcast_hi
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_error_mask, d_mask, n_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_severity,   d_sev,  n_constraints * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    cudaFree(d_values); cudaFree(d_lo); cudaFree(d_hi);
    cudaFree(d_mask); cudaFree(d_sev);
}

void gpu_eisenstein_snap(
    const float* h_x,
    const float* h_y,
    int* h_a,
    int* h_b,
    float* h_error,
    int n_points
) {
    float *d_x, *d_y;
    int   *d_a, *d_b;
    float *d_error;

    CUDA_CHECK(cudaMalloc(&d_x,     n_points * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,     n_points * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a,     n_points * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b,     n_points * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_error, n_points * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x, n_points * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, n_points * sizeof(float), cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks  = (n_points + threads - 1) / threads;

    eisenstein_snap_kernel<<<blocks, threads>>>(d_x, d_y, d_a, d_b, d_error, n_points);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_a,     d_a,     n_points * sizeof(int),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b,     d_b,     n_points * sizeof(int),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_error, d_error, n_points * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_a); cudaFree(d_b); cudaFree(d_error);
}

void gpu_holonomy_verify(
    const uint8_t* h_directions,
    const int* h_cycle_offsets,
    const int* h_cycle_lengths,
    uint8_t* h_out,
    int n_cycles,
    int total_directions
) {
    uint8_t *d_dirs;
    int     *d_offsets, *d_lengths;
    uint8_t *d_out;

    CUDA_CHECK(cudaMalloc(&d_dirs,    total_directions * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_offsets, n_cycles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_lengths, n_cycles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out,     n_cycles * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_dirs,    h_directions,  total_directions * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, h_cycle_offsets, n_cycles * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lengths, h_cycle_lengths, n_cycles * sizeof(int), cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks  = (n_cycles + threads - 1) / threads;

    holonomy_verify_kernel<<<blocks, threads>>>(d_dirs, d_offsets, d_lengths, d_out, n_cycles);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, n_cycles * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    cudaFree(d_dirs); cudaFree(d_offsets); cudaFree(d_lengths); cudaFree(d_out);
}
