#ifndef CONSTRAINT_CHECKER_CUH
#define CONSTRAINT_CHECKER_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>

// ---------------------------------------------------------------------------
// Constants from constraint-theory-core
// ---------------------------------------------------------------------------

#define OMEGA_RE        (-0.5f)
#define OMEGA_IM        (0.8660254037844386f)   // sqrt(3)/2
#define COVERING_RADIUS (0.5773502691896257f)   // 1/sqrt(3)
#define SAFE_THRESHOLD  (0.2886751345948129f)   // covering_radius / 2
#define DIRECTION_COUNT 48

#define THREADS_PER_BLOCK 256

// ---------------------------------------------------------------------------
// Severity levels for constraint violations
// ---------------------------------------------------------------------------

enum Severity : uint8_t {
    SEVERITY_PASS     = 0,
    SEVERITY_WARN     = 1,   // within 2× deadband
    SEVERITY_CRITICAL = 2    // outside bounds
};

// ---------------------------------------------------------------------------
// CUDA Kernels
// ---------------------------------------------------------------------------

/**
 * check_constraints_kernel — INT8 flat-bounds with saturation.
 *
 * Each thread processes 8 constraints (x8 packing).  The input values are
 * int8; bounds are int8.  Values outside [lo, hi] are flagged in the packed
 * error_mask (1 bit per constraint, 1 = violated).  A per-constraint
 * severity array gives finer granularity (0 = pass, 1 = warn, 2 = critical).
 *
 * @param values        int8 values to check   [n]
 * @param lo            lower bounds           [n] or [1]
 * @param hi            upper bounds           [n] or [1]
 * @param error_mask    output: packed bitmask [n/8]
 * @param severity      output: per-constraint severity [n]
 * @param n_constraints total constraints (must be multiple of 8)
 * @param broadcast_lo  if true, use lo[0] for all constraints
 * @param broadcast_hi  if true, use hi[0] for all constraints
 */
__global__ void check_constraints_kernel(
    const int8_t* __restrict__ values,
    const int8_t* __restrict__ lo,
    const int8_t* __restrict__ hi,
    uint8_t* __restrict__ error_mask,
    uint8_t* __restrict__ severity,
    int n_constraints,
    bool broadcast_lo,
    bool broadcast_hi
);

/**
 * eisenstein_snap_kernel — snap a batch of points to the A₂ lattice.
 *
 * Each thread snaps one (x, y) point to the nearest Eisenstein lattice
 * point (a, b) where z = a + b·ω.  The quantization error is returned.
 *
 * @param x         input real coordinates      [n]
 * @param y         input imag coordinates      [n]
 * @param a_out     lattice coordinate a        [n]
 * @param b_out     lattice coordinate b        [n]
 * @param error_out quantization error          [n]
 * @param n_points  number of points
 */
__global__ void eisenstein_snap_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    int* __restrict__ a_out,
    int* __restrict__ b_out,
    float* __restrict__ error_out,
    int n_points
);

/**
 * holonomy_verify_kernel — verify consistency of direction cycles.
 *
 * Each thread handles one cycle.  The directions array holds all direction
 * indices (0–47) concatenated.  cycle_offsets[i] is the start index of cycle i
 * in the directions array.  cycle_lengths[i] is its length.
 *
 * @param directions      all direction indices concatenated [total_dirs]
 * @param cycle_offsets   start index of each cycle          [n_cycles]
 * @param cycle_lengths   length of each cycle               [n_cycles]
 * @param out             1 if consistent (holonomy==0), 0 otherwise [n_cycles]
 * @param n_cycles        number of cycles
 */
__global__ void holonomy_verify_kernel(
    const uint8_t* __restrict__ directions,
    const int* __restrict__ cycle_offsets,
    const int* __restrict__ cycle_lengths,
    uint8_t* __restrict__ out,
    int n_cycles
);

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

inline void check_cuda_error(const char* label) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", label, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

inline void cuda_assert(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA assert %s:%d: %s\n", file, line, cudaGetErrorString(code));
        exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(err) cuda_assert(err, __FILE__, __LINE__)

void print_device_info();

// ---------------------------------------------------------------------------
// CPU reference implementations (for differential testing)
// ---------------------------------------------------------------------------

void cpu_check_constraints(
    const int8_t* values,
    const int8_t* lo,
    const int8_t* hi,
    uint8_t* error_mask,
    uint8_t* severity,
    int n_constraints,
    bool broadcast_lo,
    bool broadcast_hi
);

void cpu_eisenstein_snap(
    const float* x,
    const float* y,
    int* a_out,
    int* b_out,
    float* error_out,
    int n_points
);

void cpu_holonomy_verify(
    const uint8_t* directions,
    const int* cycle_offsets,
    const int* cycle_lengths,
    uint8_t* out,
    int n_cycles
);

// ---------------------------------------------------------------------------
// GPU wrappers (allocation + kernel launch + copy back)
// ---------------------------------------------------------------------------

void gpu_check_constraints(
    const int8_t* h_values,
    const int8_t* h_lo,
    const int8_t* h_hi,
    uint8_t* h_error_mask,
    uint8_t* h_severity,
    int n_constraints,
    bool broadcast_lo,
    bool broadcast_hi
);

void gpu_eisenstein_snap(
    const float* h_x,
    const float* h_y,
    int* h_a,
    int* h_b,
    float* h_error,
    int n_points
);

void gpu_holonomy_verify(
    const uint8_t* h_directions,
    const int* h_cycle_offsets,
    const int* h_cycle_lengths,
    uint8_t* h_out,
    int n_cycles,
    int total_directions
);

#endif // CONSTRAINT_CHECKER_CUH
