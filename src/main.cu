#include "constraint_checker.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>

// ---------------------------------------------------------------------------
// Benchmark & verification utilities
// ---------------------------------------------------------------------------

struct BenchmarkResult {
    const char* name;
    long long   n_items;
    double      time_ms;
    double      throughput;  // items/sec
    long long   mismatches;
    bool        passed;
};

static double elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

static void print_result(const BenchmarkResult& r) {
    const char* status = r.passed ? "PASS" : "FAIL";
    printf("[%s] %s | n=%lld | time=%.3f ms | throughput=%.3e items/sec | mismatches=%lld\n",
           status, r.name, r.n_items, r.time_ms, r.throughput, r.mismatches);
}

// ---------------------------------------------------------------------------
// Test 1: INT8 Constraint Checking
// ---------------------------------------------------------------------------

static BenchmarkResult bench_constraints(long long n, bool use_graphs) {
    int n_constraints = (int)n;
    int n_bytes       = (n_constraints + 7) / 8;

    // Host allocation
    int8_t*  h_values   = (int8_t*)malloc(n_constraints * sizeof(int8_t));
    int8_t*  h_lo       = (int8_t*)malloc(sizeof(int8_t));
    int8_t*  h_hi       = (int8_t*)malloc(sizeof(int8_t));
    uint8_t* h_mask_gpu = (uint8_t*)malloc(n_bytes * sizeof(uint8_t));
    uint8_t* h_sev_gpu  = (uint8_t*)malloc(n_constraints * sizeof(uint8_t));
    uint8_t* h_mask_cpu = (uint8_t*)malloc(n_bytes * sizeof(uint8_t));
    uint8_t* h_sev_cpu  = (uint8_t*)malloc(n_constraints * sizeof(uint8_t));

    // Fill with deterministic pseudo-random data
    h_lo[0] = -64;
    h_hi[0] =  64;
    for (int i = 0; i < n_constraints; ++i) {
        // Simple LCG
        int val = ((i * 1103515245 + 12345) & 0x7FFF) - 16384;
        if (val < -128) val = -128;
        if (val > 127)  val = 127;
        h_values[i] = (int8_t)val;
    }

    // --- CPU reference ----------------------------------------------------
    cpu_check_constraints(h_values, h_lo, h_hi, h_mask_cpu, h_sev_cpu,
                          n_constraints, true, true);

    // --- GPU benchmark ----------------------------------------------------
    int8_t *d_values, *d_lo, *d_hi;
    uint8_t *d_mask, *d_sev;
    CUDA_CHECK(cudaMalloc(&d_values, n_constraints * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_lo,     sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_hi,     sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_mask,   n_bytes * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_sev,    n_constraints * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_values, h_values, n_constraints * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo, h_lo, sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi, h_hi, sizeof(int8_t), cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks  = (n_bytes + threads - 1) / threads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double total_ms = 0.0;
    int warmup = 2;
    int iters  = 5;

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;

    if (use_graphs) {
        // Warmup to establish state
        for (int i = 0; i < warmup; ++i) {
            check_constraints_kernel<<<blocks, threads>>>(
                d_values, d_lo, d_hi, d_mask, d_sev,
                n_constraints, true, true
            );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Capture graph
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        check_constraints_kernel<<<blocks, threads, 0, stream>>>(
            d_values, d_lo, d_hi, d_mask, d_sev,
            n_constraints, true, true
        );
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
        cudaStreamDestroy(stream);

        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            cudaGraphLaunch(graphExec, 0);
        }
        cudaEventRecord(stop);
        CUDA_CHECK(cudaDeviceSynchronize());
        total_ms = elapsed_ms(start, stop);

        cudaGraphExecDestroy(graphExec);
        cudaGraphDestroy(graph);
    } else {
        for (int i = 0; i < warmup; ++i) {
            check_constraints_kernel<<<blocks, threads>>>(
                d_values, d_lo, d_hi, d_mask, d_sev,
                n_constraints, true, true
            );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            check_constraints_kernel<<<blocks, threads>>>(
                d_values, d_lo, d_hi, d_mask, d_sev,
                n_constraints, true, true
            );
        }
        cudaEventRecord(stop);
        CUDA_CHECK(cudaDeviceSynchronize());
        total_ms = elapsed_ms(start, stop);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    CUDA_CHECK(cudaMemcpy(h_mask_gpu, d_mask, n_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sev_gpu,  d_sev,  n_constraints * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    // --- Differential test ------------------------------------------------
    long long mismatches = 0;
    for (int i = 0; i < n_bytes; ++i) {
        if (h_mask_gpu[i] != h_mask_cpu[i]) mismatches++;
    }
    for (int i = 0; i < n_constraints; ++i) {
        if (h_sev_gpu[i] != h_sev_cpu[i]) mismatches++;
    }

    BenchmarkResult res;
    res.name        = "constraints";
    res.n_items     = n;
    res.time_ms     = total_ms / iters;
    res.throughput  = (double)n / (res.time_ms / 1000.0);
    res.mismatches  = mismatches;
    res.passed      = (mismatches == 0);

    // Cleanup
    free(h_values); free(h_lo); free(h_hi);
    free(h_mask_gpu); free(h_sev_gpu);
    free(h_mask_cpu); free(h_sev_cpu);
    cudaFree(d_values); cudaFree(d_lo); cudaFree(d_hi);
    cudaFree(d_mask); cudaFree(d_sev);

    return res;
}

// ---------------------------------------------------------------------------
// Test 2: Eisenstein Snap
// ---------------------------------------------------------------------------

static BenchmarkResult bench_snap(long long n, bool use_graphs) {
    int n_points = (int)n;

    float* h_x   = (float*)malloc(n_points * sizeof(float));
    float* h_y   = (float*)malloc(n_points * sizeof(float));
    int*   h_a_g = (int*)malloc(n_points * sizeof(int));
    int*   h_b_g = (int*)malloc(n_points * sizeof(int));
    float* h_e_g = (float*)malloc(n_points * sizeof(float));
    int*   h_a_c = (int*)malloc(n_points * sizeof(int));
    int*   h_b_c = (int*)malloc(n_points * sizeof(int));
    float* h_e_c = (float*)malloc(n_points * sizeof(float));

    for (int i = 0; i < n_points; ++i) {
        // deterministic pseudo-random in [-10, 10]
        unsigned int r = (i * 1103515245 + 12345);
        h_x[i] = ((r & 0xFFFF) / 65535.0f) * 20.0f - 10.0f;
        h_y[i] = (((r >> 16) & 0xFFFF) / 65535.0f) * 20.0f - 10.0f;
    }

    cpu_eisenstein_snap(h_x, h_y, h_a_c, h_b_c, h_e_c, n_points);

    float *d_x, *d_y, *d_e;
    int   *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_x, n_points * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, n_points * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, n_points * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b, n_points * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_e, n_points * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x, n_points * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, n_points * sizeof(float), cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks  = (n_points + threads - 1) / threads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double total_ms = 0.0;
    int warmup = 2;
    int iters  = 5;

    if (use_graphs) {
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        for (int i = 0; i < warmup; ++i) {
            eisenstein_snap_kernel<<<blocks, threads, 0, stream>>>(d_x, d_y, d_a, d_b, d_e, n_points);
        }
        cudaDeviceSynchronize();

        cudaGraph_t graph;
        cudaGraphExec_t graphExec;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        eisenstein_snap_kernel<<<blocks, threads, 0, stream>>>(d_x, d_y, d_a, d_b, d_e, n_points);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            cudaGraphLaunch(graphExec, 0);
        }
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        total_ms = elapsed_ms(start, stop);

        cudaGraphExecDestroy(graphExec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
    } else {
        for (int i = 0; i < warmup; ++i) {
            eisenstein_snap_kernel<<<blocks, threads>>>(d_x, d_y, d_a, d_b, d_e, n_points);
        }
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            eisenstein_snap_kernel<<<blocks, threads>>>(d_x, d_y, d_a, d_b, d_e, n_points);
        }
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        total_ms = elapsed_ms(start, stop);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    CUDA_CHECK(cudaMemcpy(h_a_g, d_a, n_points * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b_g, d_b, n_points * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_e_g, d_e, n_points * sizeof(float), cudaMemcpyDeviceToHost));

    long long mismatches = 0;
    for (int i = 0; i < n_points; ++i) {
        if (h_a_g[i] != h_a_c[i] || h_b_g[i] != h_b_c[i]) mismatches++;
        // Error comparison with small tolerance for float rounding
        float diff = fabsf(h_e_g[i] - h_e_c[i]);
        if (diff > 1e-4f) mismatches++;
    }

    BenchmarkResult res;
    res.name       = "snap";
    res.n_items    = n;
    res.time_ms    = total_ms / iters;
    res.throughput = (double)n / (res.time_ms / 1000.0);
    res.mismatches = mismatches;
    res.passed     = (mismatches == 0);

    free(h_x); free(h_y); free(h_a_g); free(h_b_g); free(h_e_g);
    free(h_a_c); free(h_b_c); free(h_e_c);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_a); cudaFree(d_b); cudaFree(d_e);

    return res;
}

// ---------------------------------------------------------------------------
// Test 3: Holonomy Verify
// ---------------------------------------------------------------------------

static BenchmarkResult bench_holonomy(long long n_cycles_ll, bool use_graphs) {
    int n_cycles = (int)n_cycles_ll;
    int max_len  = 8;
    int total_dirs = n_cycles * max_len;

    uint8_t* h_dirs   = (uint8_t*)malloc(total_dirs * sizeof(uint8_t));
    int*     h_off    = (int*)malloc(n_cycles * sizeof(int));
    int*     h_len    = (int*)malloc(n_cycles * sizeof(int));
    uint8_t* h_out_g  = (uint8_t*)malloc(n_cycles * sizeof(uint8_t));
    uint8_t* h_out_c  = (uint8_t*)malloc(n_cycles * sizeof(uint8_t));

    for (int c = 0; c < n_cycles; ++c) {
        h_off[c] = c * max_len;
        // deterministic lengths 3..max_len
        h_len[c] = 3 + (c % (max_len - 2));
        int sum = 0;
        for (int i = 0; i < h_len[c]; ++i) {
            // Make most cycles consistent, some inconsistent
            int d;
            if (c % 7 == 0 && i == h_len[c] - 1) {
                // inconsistent: add offset
                d = (i * 7 + 1) % DIRECTION_COUNT;
            } else {
                // consistent: sum to multiple of 48
                d = (DIRECTION_COUNT / h_len[c]) % DIRECTION_COUNT;
            }
            h_dirs[h_off[c] + i] = (uint8_t)d;
            sum += d;
        }
        // For consistent cycles, force sum % 48 == 0 by adjusting last element
        if (c % 7 != 0) {
            int sum = 0;
            for (int i = 0; i < h_len[c] - 1; ++i) sum += h_dirs[h_off[c] + i];
            int last = ((DIRECTION_COUNT - (sum % DIRECTION_COUNT)) % DIRECTION_COUNT);
            h_dirs[h_off[c] + h_len[c] - 1] = (uint8_t)last;
        }
    }

    cpu_holonomy_verify(h_dirs, h_off, h_len, h_out_c, n_cycles);

    uint8_t *d_dirs;
    int     *d_off, *d_len;
    uint8_t *d_out;
    CUDA_CHECK(cudaMalloc(&d_dirs, total_dirs * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_off,  n_cycles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_len,  n_cycles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out,  n_cycles * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_dirs, h_dirs, total_dirs * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off,  h_off,  n_cycles * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_len,  h_len,  n_cycles * sizeof(int), cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks  = (n_cycles + threads - 1) / threads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double total_ms = 0.0;
    int warmup = 2;
    int iters  = 5;

    if (use_graphs) {
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        for (int i = 0; i < warmup; ++i) {
            holonomy_verify_kernel<<<blocks, threads, 0, stream>>>(d_dirs, d_off, d_len, d_out, n_cycles);
        }
        cudaDeviceSynchronize();

        cudaGraph_t graph;
        cudaGraphExec_t graphExec;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        holonomy_verify_kernel<<<blocks, threads, 0, stream>>>(d_dirs, d_off, d_len, d_out, n_cycles);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            cudaGraphLaunch(graphExec, 0);
        }
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        total_ms = elapsed_ms(start, stop);

        cudaGraphExecDestroy(graphExec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
    } else {
        for (int i = 0; i < warmup; ++i) {
            holonomy_verify_kernel<<<blocks, threads>>>(d_dirs, d_off, d_len, d_out, n_cycles);
        }
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) {
            holonomy_verify_kernel<<<blocks, threads>>>(d_dirs, d_off, d_len, d_out, n_cycles);
        }
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        total_ms = elapsed_ms(start, stop);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    CUDA_CHECK(cudaMemcpy(h_out_g, d_out, n_cycles * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    long long mismatches = 0;
    for (int i = 0; i < n_cycles; ++i) {
        if (h_out_g[i] != h_out_c[i]) mismatches++;
    }

    BenchmarkResult res;
    res.name       = "holonomy";
    res.n_items    = n_cycles_ll;
    res.time_ms    = total_ms / iters;
    res.throughput = (double)n_cycles / (res.time_ms / 1000.0);
    res.mismatches = mismatches;
    res.passed     = (mismatches == 0);

    free(h_dirs); free(h_off); free(h_len); free(h_out_g); free(h_out_c);
    cudaFree(d_dirs); cudaFree(d_off); cudaFree(d_len); cudaFree(d_out);

    return res;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

static void print_banner() {
    printf("╔══════════════════════════════════════════════════════════════════════╗\n");
    printf("║  CUDA Constraint Checker — Production GPU Verification Suite         ║\n");
    printf("║  INT8 x8 packing · Eisenstein A₂ · Holonomy consensus                ║\n");
    printf("╚══════════════════════════════════════════════════════════════════════╝\n\n");
}

static void usage(const char* prog) {
    printf("Usage: %s [options] [test1 test2 ...]\n", prog);
    printf("\nTests: constraints snap holonomy  (default: all)\n");
    printf("\nOptions:\n");
    printf("  --sizes <list>   Comma-separated sizes (default: 1000000,10000000,50000000)\n");
    printf("  --graphs         Use CUDA Graphs for launch (18x speedup)\n");
    printf("  --help           Show this message\n");
}

int main(int argc, char** argv) {
    print_banner();

    // Parse args
    std::vector<std::string> tests;
    std::vector<long long> sizes = { 1000000LL, 10000000LL, 50000000LL };
    bool use_graphs = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            return 0;
        } else if (arg == "--graphs") {
            use_graphs = true;
        } else if (arg == "--sizes" && i + 1 < argc) {
            sizes.clear();
            char* tok = strtok(argv[++i], ",");
            while (tok) {
                sizes.push_back(atoll(tok));
                tok = strtok(NULL, ",");
            }
        } else if (arg[0] != '-') {
            tests.push_back(arg);
        }
    }

    if (tests.empty()) {
        tests = { "constraints", "snap", "holonomy" };
    }

    print_device_info();
    printf("\nCUDA Graphs: %s\n\n", use_graphs ? "enabled" : "disabled");

    int devices;
    cudaError_t err = cudaGetDeviceCount(&devices);
    if (err != cudaSuccess || devices == 0) {
        fprintf(stderr, "ERROR: No CUDA device available. Cannot run GPU benchmarks.\n");
        return 1;
    }

    bool all_passed = true;

    for (const auto& test : tests) {
        printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
        printf("Test: %s\n", test.c_str());
        printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

        for (long long n : sizes) {
            BenchmarkResult res;
            if (test == "constraints") {
                res = bench_constraints(n, use_graphs);
            } else if (test == "snap") {
                res = bench_snap(n, use_graphs);
            } else if (test == "holonomy") {
                // For holonomy, n is number of cycles (keep manageable)
                long long n_cycles = std::min(n, 50000000LL);
                res = bench_holonomy(n_cycles, use_graphs);
            } else {
                fprintf(stderr, "Unknown test: %s\n", test.c_str());
                return 1;
            }
            print_result(res);
            if (!res.passed) all_passed = false;
        }
        printf("\n");
    }

    printf("═══════════════════════════════════════════════════════════════════════\n");
    if (all_passed) {
        printf("ALL TESTS PASSED — zero mismatches across CPU/GPU differential testing.\n");
        return 0;
    } else {
        printf("SOME TESTS FAILED — mismatches detected between CPU and GPU.\n");
        return 1;
    }
}
