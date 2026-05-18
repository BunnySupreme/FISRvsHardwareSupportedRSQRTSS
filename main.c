/* main.c */

#include "benchmark.h"

#include <assert.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

/* -------------------------------------------------------------------------
   BENCH_CFLAGS string, recorded into the TSV for reproducibility 
   ------------------------------------------------------------------------- */
#ifndef BENCH_CFLAGS
#define BENCH_CFLAGS "(not set: recompile with -DBENCH_CFLAGS=\\\"...\\\")"
#endif

/* -------------------------------------------------------------------------
   Throughput-oriented regime width

   Eight independent scalar accumulators are used by default. This is large
   enough to break the single-accumulator dependency chain while still keeping
   the kernel structurally simple and register-feasible on x86-64/SSE.
   ------------------------------------------------------------------------- */
#ifndef BENCH_THROUGHPUT_LANES
#define BENCH_THROUGHPUT_LANES 8u
#endif


/* -------------------------------------------------------------------------
   dep_chain iteration count

   This constant defines the default repetition length for the standalone
   dependency-chain regime. It is intentionally separate from the L1/L2/L3
   throughput workload sizes because dep_chain does not consume a workload
   input array.
   ------------------------------------------------------------------------- */


#ifndef BENCH_DEPCHAIN_ITERS
#define BENCH_DEPCHAIN_ITERS 1048576ULL
#endif



/* ------------------ Global volatile sink --------------------------------- */
static volatile float g_sink_f32;



/* -------------------------------------------------------------------------
   Compiler attribute helpers

   These macros separate the timed benchmark-kernel form from the callable
   accuracy/reference form. They are also used to discourage unwanted code-
   generation changes such as reciprocal-math substitution or call overhead in
   timed loops.
   ------------------------------------------------------------------------- */

#if defined(__GNUC__) || defined(__clang__)
#define BENCH_FORCE_INLINE __attribute__((always_inline)) inline
#define BENCH_NOINLINE     __attribute__((noinline))
#define BENCH_NORECIP      __attribute__((optimize("no-reciprocal-math")))
#else
#define BENCH_FORCE_INLINE inline
#define BENCH_NOINLINE
#define BENCH_NORECIP
#endif



/* -------------------------------------------------------------------------
   Baseline kernels

   These kernels measure the loop/control/load structure without the inverse-
   square-root algorithm itself. They are used only for supplementary baseline-
   subtracted reporting. Raw timings remain the primary benchmark results.
   ------------------------------------------------------------------------- */


#define BENCH_DEFINE_DEP_BASELINE_RUNNER(runner_name)                           \
static void __attribute__((noinline)) runner_name(                              \
    uint64_t iteration_count,                                                   \
    const bench_cfg *cfg,                                                       \
    uint64_t *out_ns,                                                           \
    uint64_t *out_tsc_ticks)                                                    \
{                                                                               \
    uint64_t t0_ns = 0, t1_ns = 0, t0_tsc = 0, t1_tsc = 0;                     \
    float x = BENCH_DEPCHAIN_SEED;                                              \
    if (cfg->measure_rdtscp) t0_tsc = bench_get_ordered_tsc_ticks_start();      \
    if (cfg->measure_ns)     t0_ns  = bench_get_current_time_nanoseconds();     \
    for (uint64_t i = 0; i < iteration_count; i++)                              \
        x = BENCH_DEPCHAIN_A * x + BENCH_DEPCHAIN_B;                            \
    if (cfg->measure_ns)     t1_ns  = bench_get_current_time_nanoseconds();     \
    if (cfg->measure_rdtscp) t1_tsc = bench_get_ordered_tsc_ticks_stop();       \
    g_sink_f32 = x;                                                             \
    *out_ns        = cfg->measure_ns     ? (t1_ns  - t0_ns)  : 0;               \
    *out_tsc_ticks = cfg->measure_rdtscp ? (t1_tsc - t0_tsc) : 0;               \
}

#define BENCH_DEFINE_THR_BASELINE_RUNNER(runner_name)                           \
static void __attribute__((noinline,optimize("O3,no-tree-loop-vectorize,no-tree-slp-vectorize"))) \
runner_name(const float *input_array,                                           \
            uint64_t iteration_count,                                           \
            const bench_cfg *cfg,                                               \
            uint64_t *out_ns,                                                   \
            uint64_t *out_tsc_ticks)                                            \
{                                                                               \
    uint64_t t0_ns = 0, t1_ns = 0, t0_tsc = 0, t1_tsc = 0;                     \
    float sink0 = 0.0f, sink1 = 0.0f, sink2 = 0.0f, sink3 = 0.0f;              \
    float sink4 = 0.0f, sink5 = 0.0f, sink6 = 0.0f, sink7 = 0.0f;              \
    uint64_t i = 0;                                                             \
    if (cfg->measure_rdtscp) t0_tsc = bench_get_ordered_tsc_ticks_start();      \
    if (cfg->measure_ns)     t0_ns  = bench_get_current_time_nanoseconds();     \
    for (; i + 7 < iteration_count; i += 8)                                     \
    {                                                                           \
        sink0 += input_array[i + 0];                                            \
        sink1 += input_array[i + 1];                                            \
        sink2 += input_array[i + 2];                                            \
        sink3 += input_array[i + 3];                                            \
        sink4 += input_array[i + 4];                                            \
        sink5 += input_array[i + 5];                                            \
        sink6 += input_array[i + 6];                                            \
        sink7 += input_array[i + 7];                                            \
    }                                                                           \
    for (; i < iteration_count; i++)                                            \
        sink0 += input_array[i];                                                \
    if (cfg->measure_ns)     t1_ns  = bench_get_current_time_nanoseconds();     \
    if (cfg->measure_rdtscp) t1_tsc = bench_get_ordered_tsc_ticks_stop();       \
    g_sink_f32 = sink0 + sink1 + sink2 + sink3 + sink4 + sink5 + sink6 + sink7; \
    *out_ns        = cfg->measure_ns     ? (t1_ns  - t0_ns)  : 0;               \
    *out_tsc_ticks = cfg->measure_rdtscp ? (t1_tsc - t0_tsc) : 0;               \
}



/* -------------------------------------------------------------------------
   Algorithm forms

   Each method is defined twice:
   1. bench_kernel_* : forced-inline form used only inside timed runners
   2. fn_*           : callable form used for the separate accuracy pass

   This prevents function-call overhead from contaminating the timed kernels
   while keeping a stable function pointer for accuracy measurement.
   ------------------------------------------------------------------------- */

static BENCH_FORCE_INLINE float bench_kernel_fisr_quake_nr1(float x)
{
    const float half_x = 0.5f * x;

    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits = 0x5f3759dfu - (bits >> 1);

    float y;
    memcpy(&y, &bits, sizeof(y));

    y = y * (1.5f - half_x * y * y);
    return y;
}

static BENCH_NOINLINE float fn_fisr_quake_nr1(float x)
{
    return bench_kernel_fisr_quake_nr1(x);
}

static BENCH_FORCE_INLINE BENCH_NORECIP float
bench_kernel_cpu_1_over_sqrtf(float x)
{
    return 1.0f / sqrtf(x);
}

static BENCH_NOINLINE BENCH_NORECIP float
fn_cpu_1_over_sqrtf(float x)
{
    return 1.0f / sqrtf(x);
}

static BENCH_FORCE_INLINE float bench_kernel_rsqrtss(float x)
{
#if defined(__x86_64__) || defined(__i386__)
    return _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
#else
    return 1.0f / sqrtf(x);
#endif
}

static BENCH_NOINLINE float fn_rsqrtss(float x)
{
    return bench_kernel_rsqrtss(x);
}

static BENCH_FORCE_INLINE float bench_kernel_rsqrtss_nr1(float x)
{
#if defined(__x86_64__) || defined(__i386__)
    const float half_x = 0.5f * x;
    const float y0     = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
    return y0 * (1.5f - half_x * y0 * y0);
#else
    return 1.0f / sqrtf(x);
#endif
}

static BENCH_NOINLINE float fn_rsqrtss_nr1(float x)
{
    return bench_kernel_rsqrtss_nr1(x);
}

/* -------------------------------------------------------------------------
   Runtime configuration
   ------------------------------------------------------------------------- */

/* -------------------------------------------------------------------------
   Benchmark data model

   bench_cfg describes run-time configuration.
   bench_workload describes one throughput workload class and its input array.
   bench_algorithm binds one named method to its timed runners and accuracy path.
   bench_entry is the fully expanded per-regime execution/reporting unit.
   ------------------------------------------------------------------------- */

typedef struct bench_cfg
{
    uint32_t    repetitions;
    uint32_t    trials;
    uint32_t    prng_seed;
    int         pin_cpu_index;
    bool        measure_ns;
    bool        measure_rdtscp;
    bool        enable_ftz_daz;
    uint32_t    num_runs;
    uint64_t    dep_chain_iterations;
    const char *results_tsv_path;
} bench_cfg;

typedef struct bench_workload
{
    const char *name;
    uint64_t    element_count;
    uint64_t    byte_count;
    float      *input_array;
} bench_workload;

typedef void (*bench_dep_runner_fn)(
    uint64_t,
    const bench_cfg *,
    uint64_t *,
    uint64_t *);

typedef void (*bench_thr_runner_fn)(
    const float *,
    uint64_t,
    const bench_cfg *,
    uint64_t *,
    uint64_t *);

typedef struct bench_algorithm
{
    const char             *name;
    bench_function_float32  accuracy_fn;
    bench_dep_runner_fn     dep_runner;
    bench_thr_runner_fn     throughput_runner;
    bench_accuracy_metrics  accuracy_metrics;
} bench_algorithm;

typedef enum bench_regime_kind
{
    BENCH_REGIME_DEP_CHAIN = 0,
    BENCH_REGIME_THROUGHPUT = 1
} bench_regime_kind;

typedef struct bench_entry
{
    const char                  *algorithm_name;
    const char                  *regime_name;
    bench_regime_kind            regime_kind;
    uint32_t                     independent_lanes;
    bench_dep_runner_fn          dep_runner;
    bench_thr_runner_fn          thr_runner;
    const bench_accuracy_metrics *accuracy_metrics;
} bench_entry;

/* -------------------------------------------------------------------------
   Input pre-generation.  One input array is generated per workload class and reused across all runs.
     Default working-set sizes:
     L1:  4,096 floats     => fits in 16 KiB
     L2: 65,536 floats     => fits in 256 KiB
     L3: 2,097,152 floats  => fits in 8 MiB
   ------------------------------------------------------------------------- */
static float *bench_generate_input_array(uint64_t count, uint32_t seed)
{
    size_t allocation_size =
        bench_checked_count_to_float_bytes_or_abort(count,
                                                    "bench_generate_input_array");

    float   *array = (float *)bench_allocate_memory_or_abort(allocation_size);
    uint32_t state = seed ? seed : 1u;

    const float lo = 1.0e-6f;
    const float hi = 1.0e6f;

    for (uint64_t i = 0; i < count; i++)
    {
        uint32_t r = bench_generate_xorshift32(&state);
        float    u = bench_convert_uint32_to_unit_float(r);
        array[i]   = lo + (hi - lo) * u;
    }
    return array;
}

/* -------------------------------------------------------------------------
   Direct-dispatch timed kernels

   These kernels benchmark algorithm-containing scalar kernels, not isolated
   instruction latency/throughput in the strict instruction-table sense.

   dep_chain regime:
     True scalar recurrence chain. Each iteration depends on the previous
     iteration's result. This is a latency-oriented recurrence kernel.
     It is not pure instruction latency, because each iteration also includes
     the stabilising affine step:
         x = BENCH_DEPCHAIN_A * x + BENCH_DEPCHAIN_B

   throughput regime:
     BENCH_THROUGHPUT_LANES independent scalar accumulators operating over a
     workload-resident input array. This is a throughput-oriented scalar kernel.
     It is not a literal instruction-table reciprocal-throughput test, because
     the measured loop still includes array loads, loop control, and sink
     accumulation.

   The timed comparison therefore reports kernel-level execution cost for the
   four inverse-square-root methods under two kernel organisations.
   ------------------------------------------------------------------------- */
#define BENCH_DEPCHAIN_A 0.25f
#define BENCH_DEPCHAIN_B 0.75f
#define BENCH_DEPCHAIN_SEED 1.2345678f

#define BENCH_DEFINE_DEP_RUNNER_TRUE_CHAIN(runner_name, scalar_fn)              \
static void __attribute__((noinline)) runner_name(                              \
    uint64_t iteration_count,                                                   \
    const bench_cfg *cfg,                                                       \
    uint64_t *out_ns,                                                           \
    uint64_t *out_tsc_ticks)                                                    \
{                                                                               \
    uint64_t t0_ns  = 0, t1_ns  = 0;                                            \
    uint64_t t0_tsc = 0, t1_tsc = 0;                                            \
    float x = BENCH_DEPCHAIN_SEED;                                              \
                                                                                \
    if (cfg->measure_rdtscp) t0_tsc = bench_get_ordered_tsc_ticks_start();      \
    if (cfg->measure_ns)     t0_ns  = bench_get_current_time_nanoseconds();     \
                                                                                \
    for (uint64_t i = 0; i < iteration_count; i++)                              \
    {                                                                           \
        x = scalar_fn(x);                                                       \
        x = BENCH_DEPCHAIN_A * x + BENCH_DEPCHAIN_B;                            \
    }                                                                           \
                                                                                \
    if (cfg->measure_ns)     t1_ns  = bench_get_current_time_nanoseconds();     \
    if (cfg->measure_rdtscp) t1_tsc = bench_get_ordered_tsc_ticks_stop();       \
                                                                                \
    g_sink_f32 = x;                                                             \
                                                                                \
    *out_ns        = cfg->measure_ns     ? (t1_ns  - t0_ns)  : 0;               \
    *out_tsc_ticks = cfg->measure_rdtscp ? (t1_tsc - t0_tsc) : 0;               \
}

#define BENCH_DEFINE_THROUGHPUT_RUNNER(runner_name, scalar_fn)                  \
static void __attribute__((noinline,optimize("O3,no-tree-loop-vectorize,no-tree-slp-vectorize")))             \
runner_name(                                                                    \
    const float *input_array,                                                   \
    uint64_t iteration_count,                                                   \
    const bench_cfg *cfg,                                                       \
    uint64_t *out_ns,                                                           \
    uint64_t *out_tsc_ticks)                                                    \
{                                                                               \
    uint64_t t0_ns  = 0, t1_ns  = 0;                                            \
    uint64_t t0_tsc = 0, t1_tsc = 0;                                            \
    float sink0 = 0.0f, sink1 = 0.0f, sink2 = 0.0f, sink3 = 0.0f;              \
    float sink4 = 0.0f, sink5 = 0.0f, sink6 = 0.0f, sink7 = 0.0f;              \
    uint64_t i = 0;                                                             \
                                                                                \
    if (cfg->measure_rdtscp) t0_tsc = bench_get_ordered_tsc_ticks_start();      \
    if (cfg->measure_ns)     t0_ns  = bench_get_current_time_nanoseconds();     \
                                                                                \
    for (; i + 7 < iteration_count; i += 8)                                     \
    {                                                                           \
        sink0 += scalar_fn(input_array[i + 0]);                                 \
        sink1 += scalar_fn(input_array[i + 1]);                                 \
        sink2 += scalar_fn(input_array[i + 2]);                                 \
        sink3 += scalar_fn(input_array[i + 3]);                                 \
        sink4 += scalar_fn(input_array[i + 4]);                                 \
        sink5 += scalar_fn(input_array[i + 5]);                                 \
        sink6 += scalar_fn(input_array[i + 6]);                                 \
        sink7 += scalar_fn(input_array[i + 7]);                                 \
    }                                                                           \
                                                                                \
    for (; i < iteration_count; i++)                                            \
        sink0 += scalar_fn(input_array[i]);                                     \
                                                                                \
    if (cfg->measure_ns)     t1_ns  = bench_get_current_time_nanoseconds();     \
    if (cfg->measure_rdtscp) t1_tsc = bench_get_ordered_tsc_ticks_stop();       \
                                                                                \
    g_sink_f32 = sink0 + sink1 + sink2 + sink3                                  \
               + sink4 + sink5 + sink6 + sink7;                                 \
                                                                                \
    *out_ns        = cfg->measure_ns     ? (t1_ns  - t0_ns)  : 0;               \
    *out_tsc_ticks = cfg->measure_rdtscp ? (t1_tsc - t0_tsc) : 0;               \
}

BENCH_DEFINE_DEP_RUNNER_TRUE_CHAIN(bench_run_dep_fisr_quake_nr1,
                                   bench_kernel_fisr_quake_nr1)
BENCH_DEFINE_DEP_RUNNER_TRUE_CHAIN(bench_run_dep_cpu_1_over_sqrtf,
                                   bench_kernel_cpu_1_over_sqrtf)
BENCH_DEFINE_DEP_RUNNER_TRUE_CHAIN(bench_run_dep_rsqrtss,
                                   bench_kernel_rsqrtss)
BENCH_DEFINE_DEP_RUNNER_TRUE_CHAIN(bench_run_dep_rsqrtss_nr1,
                                   bench_kernel_rsqrtss_nr1)

BENCH_DEFINE_DEP_BASELINE_RUNNER(bench_run_dep_baseline)
BENCH_DEFINE_THR_BASELINE_RUNNER(bench_run_thr_baseline)

BENCH_DEFINE_THROUGHPUT_RUNNER(bench_run_thr_fisr_quake_nr1,
                               bench_kernel_fisr_quake_nr1)
BENCH_DEFINE_THROUGHPUT_RUNNER(bench_run_thr_cpu_1_over_sqrtf,
                               bench_kernel_cpu_1_over_sqrtf)
BENCH_DEFINE_THROUGHPUT_RUNNER(bench_run_thr_rsqrtss,
                               bench_kernel_rsqrtss)
BENCH_DEFINE_THROUGHPUT_RUNNER(bench_run_thr_rsqrtss_nr1,
                               bench_kernel_rsqrtss_nr1)

/* -------------------------------------------------------------------------
   Shuffle helper
   ------------------------------------------------------------------------- */
static void bench_shuffle_indices(size_t *indices, size_t n, uint32_t seed)
{
    if (!indices || n < 2)
        return;

    uint32_t state = seed ? seed : 1u;

    for (size_t i = n - 1; i > 0; i--)
    {
        uint32_t range     = (uint32_t)(i + 1);
        uint32_t threshold = (uint32_t)(-(int32_t)range) % range;
        uint32_t r;
        do { r = bench_generate_xorshift32(&state); } while (r < threshold);

        size_t j   = (size_t)(r % range);
        size_t tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }
}


/* -------------------------------------------------------------------------
   Baseline-aware result aggregation

   Raw and baseline timing samples are matched by repetition index. Baseline-
   subtracted samples are formed pairwise as max(raw - baseline, 0) to avoid
   unsigned underflow. Raw timings remain the primary results; baseline-
   subtracted values are supplementary interpretation aids.
   ------------------------------------------------------------------------- */


static bench_result
bench_build_result_with_baseline(const uint64_t               *raw_ns_array,
                                 const uint64_t               *raw_tsc_array,
                                 const uint64_t               *baseline_ns_array,
                                 const uint64_t               *baseline_tsc_array,
                                 uint32_t                      total_reps,
                                 const bench_accuracy_metrics *accuracy_metrics)
{
    bench_result r;

    r.nanoseconds_stats =
        bench_compute_statistics_from_uint64_array(raw_ns_array, total_reps);
    r.tsc_ticks_stats =
        bench_compute_statistics_from_uint64_array(raw_tsc_array, total_reps);

    r.baseline_nanoseconds_stats =
        bench_compute_statistics_from_uint64_array(baseline_ns_array, total_reps);
    r.baseline_tsc_ticks_stats =
        bench_compute_statistics_from_uint64_array(baseline_tsc_array, total_reps);

    uint64_t *sub_ns = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));
    uint64_t *sub_tsc = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));

    for (uint32_t i = 0; i < total_reps; i++)
    {
        sub_ns[i]  = (raw_ns_array[i]  >= baseline_ns_array[i])
                   ? (raw_ns_array[i]  - baseline_ns_array[i]) : 0;
        sub_tsc[i] = (raw_tsc_array[i] >= baseline_tsc_array[i])
                   ? (raw_tsc_array[i] - baseline_tsc_array[i]) : 0;
    }

    r.subtracted_nanoseconds_stats =
        bench_compute_statistics_from_uint64_array(sub_ns, total_reps);
    r.subtracted_tsc_ticks_stats =
        bench_compute_statistics_from_uint64_array(sub_tsc, total_reps);

    r.accuracy_metrics = *accuracy_metrics;

    free(sub_ns);
    free(sub_tsc);
    return r;
}

/* -------------------   CLI helpers  ---------------------------------- */

/* -------------------------------------------------------------------------
   Result-path utility

   Creates the parent directory for the output TSV path if it does not already
   exist. Only the directory component of the path is created.
   ------------------------------------------------------------------------- */

static void bench_mkdirs_for_path(const char *path)
{
    const char *slash = strrchr(path, '/');
    if (!slash) return;
    size_t len = (size_t)(slash - path);
    if (len == 0) return;

    char *dir = (char *)bench_allocate_memory_or_abort(len + 1);
    memcpy(dir, path, len);
    dir[len] = '\0';

    for (size_t i = 1; i <= len; i++)
    {
        if (dir[i] == '/' || dir[i] == '\0')
        {
            char saved = dir[i];
            dir[i] = '\0';
            if (mkdir(dir, 0755) != 0 && errno != EEXIST)
                fprintf(stderr, "warn: mkdir('%s') failed: errno=%d\n", dir, errno);
            dir[i] = saved;
        }
    }

    free(dir);
}


/* -------------------------------------------------------------------------
   Reproducibility metadata helpers

   These helpers expose compiler identity, target architecture, and a timestamped
   result-file path so that each benchmark run records its build and output
   context explicitly.
   ------------------------------------------------------------------------- */



static const char *bench_compiler_string(void)
{
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "unknown";
#endif
}

static const char *bench_arch_string(void)
{
#if defined(__x86_64__)
    return "x86_64";
#elif defined(__i386__)
    return "x86";
#else
    return "unknown";
#endif
}

static void bench_build_tsv_path(char *buf, size_t buf_len)
{
    time_t    now = time(NULL);
    struct tm utc;
    gmtime_r(&now, &utc);
    snprintf(buf, buf_len,
             "results/benchmark_%04d-%02d-%02dT%02d-%02d-%02dZ.tsv",
             utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
             utc.tm_hour, utc.tm_min, utc.tm_sec);
}


 /* -------------------------------------------------------------------------
   One throughput workload-class run

   The entry set here is:
      4 algorithms x throughput regime = 4 measured entries per workload per run

   dep_chain is handled separately by bench_execute_dep_chain_run().
   Entry order is randomized at the trial level.
   ------------------------------------------------------------------------- */


static void bench_execute_one_throughput_workload_run(
    uint32_t                    run_index,
    const bench_cfg            *cfg,
    const bench_workload       *workload,
    const bench_algorithm      *algorithms,
    size_t                      n_algorithms,
    FILE                       *tsv,
    double                      tsc_hz,
    const char                 *cpu_model,
    const char                 *microcode,
    const char                 *governor,
    int                         boost,
    const char                 *compiler_version,
    const char                 *arch,
    const char                 *compiler_flags)
{
    const uint64_t iterations_per_rep = workload->element_count;

    bench_entry *entries = (bench_entry *)bench_allocate_memory_or_abort(
        n_algorithms * sizeof(bench_entry));

    if (cfg->pin_cpu_index >= 0)
    {
        int current_cpu = bench_get_current_cpu_index();
        if (current_cpu >= 0 && current_cpu != cfg->pin_cpu_index)
        {
            fprintf(stderr,
                    "WARNING: before run %u workload=%s, current CPU is %d, expected %d\n",
                    run_index, workload->name, current_cpu, cfg->pin_cpu_index);
        }
    }

    size_t entry_count = 0;
    for (size_t a = 0; a < n_algorithms; a++)
    {
        entries[entry_count++] = (bench_entry) {
            algorithms[a].name,
            "throughput",
            BENCH_REGIME_THROUGHPUT,
            BENCH_THROUGHPUT_LANES,
            NULL,
            algorithms[a].throughput_runner,
            &algorithms[a].accuracy_metrics
        };
    }

    uint64_t total_reps_64 = (uint64_t)cfg->trials * (uint64_t)cfg->repetitions;
    if (total_reps_64 > 1000000ULL)
        bench_abort_with_message(
            "run %u workload %s throughput: trials(%u) * repetitions(%u) = %" PRIu64
            " exceeds safety limit of 1 000 000",
            run_index, workload->name, cfg->trials, cfg->repetitions, total_reps_64);

    const uint32_t total_reps = (uint32_t)total_reps_64;

    uint64_t **ns_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint64_t **tsc_ticks_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint64_t **baseline_ns_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint64_t **baseline_tsc_ticks_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint32_t *rep_filled = (uint32_t *)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint32_t));

for (size_t e = 0; e < entry_count; e++)
{
    ns_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));
    tsc_ticks_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));

    baseline_ns_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));
    baseline_tsc_ticks_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));

    rep_filled[e] = 0;
}

    size_t *run_order = (size_t *)bench_allocate_memory_or_abort(
        entry_count * sizeof(size_t));

    bench_cfg warmup_cfg = *cfg;
    warmup_cfg.measure_ns     = false;
    warmup_cfg.measure_rdtscp = false;

    for (uint32_t trial = 0; trial < cfg->trials; trial++)
    {
        for (size_t i = 0; i < entry_count; i++)
            run_order[i] = i;

        bench_shuffle_indices(run_order, entry_count,
                              cfg->prng_seed
                              ^ (uint32_t)(trial * 2654435761u)
                              ^ (uint32_t)(run_index * 1234567891u)
                              ^ (uint32_t)(workload->element_count));

        for (size_t slot = 0; slot < entry_count; slot++)
        {
            const size_t e = run_order[slot];

            {
    uint64_t dummy_ns  = 0;
    uint64_t dummy_tsc = 0;

    bench_run_thr_baseline(workload->input_array,
                           iterations_per_rep,
                           &warmup_cfg,
                           &dummy_ns,
                           &dummy_tsc);

    entries[e].thr_runner(workload->input_array,
                          iterations_per_rep,
                          &warmup_cfg,
                          &dummy_ns,
                          &dummy_tsc);
            }

            for (uint32_t rep = 0; rep < cfg->repetitions; rep++)
            {
                assert(rep_filled[e] < total_reps);

                bench_run_thr_baseline(workload->input_array,
                       iterations_per_rep,
                       cfg,
                       &baseline_ns_all[e][rep_filled[e]],
                       &baseline_tsc_ticks_all[e][rep_filled[e]]);

entries[e].thr_runner(workload->input_array,
                      iterations_per_rep,
                      cfg,
                      &ns_all[e][rep_filled[e]],
                      &tsc_ticks_all[e][rep_filled[e]]);

rep_filled[e]++;
            }
        }
    }

    printf("\n--- Run %u / %u | regime=throughput | workload=%s | floats=%" PRIu64 " | bytes=%" PRIu64 " ---\n",
           run_index, cfg->num_runs,
           workload->name,
           workload->element_count,
           workload->byte_count);

    bench_result *results = (bench_result *)bench_allocate_memory_or_abort(
        entry_count * sizeof(bench_result));

    for (size_t e = 0; e < entry_count; e++)
    {
        results[e] = bench_build_result_with_baseline(
           ns_all[e],
           tsc_ticks_all[e],
           baseline_ns_all[e],
           baseline_tsc_ticks_all[e],
           total_reps,
           entries[e].accuracy_metrics);

        char label[128];
        snprintf(label, sizeof(label), "%s [throughput]",entries[e].algorithm_name);

        bench_print_result_summary(label,
                                   &results[e],
                                   iterations_per_rep,
                                   tsc_hz);

        bench_csv_append(tsv,
                         run_index,
                         workload->name,
                         workload->element_count,
                         workload->byte_count,
                         "throughput",
                         BENCH_THROUGHPUT_LANES,
                         entries[e].algorithm_name,
                         &results[e],
                         iterations_per_rep,
                         tsc_hz,
                         cpu_model,
                         microcode,
                         governor,
                         boost,
                         compiler_version,
                         arch,
                         compiler_flags);
    }

    free(results);

    for (size_t e = 0; e < entry_count; e++)
    {
      free(ns_all[e]);
      free(tsc_ticks_all[e]);
      free(baseline_ns_all[e]);
      free(baseline_tsc_ticks_all[e]);
    }
      
    free(ns_all);
    free(tsc_ticks_all);
    free(baseline_ns_all);
    free(baseline_tsc_ticks_all);
    free(rep_filled);
    free(run_order);
    free(entries);


}


/* -------------------------------------------------------------------------
   One dep_chain run

   The entry set here is:
      4 algorithms x dep_chain regime = 4 measured entries per run

   No workload input array is used here. The iteration count is taken from the
   dedicated dep_chain configuration, and reported workload fields are set to
   "none" / 0 by design.
   ------------------------------------------------------------------------- */

static void bench_execute_dep_chain_run(
    uint32_t                    run_index,
    const bench_cfg            *cfg,
    const bench_algorithm      *algorithms,
    size_t                      n_algorithms,
    FILE                       *tsv,
    double                      tsc_hz,
    const char                 *cpu_model,
    const char                 *microcode,
    const char                 *governor,
    int                         boost,
    const char                 *compiler_version,
    const char                 *arch,
    const char                 *compiler_flags)
{
    const uint64_t iterations_per_rep = cfg->dep_chain_iterations;

    bench_entry *entries = (bench_entry *)bench_allocate_memory_or_abort(
        n_algorithms * sizeof(bench_entry));

    if (cfg->pin_cpu_index >= 0)
    {
        int current_cpu = bench_get_current_cpu_index();
        if (current_cpu >= 0 && current_cpu != cfg->pin_cpu_index)
        {
            fprintf(stderr,
                    "WARNING: before run %u dep_chain, current CPU is %d, expected %d\n",
                    run_index, current_cpu, cfg->pin_cpu_index);
        }
    }

    size_t entry_count = 0;
    for (size_t a = 0; a < n_algorithms; a++)
    {
        entries[entry_count++] = (bench_entry) {
            algorithms[a].name,
            "dep_chain",
            BENCH_REGIME_DEP_CHAIN,
            1u,
            algorithms[a].dep_runner,
            NULL,
            &algorithms[a].accuracy_metrics
        };
    }

    uint64_t total_reps_64 = (uint64_t)cfg->trials * (uint64_t)cfg->repetitions;
    if (total_reps_64 > 1000000ULL)
        bench_abort_with_message(
            "run %u dep_chain: trials(%u) * repetitions(%u) = %" PRIu64
            " exceeds safety limit of 1 000 000",
            run_index, cfg->trials, cfg->repetitions, total_reps_64);

    const uint32_t total_reps = (uint32_t)total_reps_64;

    uint64_t **ns_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint64_t **tsc_ticks_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint64_t **baseline_ns_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint64_t **baseline_tsc_ticks_all = (uint64_t **)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint64_t *));
uint32_t *rep_filled = (uint32_t *)bench_allocate_memory_or_abort(
    entry_count * sizeof(uint32_t));

for (size_t e = 0; e < entry_count; e++)
{
    ns_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));
    tsc_ticks_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));

    baseline_ns_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));
    baseline_tsc_ticks_all[e] = (uint64_t *)bench_allocate_memory_or_abort(
        total_reps * sizeof(uint64_t));

    rep_filled[e] = 0;
}

    size_t *run_order = (size_t *)bench_allocate_memory_or_abort(
        entry_count * sizeof(size_t));

    bench_cfg warmup_cfg = *cfg;
    warmup_cfg.measure_ns     = false;
    warmup_cfg.measure_rdtscp = false;

    for (uint32_t trial = 0; trial < cfg->trials; trial++)
    {
        for (size_t i = 0; i < entry_count; i++)
            run_order[i] = i;

        bench_shuffle_indices(run_order, entry_count,
                              cfg->prng_seed
                              ^ (uint32_t)(trial * 2654435761u)
                              ^ (uint32_t)(run_index * 1234567891u)
                              ^ 0xD3C0A11Fu);

        for (size_t slot = 0; slot < entry_count; slot++)
        {
            const size_t e = run_order[slot];

            {
               uint64_t dummy_ns  = 0;
               uint64_t dummy_tsc = 0;

                bench_run_dep_baseline(iterations_per_rep,
                           &warmup_cfg,
                           &dummy_ns,
                           &dummy_tsc);

               entries[e].dep_runner(iterations_per_rep,
                          &warmup_cfg,
                          &dummy_ns,
                          &dummy_tsc);
            }

            for (uint32_t rep = 0; rep < cfg->repetitions; rep++)
            {
                assert(rep_filled[e] < total_reps);

                bench_run_dep_baseline(iterations_per_rep,
                       cfg,
                       &baseline_ns_all[e][rep_filled[e]],
                       &baseline_tsc_ticks_all[e][rep_filled[e]]);

                entries[e].dep_runner(iterations_per_rep,
                      cfg,
                      &ns_all[e][rep_filled[e]],
                      &tsc_ticks_all[e][rep_filled[e]]);

                rep_filled[e]++;
            }
        }
    }

    printf("\n--- Run %u / %u | regime=dep_chain | scalar_chain_iters=%" PRIu64 " ---\n",
           run_index, cfg->num_runs, iterations_per_rep);

    bench_result *results = (bench_result *)bench_allocate_memory_or_abort(
        entry_count * sizeof(bench_result));

    for (size_t e = 0; e < entry_count; e++)
    {
        results[e] = bench_build_result_with_baseline(
    ns_all[e],
    tsc_ticks_all[e],
    baseline_ns_all[e],
    baseline_tsc_ticks_all[e],
    total_reps,
    entries[e].accuracy_metrics);

        char label[128];
        snprintf(label, sizeof(label), "%s [dep_chain]", entries[e].algorithm_name);

        bench_print_result_summary(label,
                                   &results[e],
                                   iterations_per_rep,
                                   tsc_hz);

        bench_csv_append(tsv,
                         run_index,
                         "none",
                         0u,
                         0u,
                         "dep_chain",
                         1u,
                         entries[e].algorithm_name,
                         &results[e],
                         iterations_per_rep,
                         tsc_hz,
                         cpu_model,
                         microcode,
                         governor,
                         boost,
                         compiler_version,
                         arch,
                         compiler_flags);
    }

    free(results);

    for (size_t e = 0; e < entry_count; e++)
      { 
      free(ns_all[e]);
      free(tsc_ticks_all[e]);
      free(baseline_ns_all[e]);
      free(baseline_tsc_ticks_all[e]);
      }
  free(ns_all);
  free(tsc_ticks_all);
  free(baseline_ns_all);
  free(baseline_tsc_ticks_all);
  free(rep_filled);
  free(run_order);
  free(entries);
}


/* -------------------------------------------------------------------------
   Program entry point - main

   Parses configuration, records machine/compiler metadata, prepares workload
   inputs, precomputes algorithm accuracy, executes the dep_chain and throughput
   benchmark regimes, and writes console and TSV output.
   ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    bench_cfg cfg;
    cfg.repetitions      = 31u;
    cfg.trials           = 7u;
    cfg.prng_seed        = 1u;
    cfg.pin_cpu_index    = 8;
    cfg.measure_ns       = true;
    cfg.measure_rdtscp   = true;
    cfg.enable_ftz_daz   = true;
    cfg.num_runs         = 20u;
    cfg.dep_chain_iterations = BENCH_DEPCHAIN_ITERS;
    cfg.results_tsv_path = NULL;


/* -------------------------------------------------------------------------
   Environment overrides

   Optional environment variables override the built-in defaults. All parsed
   values are validated strictly so that malformed configuration is rejected
   rather than silently coerced.
   ------------------------------------------------------------------------- */

        const char *ev = NULL;

    if ((ev = getenv("BENCH_REPS")))
        cfg.repetitions = bench_parse_u32_strict_or_abort("BENCH_REPS", ev);

    if ((ev = getenv("BENCH_TRIALS")))
        cfg.trials = bench_parse_u32_strict_or_abort("BENCH_TRIALS", ev);

    if ((ev = getenv("BENCH_SEED")))
        cfg.prng_seed = bench_parse_u32_strict_or_abort("BENCH_SEED", ev);

    if ((ev = getenv("BENCH_PIN")))
        cfg.pin_cpu_index = bench_parse_int_strict_or_abort("BENCH_PIN", ev);

    if ((ev = getenv("BENCH_NS")))
        cfg.measure_ns = bench_parse_bool01_strict_or_abort("BENCH_NS", ev);

    if ((ev = getenv("BENCH_RDTSCP")))
        cfg.measure_rdtscp =
            bench_parse_bool01_strict_or_abort("BENCH_RDTSCP", ev); 

    if ((ev = getenv("BENCH_FTZ")))
        cfg.enable_ftz_daz =
            bench_parse_bool01_strict_or_abort("BENCH_FTZ", ev);

    if ((ev = getenv("BENCH_RUNS")))
        cfg.num_runs = bench_parse_u32_strict_or_abort("BENCH_RUNS", ev);
        
    if ((ev = getenv("BENCH_DEPCHAIN_ITERS")))
        cfg.dep_chain_iterations = bench_parse_u64_strict_or_abort("BENCH_DEPCHAIN_ITERS", ev);
        
    if (cfg.pin_cpu_index < -1)
        bench_abort_with_message(
            "BENCH_PIN must be -1 or >= 0, got %d",
            cfg.pin_cpu_index);

#if defined(__linux__)
    if (cfg.pin_cpu_index >= CPU_SETSIZE)
        bench_abort_with_message(
            "BENCH_PIN=%d exceeds CPU_SETSIZE=%d",
            cfg.pin_cpu_index, CPU_SETSIZE);
#endif    

    if (cfg.repetitions == 0)
        bench_abort_with_message("BENCH_REPS must be >= 1");
    if (cfg.trials == 0)
        bench_abort_with_message("BENCH_TRIALS must be >= 1");
    if (cfg.num_runs == 0)
        bench_abort_with_message("BENCH_RUNS must be >= 1");   
    if (cfg.dep_chain_iterations == 0)
    bench_abort_with_message("BENCH_DEPCHAIN_ITERS must be >= 1");
    if (!cfg.measure_ns && !cfg.measure_rdtscp)
        bench_abort_with_message(
            "invalid timing configuration: BENCH_NS=0 and BENCH_RDTSCP=0; "
            "at least one timing source must be enabled");
    {
        uint64_t total_reps_64 = (uint64_t)cfg.trials * (uint64_t)cfg.repetitions;
        if (total_reps_64 > 1000000ULL)
            bench_abort_with_message(
                "trials(%u) * repetitions(%u) = %" PRIu64
                " exceeds safety limit of 1 000 000",
                cfg.trials, cfg.repetitions, total_reps_64);
    }

    bench_workload workloads[] = {
        { "L1",  4096ULL,    4096ULL    * sizeof(float), NULL },
        { "L2",  65536ULL,   65536ULL   * sizeof(float), NULL },
        { "L3",  2097152ULL, 2097152ULL * sizeof(float), NULL },
    };
    const size_t n_workloads = sizeof(workloads) / sizeof(workloads[0]);

        if ((ev = getenv("BENCH_L1_FLOATS")))
    {
        workloads[0].element_count =
            bench_parse_u64_strict_or_abort("BENCH_L1_FLOATS", ev);
        workloads[0].byte_count =
            bench_checked_u64_mul_or_abort(workloads[0].element_count,
                                           (uint64_t)sizeof(float),
                                           "BENCH_L1_FLOATS byte_count");
    }

    if ((ev = getenv("BENCH_L2_FLOATS")))
    {
        workloads[1].element_count =
            bench_parse_u64_strict_or_abort("BENCH_L2_FLOATS", ev);
        workloads[1].byte_count =
            bench_checked_u64_mul_or_abort(workloads[1].element_count,
                                           (uint64_t)sizeof(float),
                                           "BENCH_L2_FLOATS byte_count");
    }

    if ((ev = getenv("BENCH_L3_FLOATS")))
    {
        workloads[2].element_count =
            bench_parse_u64_strict_or_abort("BENCH_L3_FLOATS", ev);
        workloads[2].byte_count =
            bench_checked_u64_mul_or_abort(workloads[2].element_count,
                                           (uint64_t)sizeof(float),
                                           "BENCH_L3_FLOATS byte_count");
    }

    for (size_t w = 0; w < n_workloads; w++)
    {
        if (workloads[w].element_count == 0)
            bench_abort_with_message("workload %s element_count must be >= 1",
                                     workloads[w].name);
    }

    printf("Calibrating invariant TSC frequency (200 ms window)...\n");
    double tsc_hz = bench_read_tsc_frequency_hz();
    printf("TSC frequency: %.3f GHz\n", tsc_hz / 1.0e9);

    char governor_buf[128] = {0};
    int  boost_enabled     = -1;
    int  freq_policy_status =
        bench_read_cpu_freq_policy(governor_buf, sizeof(governor_buf),
                                   &boost_enabled);

    if (freq_policy_status != 0)
        fprintf(stderr,
                "warn: CPU governor/boost metadata are partial or unavailable; "
                "reproducibility metadata will reflect that state.\n");

    printf("CPU governor:  %s\n", governor_buf);
    printf("CPU boost:     %s\n",
           (boost_enabled == 1) ? "enabled (WARNING: may increase variance)" :
           (boost_enabled == 0) ? "disabled (recommended)" :
                                  "unknown (sysfs unavailable)");

    if (strcmp(governor_buf, "performance") != 0)
        fprintf(stderr,
                "WARNING: CPU governor is '%s', not 'performance'.\n"
                "         Run: sudo cpupower frequency-set -g performance\n"
                "         Timing variance will be elevated.\n",
                governor_buf);
    if (boost_enabled == 1)
        fprintf(stderr,
                "WARNING: CPU boost is enabled. TSC frequency != instantaneous core frequency.\n"
                "         Disable with: echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost\n");

    char cpu_model[256] = {0};
    char microcode[64]  = {0};
    bench_read_cpu_info(cpu_model, sizeof(cpu_model),
                        microcode, sizeof(microcode));
    printf("CPU model:     %s\n", cpu_model);
    printf("Microcode:     %s\n", microcode);

    const char *compiler_version = bench_compiler_string();
    const char *arch             = bench_arch_string();
    const char *compiler_flags   = BENCH_CFLAGS;
    printf("Compiler:      %s\n", compiler_version);
    printf("Arch:          %s\n", arch);
    printf("Flags:         %s\n", compiler_flags);

    bench_set_flush_to_zero_and_denormals_are_zero(cfg.enable_ftz_daz);

    if (bench_set_process_to_high_priority() != 0)
        fprintf(stderr, "warn: setpriority(-20) failed (errno=%d: %s)\n",
                errno, strerror(errno));

    if (cfg.pin_cpu_index >= 0)
{
    if (bench_pin_process_to_specific_cpu(cfg.pin_cpu_index) != 0)
    {
        fprintf(stderr, "warn: pin to cpu %d failed (errno=%d: %s)\n",
                cfg.pin_cpu_index, errno, strerror(errno));
    }
    else
    {
        int affinity_ok = bench_is_process_affinity_exact_cpu(cfg.pin_cpu_index);
        int current_cpu = bench_get_current_cpu_index();

        printf("Affinity target CPU: %d\n", cfg.pin_cpu_index);
        printf("Affinity mask check: %s\n",
               (affinity_ok == 1) ? "exact single-CPU mask confirmed" :
               (affinity_ok == 0) ? "mask does not match requested single CPU" :
                                    "unavailable");
        printf("Current CPU after pin: %d\n", current_cpu);

        if (affinity_ok != 1)
            fprintf(stderr,
                    "WARNING: affinity mask is not exactly CPU %d\n",
                    cfg.pin_cpu_index);

        if (current_cpu >= 0 && current_cpu != cfg.pin_cpu_index)
            fprintf(stderr,
                    "WARNING: current CPU is %d, expected %d\n",
                    current_cpu, cfg.pin_cpu_index);
    }
}

    char tsv_path[256];
    bench_build_tsv_path(tsv_path, sizeof(tsv_path));
    cfg.results_tsv_path = tsv_path;

    bench_mkdirs_for_path(cfg.results_tsv_path);

    FILE *tsv = fopen(cfg.results_tsv_path, "a+");
    if (!tsv)
        bench_abort_with_message("failed to open '%s' (errno=%d: %s)",
                                 cfg.results_tsv_path, errno, strerror(errno));

    bench_csv_write_header_if_file_empty(tsv);

    for (size_t w = 0; w < n_workloads; w++)
        workloads[w].input_array =
            bench_generate_input_array(workloads[w].element_count,
                                       cfg.prng_seed ^ (uint32_t)(w * 0x9E3779B9u));

    bench_algorithm algorithms[] = {
        {
            "FISR_Quake_NR1",
            fn_fisr_quake_nr1,
            bench_run_dep_fisr_quake_nr1,
            bench_run_thr_fisr_quake_nr1,
            {
        .rmsd = 0.0,
        .maximum_relative_error = 0.0,
        .maximum_ulp_difference = 0u,
        .sample_count = 0u
    }
        },
        {
            "CPU_1_over_sqrtf",
            fn_cpu_1_over_sqrtf,
            bench_run_dep_cpu_1_over_sqrtf,
            bench_run_thr_cpu_1_over_sqrtf,
            {
        .rmsd = 0.0,
        .maximum_relative_error = 0.0,
        .maximum_ulp_difference = 0u,
        .sample_count = 0u
    }
        },
        {
            "RSQRTSS",
            fn_rsqrtss,
            bench_run_dep_rsqrtss,
            bench_run_thr_rsqrtss,
            {
        .rmsd = 0.0,
        .maximum_relative_error = 0.0,
        .maximum_ulp_difference = 0u,
        .sample_count = 0u
    }
        },
        {
            "RSQRTSS_NR1",
            fn_rsqrtss_nr1,
            bench_run_dep_rsqrtss_nr1,
            bench_run_thr_rsqrtss_nr1,
            {
        .rmsd = 0.0,
        .maximum_relative_error = 0.0,
        .maximum_ulp_difference = 0u,
        .sample_count = 0u
    }
        },
    };
    const size_t n_algorithms = sizeof(algorithms) / sizeof(algorithms[0]);

    /* Accuracy is computed once per algorithm, then reused across all
       workloads and both timing regimes. */
    for (size_t a = 0; a < n_algorithms; a++)
    {
        algorithms[a].accuracy_metrics =
            bench_measure_accuracy_float32(algorithms[a].accuracy_fn,
                                          cfg.prng_seed,
                                          1048576u,
                                          1.0e-6f,
                                          1.0e6f);
    }

    printf("\nconfig: reps=%u trials=%u total_per_entry=%u num_runs=%u "
       "seed=%u pin=%d ns=%d rdtscp=%d ftz=%d throughput_lanes=%u\n",
       cfg.repetitions,
       cfg.trials,
       cfg.trials * cfg.repetitions,
       cfg.num_runs,
       cfg.prng_seed,
       cfg.pin_cpu_index,
       (int)cfg.measure_ns,
       (int)cfg.measure_rdtscp,
       (int)cfg.enable_ftz_daz,
       BENCH_THROUGHPUT_LANES);

    printf("workloads:\n");
    for (size_t w = 0; w < n_workloads; w++)
        printf("  %s: floats=%" PRIu64 " bytes=%" PRIu64 "\n",
               workloads[w].name,
               workloads[w].element_count,
               workloads[w].byte_count);
   printf("regimes:\n");
printf("  dep_chain:   scalar recurrence kernel, measured once per run with %" PRIu64 " iterations; no L1/L2/L3 dataset applies\n",
       cfg.dep_chain_iterations);
printf("  throughput:  scalar array kernel over workload classes L1/L2/L3 with %u independent accumulators\n",
       BENCH_THROUGHPUT_LANES);
printf("notes:\n");
printf("  dep_chain includes the affine stabilisation step x = A*x + B and is therefore not pure instruction latency\n");
printf("  throughput includes loads and loop control and is therefore not a literal instruction-table throughput test\n");
    printf("tsv:    %s\n\n", cfg.results_tsv_path);

    for (uint32_t run = 1; run <= cfg.num_runs; run++)
{
    bench_execute_dep_chain_run(run,
                                &cfg,
                                algorithms,
                                n_algorithms,
                                tsv,
                                tsc_hz,
                                cpu_model,
                                microcode,
                                governor_buf,
                                boost_enabled,
                                compiler_version,
                                arch,
                                compiler_flags);

    for (size_t w = 0; w < n_workloads; w++)
    {
        bench_execute_one_throughput_workload_run(run,
                                                  &cfg,
                                                  &workloads[w],
                                                  algorithms,
                                                  n_algorithms,
                                                  tsv,
                                                  tsc_hz,
                                                  cpu_model,
                                                  microcode,
                                                  governor_buf,
                                                  boost_enabled,
                                                  compiler_version,
                                                  arch,
                                                  compiler_flags);
    }
}

    for (size_t w = 0; w < n_workloads; w++)
        free(workloads[w].input_array);

    fclose(tsv);

    printf("\nAll %u runs complete. dep_chain was measured once per run as a scalar recurrence; throughput was measured across workload classes L1/L2/L3. Results written to: %s\n",
       cfg.num_runs, cfg.results_tsv_path);

    if (!isfinite(g_sink_f32))
        bench_trigger_debug_break();

    return 0;
}

