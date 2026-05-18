#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#define _DEFAULT_SOURCE

/* benchmark.h - benchmarking toolkit for x86_64 Linux / GCC 13 / AMD Zen 3. */

#ifndef BENCHMARK_H_INCLUDED
#define BENCHMARK_H_INCLUDED

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>

#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

/* --------------------------------------------------------------------------
   Branch prediction hints
   -------------------------------------------------------------------------- */
#ifndef BENCH_LIKELY
#define BENCH_LIKELY(x)   __builtin_expect(!!(x), 1)
#define BENCH_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

/* --------------------------------------------------------------------------
   Debug and error handling
   -------------------------------------------------------------------------- */
static inline void bench_trigger_debug_break(void)
{
    raise(SIGABRT);
}

static inline void bench_abort_with_message(const char *format_string, ...)
{
    va_list argument_list;
    va_start(argument_list, format_string);
    vfprintf(stderr, format_string, argument_list);
    va_end(argument_list);
    fputc('\n', stderr);
    exit(1);
}

/* --------------------------------------------------------------------------
   Strict environment-value parsing

   These helpers reject malformed, partial, out-of-range, or semantically invalid
   environment-variable values. They are used so that benchmark configuration
   fails fast instead of silently accepting unintended inputs.
   -------------------------------------------------------------------------- */

static inline uint32_t
bench_parse_u32_strict_or_abort(const char *env_name, const char *text)
{
    if (!env_name || !text || text[0] == '\0')
        bench_abort_with_message("%s: empty value", env_name);

    if (text[0] == '-')
        bench_abort_with_message("%s: negative value not allowed: '%s'",
                                 env_name, text);

    errno = 0;
    char *endptr = NULL;
    unsigned long value = strtoul(text, &endptr, 10);

    if (errno == ERANGE)
        bench_abort_with_message("%s: out-of-range unsigned integer: '%s'",
                                 env_name, text);

    if (endptr == text || *endptr != '\0')
        bench_abort_with_message("%s: invalid unsigned integer: '%s'",
                                 env_name, text);

    if (value > (unsigned long)UINT32_MAX)
        bench_abort_with_message("%s: value exceeds UINT32_MAX: '%s'",
                                 env_name, text);

    return (uint32_t)value;
}


/* --------------------------------------------------------------------------
   Checked size arithmetic

   These helpers prevent silent overflow when converting workload element counts
   into byte counts or allocation sizes.
   -------------------------------------------------------------------------- */

static inline uint64_t
bench_parse_u64_strict_or_abort(const char *env_name, const char *text)
{
    if (!env_name || !text || text[0] == '\0')
        bench_abort_with_message("%s: empty value", env_name);

    if (text[0] == '-')
        bench_abort_with_message("%s: negative value not allowed: '%s'",
                                 env_name, text);

    errno = 0;
    char *endptr = NULL;
    unsigned long long value = strtoull(text, &endptr, 10);

    if (errno == ERANGE)
        bench_abort_with_message("%s: out-of-range unsigned integer: '%s'",
                                 env_name, text);

    if (endptr == text || *endptr != '\0')
        bench_abort_with_message("%s: invalid unsigned integer: '%s'",
                                 env_name, text);

    if (value > (unsigned long long)UINT64_MAX)
        bench_abort_with_message("%s: value exceeds UINT64_MAX: '%s'",
                                 env_name, text);

    return (uint64_t)value;
}

static inline int
bench_parse_int_strict_or_abort(const char *env_name, const char *text)
{
    if (!env_name || !text || text[0] == '\0')
        bench_abort_with_message("%s: empty value", env_name);

    errno = 0;
    char *endptr = NULL;
    long value = strtol(text, &endptr, 10);

    if (errno == ERANGE)
        bench_abort_with_message("%s: out-of-range signed integer: '%s'",
                                 env_name, text);

    if (endptr == text || *endptr != '\0')
        bench_abort_with_message("%s: invalid signed integer: '%s'",
                                 env_name, text);

    if (value < (long)INT_MIN || value > (long)INT_MAX)
        bench_abort_with_message("%s: value outside int range: '%s'",
                                 env_name, text);

    return (int)value;
}

static inline bool
bench_parse_bool01_strict_or_abort(const char *env_name, const char *text)
{
    if (!env_name || !text || text[0] == '\0')
        bench_abort_with_message("%s: empty value", env_name);

    if (strcmp(text, "0") == 0)
        return false;
    if (strcmp(text, "1") == 0)
        return true;

    bench_abort_with_message("%s: expected exactly 0 or 1, got '%s'",
                             env_name, text);
    return false;
}


/* --------------------------------------------------------------------------
   Checked size arithmetic

   These helpers prevent silent overflow when converting workload element counts
   into byte counts or allocation sizes.
   -------------------------------------------------------------------------- */

static inline uint64_t
bench_checked_u64_mul_or_abort(uint64_t a, uint64_t b, const char *context)
{
    if (a != 0 && b > UINT64_MAX / a)
        bench_abort_with_message("%s: uint64_t multiplication overflow "
                                 "(%" PRIu64 " * %" PRIu64 ")",
                                 context ? context : "checked multiply",
                                 a, b);
    return a * b;
}

static inline size_t
bench_checked_count_to_float_bytes_or_abort(uint64_t count, const char *context)
{
    if (count > (uint64_t)(SIZE_MAX / sizeof(float)))
        bench_abort_with_message("%s: allocation size overflow for %" PRIu64
                                 " float elements on this platform",
                                 context ? context : "float allocation",
                                 count);
    return (size_t)count * sizeof(float);
}


/* Allocate zero-initialized memory or terminate immediately on failure. */

static inline void *bench_allocate_memory_or_abort(size_t allocation_size_bytes)
{
    void *p = calloc(1, allocation_size_bytes);
    if (BENCH_UNLIKELY(!p))
        bench_abort_with_message("calloc(%zu) failed", allocation_size_bytes);
    return p;
}

/* --------------------------------------------------------------------------
   High-resolution timing
   -------------------------------------------------------------------------- */
static inline uint64_t bench_get_current_time_nanoseconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0)
        bench_abort_with_message(
            "clock_gettime(CLOCK_MONOTONIC_RAW) failed: errno=%d", errno);
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

/* Raw RDTSCP read. This reports invariant TSC ticks, not true core cycles. */
static inline uint64_t bench_get_rdtscp_tsc_ticks(void)
{
#if defined(__x86_64__) || defined(__i386__)
    unsigned aux = 0;
    return __rdtscp(&aux);
#else
    return 0;
#endif
}

/* Ordered start-side TSC read. */
static inline uint64_t bench_get_ordered_tsc_ticks_start(void)
{
#if defined(__x86_64__) || defined(__i386__)
    _mm_lfence();
    uint64_t t = bench_get_rdtscp_tsc_ticks();
    _mm_lfence();
    return t;
#else
    return 0;
#endif
}

/* Ordered stop-side TSC read. */
static inline uint64_t bench_get_ordered_tsc_ticks_stop(void)
{
#if defined(__x86_64__) || defined(__i386__)
    _mm_lfence();
    return bench_get_rdtscp_tsc_ticks();
#else
    return 0;
#endif
}


/* Estimate invariant-TSC frequency by measuring elapsed TSC ticks over an
   approximately 200 ms CLOCK_MONOTONIC_RAW interval. */

static inline double bench_read_tsc_frequency_hz(void)
{
#if defined(__x86_64__) || defined(__i386__)
    const uint64_t calibration_ns = 200000000ULL;

    uint64_t ns0  = bench_get_current_time_nanoseconds();
    uint64_t tsc0 = bench_get_ordered_tsc_ticks_start();

    uint64_t ns1;
    do { ns1 = bench_get_current_time_nanoseconds(); }
    while ((ns1 - ns0) < calibration_ns);

    uint64_t tsc1 = bench_get_ordered_tsc_ticks_stop();

    double elapsed_ns   = (double)(ns1  - ns0);
    double elapsed_tick = (double)(tsc1 - tsc0);
    return elapsed_tick * 1.0e9 / elapsed_ns;
#else
    return 0.0;
#endif
}

/* --------------------------------------------------------------------------
   CPU governor and boost state query
   -------------------------------------------------------------------------- */
static inline int bench_checked_fgets_length(size_t buffer_len, int *out_len)
{
    if (!out_len || buffer_len == 0 || buffer_len > (size_t)INT_MAX)
        return -1;
    *out_len = (int)buffer_len;
    return 0;
}

static inline int bench_read_cpu_freq_policy(char   *governor_buf,
                                             size_t  governor_buf_len,
                                             int    *boost_enabled_out)
{
    if (!governor_buf || !boost_enabled_out || governor_buf_len == 0)
        return -1;

    governor_buf[0]    = '\0';
    *boost_enabled_out = -1;

    int ok = 0;
    int governor_read_len = 0;

    if (bench_checked_fgets_length(governor_buf_len, &governor_read_len) != 0)
    {
        strncpy(governor_buf, "invalid_buffer", governor_buf_len - 1);
        governor_buf[governor_buf_len - 1] = '\0';
        return -1;
    }

    {
        FILE *f = fopen(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r");
        if (f)
        {
            if (fgets(governor_buf, governor_read_len, f))
            {
                size_t n = strlen(governor_buf);
                if (n > 0 && governor_buf[n - 1] == '\n')
                    governor_buf[n - 1] = '\0';
            }
            else
            {
                strncpy(governor_buf, "unreadable", governor_buf_len - 1);
                governor_buf[governor_buf_len - 1] = '\0';
                ok = -1;
            }
            fclose(f);
        }
        else
        {
            strncpy(governor_buf, "unavailable", governor_buf_len - 1);
            governor_buf[governor_buf_len - 1] = '\0';
            ok = -1;
        }
    }

    {
        FILE *f = fopen("/sys/devices/system/cpu/cpufreq/boost", "r");
        if (f)
        {
            int v = 0;
            if (fscanf(f, "%d", &v) == 1)
                *boost_enabled_out = v;
            else
            {
                *boost_enabled_out = -1;
                ok = -1;
            }
            fclose(f);
        }
        else
        {
            *boost_enabled_out = -1;
            ok = -1;
        }
    }

    return ok;
}

/* --------------------------------------------------------------------------
   CPU model string and microcode revision
   -------------------------------------------------------------------------- */
static inline void bench_read_cpu_info(char   *model_name_buf,
                                       size_t  model_name_len,
                                       char   *microcode_buf,
                                       size_t  microcode_len)
{
    model_name_buf[0] = '\0';
    microcode_buf[0]  = '\0';

    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f)
    {
        strncpy(model_name_buf, "unavailable", model_name_len - 1);
        model_name_buf[model_name_len - 1] = '\0';
        strncpy(microcode_buf, "unavailable", microcode_len - 1);
        microcode_buf[microcode_len - 1] = '\0';
        return;
    }

    char line[512];
    int got_model = 0;
    int got_uc    = 0;

    while ((!got_model || !got_uc) && fgets(line, sizeof(line), f))
    {
        if (!got_model && strncmp(line, "model name", 10) == 0)
        {
            const char *colon = strchr(line, ':');
            if (colon)
            {
                const char *val = colon + 2;
                size_t n = strlen(val);
                if (n > 0 && val[n - 1] == '\n') n--;
                size_t copy = (n < model_name_len - 1) ? n : model_name_len - 1;
                memcpy(model_name_buf, val, copy);
                model_name_buf[copy] = '\0';
                got_model = 1;
            }
        }
        if (!got_uc && strncmp(line, "microcode", 9) == 0)
        {
            const char *colon = strchr(line, ':');
            if (colon)
            {
                const char *val = colon + 2;
                size_t n = strlen(val);
                if (n > 0 && val[n - 1] == '\n') n--;
                size_t copy = (n < microcode_len - 1) ? n : microcode_len - 1;
                memcpy(microcode_buf, val, copy);
                microcode_buf[copy] = '\0';
                got_uc = 1;
            }
        }
    }

    fclose(f);

    if (!got_model)
    {
        strncpy(model_name_buf, "not_found", model_name_len - 1);
        model_name_buf[model_name_len - 1] = '\0';
    }
    if (!got_uc)
    {
        strncpy(microcode_buf, "not_found", microcode_len - 1);
        microcode_buf[microcode_len - 1] = '\0';
    }
}

/* --------------------------------------------------------------------------
   FTZ / DAZ
   -------------------------------------------------------------------------- */
static inline void bench_set_flush_to_zero_and_denormals_are_zero(int enable_flags)
{
#if defined(__SSE__)
    unsigned mxcsr = _mm_getcsr();
    if (enable_flags)
        mxcsr |=  (0x8000u | 0x0040u);
    else
        mxcsr &= ~(0x8000u | 0x0040u);
    _mm_setcsr(mxcsr);
#else
    (void)enable_flags;
#endif
}

/* --------------------------------------------------------------------------
   CPU affinity and process priority

   These helpers attempt to reduce scheduler migration and external interference
   by pinning the benchmark to a chosen logical CPU and requesting higher
   process priority. Failure is tolerated and reported to the caller.
   -------------------------------------------------------------------------- */

static inline int bench_pin_process_to_specific_cpu(int cpu_index)
{
#if defined(__linux__)
    if (cpu_index < 0)
        return 0;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET((unsigned)cpu_index, &mask);
    return (sched_setaffinity(0, sizeof(mask), &mask) != 0) ? -1 : 0;
#else
    (void)cpu_index;
    return -1;
#endif
}

static inline int bench_get_current_cpu_index(void)
{
#if defined(__linux__)
    int cpu = sched_getcpu();
    return (cpu >= 0) ? cpu : -1;
#else
    return -1;
#endif
}

static inline int bench_is_process_affinity_exact_cpu(int cpu_index)
{
#if defined(__linux__)
    if (cpu_index < 0)
        return 0;

    cpu_set_t mask;
    CPU_ZERO(&mask);

    if (sched_getaffinity(0, sizeof(mask), &mask) != 0)
        return -1;

    if (!CPU_ISSET((unsigned)cpu_index, &mask))
        return 0;

    for (int i = 0; i < CPU_SETSIZE; i++)
    {
        if (i == cpu_index)
            continue;
        if (CPU_ISSET((unsigned)i, &mask))
            return 0;
    }

    return 1;
#else
    (void)cpu_index;
    return -1;
#endif
}

static inline int bench_set_process_to_high_priority(void)
{
#if defined(__linux__)
    errno = 0;
    return setpriority(PRIO_PROCESS, 0, -20);
#else
    return -1;
#endif
}

/* --------------------------------------------------------------------------
   Descriptive statistics over repetition totals

   These helpers operate on per-repetition total timing values and produce
   summary statistics used later for per-call reporting. The primary summaries
   are mean, sample standard deviation, minimum, median, and 95th percentile.
   -------------------------------------------------------------------------- */


typedef struct bench_statistics_u64
{
    double mean;
    double stddev_of_rep_totals;
    double minimum;
    double median;
    double percentile95;
    size_t sample_count;
} bench_statistics_u64;

static inline int bench_compare_uint64_values(const void *a_pointer,
                                              const void *b_pointer)
{
    uint64_t va = *(const uint64_t *)a_pointer;
    uint64_t vb = *(const uint64_t *)b_pointer;
    return (va > vb) - (va < vb);
}

static inline bench_statistics_u64
bench_compute_statistics_from_uint64_array(const uint64_t *timing_values,
                                           size_t          value_count)
{
    bench_statistics_u64 stats = {0};

    if (value_count == 0)
        return stats;

    double sum           = 0.0;
    double minimum_value = (double)timing_values[0];

    for (size_t i = 0; i < value_count; i++)
    {
        double v = (double)timing_values[i];
        sum += v;
        if (v < minimum_value) minimum_value = v;
    }

    double mean_value = sum / (double)value_count;

    double variance_sum = 0.0;
    for (size_t i = 0; i < value_count; i++)
    {
        double d = (double)timing_values[i] - mean_value;
        variance_sum += d * d;
    }
    double sample_variance = (value_count > 1)
                           ? variance_sum / (double)(value_count - 1)
                           : 0.0;

    uint64_t *sorted =
        (uint64_t *)bench_allocate_memory_or_abort(value_count * sizeof(uint64_t));
    memcpy(sorted, timing_values, value_count * sizeof(uint64_t));
    qsort(sorted, value_count, sizeof(uint64_t), bench_compare_uint64_values);

    size_t mid = value_count / 2;
    double median_value = (value_count % 2)
                        ? (double)sorted[mid]
                        : 0.5 * ((double)sorted[mid - 1] + (double)sorted[mid]);

    size_t p95_index = (size_t)floor(0.95 * (double)(value_count - 1));
    double p95_value = (double)sorted[p95_index];

    free(sorted);

    stats.mean                 = mean_value;
    stats.stddev_of_rep_totals = sqrt(sample_variance);
    stats.minimum              = minimum_value;
    stats.median               = median_value;
    stats.percentile95         = p95_value;
    stats.sample_count         = value_count;

    return stats;
}



/* --------------------------------------------------------------------------
   Per-call reporting helpers

   These helpers convert statistics over per-repetition total timings into
   per-call quantities for reporting. They are used for mean, standard-error,
   and confidence-interval calculations in console and TSV output.
   -------------------------------------------------------------------------- */

static inline double
bench_calculate_per_call_standard_error(const bench_statistics_u64 *stats,          uint64_t  iterations_per_rep)
{
    if (!stats || stats->sample_count < 2 || iterations_per_rep == 0)
        return 0.0;

    return stats->stddev_of_rep_totals
         / sqrt((double)stats->sample_count)
         / (double)iterations_per_rep;
}
static inline double
bench_calculate_per_call_mean(const bench_statistics_u64 *stats,
                              uint64_t iterations_per_rep)
{
    if (!stats || iterations_per_rep == 0)
        return 0.0;

    return stats->mean / (double)iterations_per_rep;
}

static inline double
bench_calculate_ci95_half_width_from_se(double standard_error)
{
    return 1.96 * standard_error;
}


/* --------------------------------------------------------------------------
   Supplementary comparison helper

   This is an approximate Welch-style screening calculation only. It is not a
   full statistical analysis pipeline and should not be treated as publication-
   grade inferential statistics.
   -------------------------------------------------------------------------- */

static inline double bench_welch_t_test(const uint64_t *a, size_t na,
                                        const uint64_t *b, size_t nb)
{
    if (na < 2 || nb < 2) return 1.0;

    double sum_a = 0.0, sum_b = 0.0;
    for (size_t i = 0; i < na; i++) sum_a += (double)a[i];
    for (size_t i = 0; i < nb; i++) sum_b += (double)b[i];
    double mean_a = sum_a / (double)na;
    double mean_b = sum_b / (double)nb;

    double var_a = 0.0, var_b = 0.0;
    for (size_t i = 0; i < na; i++) { double d = (double)a[i] - mean_a; var_a += d * d; }
    for (size_t i = 0; i < nb; i++) { double d = (double)b[i] - mean_b; var_b += d * d; }
    var_a /= (double)(na - 1);
    var_b /= (double)(nb - 1);

    double se2_a = var_a / (double)na;
    double se2_b = var_b / (double)nb;
    double se    = sqrt(se2_a + se2_b);
    if (se == 0.0) return (mean_a == mean_b) ? 1.0 : 0.0;

    double t = fabs(mean_a - mean_b) / se;

    double denom = (se2_a * se2_a) / (double)(na - 1)
                 + (se2_b * se2_b) / (double)(nb - 1);
    double df    = (denom > 0.0)
                 ? ((se2_a + se2_b) * (se2_a + se2_b) / denom)
                 : 2.0;

    double p_value;
    if (df > 30.0)
    {
        double z   = t;
        double t_  = 1.0 / (1.0 + 0.2316419 * fabs(z));
        double poly = t_ * (0.319381530
                    + t_ * (-0.356563782
                    + t_ * (1.781477937
                    + t_ * (-1.821255978
                    + t_ *  1.330274429))));
        double phi = exp(-0.5 * z * z) / sqrt(2.0 * M_PI);
        double p1  = phi * poly;
        p_value    = 2.0 * p1;
        if (p_value > 1.0) p_value = 1.0;
        if (p_value < 0.0) p_value = 0.0;
    }
    else
    {
        p_value = 1.0;
        (void)df;
    }

    return p_value;
}

/* --------------------------------------------------------------------------
   Accuracy measurement

   Numerical accuracy is measured against a higher-precision oracle based on
   long double and sqrtl. Relative-error metrics use the long-double reference
   directly; the ULP metric compares against a deliberately rounded float
   reference derived from that oracle.
   -------------------------------------------------------------------------- */

typedef struct bench_accuracy_metrics
{
    double   rmsd;
    double   maximum_relative_error;
    uint32_t maximum_ulp_difference;
    uint32_t sample_count;
} bench_accuracy_metrics;


/* Compute float-space ULP distance after monotonic sign-aware bit remapping. */

static inline uint32_t bench_calculate_ulp_difference_float(float value_a,
                                                            float value_b)
{
    union { float f; uint32_t u; } ra = { value_a };
    union { float f; uint32_t u; } rb = { value_b };

    uint32_t oa = ra.u;
    uint32_t ob = rb.u;

    if (oa & 0x80000000u) oa = ~oa + 1u;
    if (ob & 0x80000000u) ob = ~ob + 1u;

    return (oa > ob) ? (oa - ob) : (ob - oa);
}

/* --------------------------------------------------------------------------
   PRNG and input generation utilities
   -------------------------------------------------------------------------- */
typedef float (*bench_function_float32)(float);

static inline uint32_t bench_generate_xorshift32(uint32_t *state_pointer)
{
    uint32_t x = *state_pointer;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state_pointer = x;
    return x;
}

static inline float bench_convert_uint32_to_unit_float(uint32_t random_uint32)
{
    const uint32_t mantissa_bits = (random_uint32 >> 9) | 1u;
    return (float)mantissa_bits * (1.0f / 8388608.0f);
}

static inline bench_accuracy_metrics
bench_measure_accuracy_float32(bench_function_float32 function_under_test,
                               uint32_t               seed,
                               uint32_t               sample_count,
                               float                  minimum_input,
                               float                  maximum_input)
{
    if (minimum_input <= 0.0f)
        bench_abort_with_message(
            "bench_measure_accuracy_float32: minimum_input must be > 0 "
            "(got %g); negative inputs produce NaN for rsqrt",
            (double)minimum_input);

    bench_accuracy_metrics accuracy = {0};
    accuracy.sample_count = sample_count;

    double   squared_relative_error_sum = 0.0;
    double   maximum_relative_error     = 0.0;
    uint32_t maximum_ulp_difference     = 0;

    uint32_t random_state = (seed ^ 0xAC1DCAFEu) ? (seed ^ 0xAC1DCAFEu) : 1u;

    for (uint32_t i = 0; i < sample_count; i++)
    {
        uint32_t rv    = bench_generate_xorshift32(&random_state);
        float    norm  = bench_convert_uint32_to_unit_float(rv);
        float    input = minimum_input + (maximum_input - minimum_input) * norm;

        long double input_ld     = (long double)input;
        long double reference_ld = 1.0L / sqrtl(input_ld);

        float tested = function_under_test(input);
        long double tested_ld = (long double)tested;

        long double rel_diff_ld =
            (tested_ld - reference_ld) / reference_ld;
        squared_relative_error_sum +=
            (double)(rel_diff_ld * rel_diff_ld);

        long double rel_err_ld =
            fabsl(tested_ld / reference_ld - 1.0L);
        if ((double)rel_err_ld > maximum_relative_error)
            maximum_relative_error = (double)rel_err_ld;

        float reference_f = (float)reference_ld;
        uint32_t ulp_diff =
            bench_calculate_ulp_difference_float(tested, reference_f);
        if (ulp_diff > maximum_ulp_difference)
            maximum_ulp_difference = ulp_diff;
    }

    accuracy.rmsd = sqrt(squared_relative_error_sum / (double)sample_count);
    accuracy.maximum_relative_error = maximum_relative_error;
    accuracy.maximum_ulp_difference = maximum_ulp_difference;

    return accuracy;
}


/* --------------------------------------------------------------------------
   Benchmark result structure

   Stores raw timing statistics, matched baseline timing statistics, baseline-
   subtracted timing statistics, and algorithm accuracy metrics for one reported
   benchmark entry.
   -------------------------------------------------------------------------- */


typedef struct bench_result
{
    bench_statistics_u64   nanoseconds_stats;
    bench_statistics_u64   tsc_ticks_stats;

    bench_statistics_u64   baseline_nanoseconds_stats;
    bench_statistics_u64   baseline_tsc_ticks_stats;

    bench_statistics_u64   subtracted_nanoseconds_stats;
    bench_statistics_u64   subtracted_tsc_ticks_stats;

    bench_accuracy_metrics accuracy_metrics;
} bench_result;

/* --------------------------------------------------------------------------
   TSV output utilities

   The TSV records:
   - experiment structure: workload, working-set size, regime, independent lanes
   - raw timing summaries
   - matched-baseline timing summaries
   - baseline-subtracted timing summaries
   - accuracy metrics
   - reproducibility metadata: TSC frequency, CPU identity, governor/boost state,
     compiler version, target architecture, and compiler flags

   For dep_chain rows, workload_name is "none" and working_set_floats/bytes are 0,
   because the dependency-chain kernel does not consume a workload input array.
   L1/L2/L3 workload classes apply only to throughput rows.
   -------------------------------------------------------------------------- */

 
static inline void bench_csv_write_header_if_file_empty(FILE *fp)
{
    if (!fp) return;

    long initial_pos = ftell(fp);
    if (initial_pos < 0) return;
    if (fseek(fp, 0, SEEK_END) != 0) return;

    long end_pos = ftell(fp);
    if (end_pos < 0) { fseek(fp, initial_pos, SEEK_SET); return; }

    if (end_pos == 0)
    {
        fprintf(fp,
"run_index\tworkload\tworking_set_floats\tworking_set_bytes\t"
"regime\tindependent_lanes\tname\t"
"ns_percall_mean\tns_percall_se\t"
"ns_percall_ci95_lo\tns_percall_ci95_hi\t"
"ns_percall_min\tns_percall_median\tns_percall_p95\t"
"tsc_ticks_percall_mean\ttsc_ticks_percall_se\t"
"tsc_ticks_percall_ci95_lo\ttsc_ticks_percall_ci95_hi\t"
"tsc_ticks_percall_min\ttsc_ticks_percall_median\ttsc_ticks_percall_p95\t"
"baseline_ns_percall_mean\tbaseline_tsc_ticks_percall_mean\t"
"subtracted_ns_percall_mean\tsubtracted_tsc_ticks_percall_mean\t"
"acc_rel_rmsd\tacc_max_rel\tacc_max_ulp\tacc_n\t"
"tsc_hz\tcpu_model\tmicrocode\tgovernor\tboost\t"
"compiler_version\tarch\tcompiler_flags\n");
        fflush(fp);
    }

    fseek(fp, initial_pos, SEEK_SET);
}

static inline void bench_csv_append(FILE              *fp,
                                    uint32_t            run_index,
                                    const char         *workload_name,
                                    uint64_t            working_set_floats,
                                    uint64_t            working_set_bytes,
                                    const char         *regime_name,
                                    uint32_t            independent_lanes,
                                    const char         *benchmark_name,
                                    const bench_result *result,
                                    uint64_t            iterations_per_rep,
                                    double              tsc_hz,
                                    const char         *cpu_model,
                                    const char         *microcode,
                                    const char         *governor,
                                    int                 boost,
                                    const char         *compiler_version,
                                    const char         *arch,
                                    const char         *compiler_flags)
{
    if (!fp) return;

    double iters = (double)iterations_per_rep;

    double ns_mean_percall  = bench_calculate_per_call_mean(
                                  &result->nanoseconds_stats,
                                  iterations_per_rep);
    double ns_percall_se    = bench_calculate_per_call_standard_error(
                                  &result->nanoseconds_stats,
                                  iterations_per_rep);
    double ns_ci95_half     = bench_calculate_ci95_half_width_from_se(
                                  ns_percall_se);
    double ns_ci95_lo       = ns_mean_percall - ns_ci95_half;
    double ns_ci95_hi       = ns_mean_percall + ns_ci95_half;

    double tsc_mean_percall = bench_calculate_per_call_mean(
                                  &result->tsc_ticks_stats,
                                  iterations_per_rep);
    double tsc_percall_se   = bench_calculate_per_call_standard_error(
                                  &result->tsc_ticks_stats,
                                  iterations_per_rep);
    double tsc_ci95_half    = bench_calculate_ci95_half_width_from_se(
                                  tsc_percall_se);
    double tsc_ci95_lo      = tsc_mean_percall - tsc_ci95_half;
    double tsc_ci95_hi      = tsc_mean_percall + tsc_ci95_half;
    double baseline_ns_mean_percall =
    result->baseline_nanoseconds_stats.mean / iters; 
    double baseline_tsc_mean_percall =
    result->baseline_tsc_ticks_stats.mean / iters;

    double subtracted_ns_mean_percall =
    result->subtracted_nanoseconds_stats.mean / iters;
    double subtracted_tsc_mean_percall =
    result->subtracted_tsc_ticks_stats.mean / iters;
    
    fprintf(fp,
        "%u\t%s\t%" PRIu64 "\t%" PRIu64 "\t%s\t%u\t%s\t"
        "%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t"
        "%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t"
        "%.6f\t%.6f\t%.6f\t%.6f\t"
        "%.6e\t%.6e\t%u\t%u\t"
        "%.3f\t%s\t%s\t%s\t%d\t%s\t%s\t%s\n",
        run_index,
        workload_name,
        working_set_floats,
        working_set_bytes,
        regime_name,
        independent_lanes,
        benchmark_name,

        ns_mean_percall,
        ns_percall_se,
        ns_ci95_lo,
        ns_ci95_hi,
        result->nanoseconds_stats.minimum      / iters,
        result->nanoseconds_stats.median       / iters,
        result->nanoseconds_stats.percentile95 / iters,

        tsc_mean_percall,
        tsc_percall_se,
        tsc_ci95_lo,
        tsc_ci95_hi,
        result->tsc_ticks_stats.minimum        / iters,
        result->tsc_ticks_stats.median         / iters,
        result->tsc_ticks_stats.percentile95   / iters,

        baseline_ns_mean_percall,
        baseline_tsc_mean_percall,
        subtracted_ns_mean_percall,
        subtracted_tsc_mean_percall,

        result->accuracy_metrics.rmsd,
        result->accuracy_metrics.maximum_relative_error,
        result->accuracy_metrics.maximum_ulp_difference,
        result->accuracy_metrics.sample_count,

        tsc_hz,
        cpu_model,
        microcode,
        governor,
        boost,
        compiler_version,
        arch,
        compiler_flags);

    fflush(fp);
}

static inline void bench_print_result_summary(const char         *label,
                                              const bench_result *result,
                                              uint64_t            iterations_per_rep,
                                              double              tsc_hz)
{
    double iters          = (double)iterations_per_rep;
    double tsc_tick_to_ns = (tsc_hz > 0.0) ? (1.0e9 / tsc_hz) : 0.0;

    double ns_percall_se  =
        bench_calculate_per_call_standard_error(&result->nanoseconds_stats,
                                                iterations_per_rep);
    double tsc_percall_se =
        bench_calculate_per_call_standard_error(&result->tsc_ticks_stats,
                                                iterations_per_rep);

    printf("%-32s raw_ns=%10.3f raw_tsc=%10.3f | "
           "base_ns=%10.3f base_tsc=%10.3f | "
           "sub_ns=%10.3f sub_tsc=%10.3f (~%.3f ns/call at %.3f GHz TSC) | "
           "acc: rel_rmsd=%.3e max_rel=%.3e max_ulp=%u (n=%u)\n",
           label,
           result->nanoseconds_stats.mean / iters,
           result->tsc_ticks_stats.mean / iters,
           result->baseline_nanoseconds_stats.mean / iters,
           result->baseline_tsc_ticks_stats.mean / iters,
           result->subtracted_nanoseconds_stats.mean / iters,
           result->subtracted_tsc_ticks_stats.mean / iters,
           (result->subtracted_tsc_ticks_stats.mean / iters) * tsc_tick_to_ns,
           tsc_hz / 1.0e9,
           result->accuracy_metrics.rmsd,
           result->accuracy_metrics.maximum_relative_error,
           result->accuracy_metrics.maximum_ulp_difference,
           result->accuracy_metrics.sample_count);

    (void)ns_percall_se;
    (void)tsc_percall_se;
}

#endif /* BENCHMARK_H_INCLUDED */
