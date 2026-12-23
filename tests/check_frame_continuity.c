/* Boundary tests with a constant signal on both sides of the frame seam. */
#include "adaptive_agc.h"
#include "transient_crossover.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

enum { N = DEFAULT_FRAME_SIZE };

static void fill(float *frame, float x) {
    for (int i = 0; i < N; ++i) frame[i] = x;
}

static void check_agc(void) {
    AGCConfig cfg;
    AdaptiveAGC_GetDefaultConfig(&cfg);
    cfg.enable_eq = false;
    AdaptiveAGC agc;
    AdaptiveAGC_Init(&agc, &cfg, 16000);
    float x[N], y[N];
    fill(x, 0.01f);
    for (int i = 0; i < 60; ++i) AdaptiveAGC_ProcessFloat(&agc, x, y, N);

    /* A single peak clamps the ramp endpoint below the sustained gain. */
    x[100] = 0.50f;
    AdaptiveAGC_ProcessFloat(&agc, x, y, N);
    assert(y[100] <= 0.651f && y[100] >= 0.649f);
    float last = y[N - 1];
    assert(AdaptiveAGC_GetCurrentGain(&agc) * x[0] > 2 * last);
    x[100] = x[0];
    AdaptiveAGC_ProcessFloat(&agc, x, y, N);
    assert(fabsf(y[0] - last) < 1e-6f);
    assert(y[N - 1] > y[0]);

    /* Fix the controller at unity to isolate the expander. */
    cfg.min_gain_db = cfg.max_gain_db = 0;
    cfg.expand_range_db = cfg.expand_max_cut_db = 18.0f;
    cfg.expand_ratio = 1.0f;
    AdaptiveAGC_Init(&agc, &cfg, 16000);
    fill(x, 0.1f);
    x[N - 1] = 0.01f;
    AdaptiveAGC_ProcessFloat(&agc, x, y, N);
    last = y[N - 1];
    fill(x, 0.01f);
    AdaptiveAGC_ProcessFloat(&agc, x, x, N);
    assert(fabsf(x[0] - last) < 1e-6f && x[N - 1] < last);
    AdaptiveAGC_Reset(&agc);
    AdaptiveAGC_ProcessFloat(&agc, x, y, 1);
    assert(isfinite(y[0]) && fabsf(y[0] - x[0]) < 1e-6f);
}

static void check_smooth_agc(void) {
    AdaptiveAGC agc;
    AGCConfig cfg;
    AdaptiveAGC_GetDefaultConfig(&cfg);
    cfg.smooth_mode = true;
    cfg.enable_eq = false;
    cfg.silence_standby_gain = 3.125f;
    cfg.comp_ratio = 2.5f;
    cfg.comp_upward_boost_db = 1.5f;
    AdaptiveAGC_Init(&agc, &cfg, 16000);
    float x[N], y[N];
    fill(x, 0.04f);
    float last = x[0] * cfg.silence_standby_gain;
    for (int f = 0; f < 90; ++f) {
        /* Hold the seam constant across acquisition, clamp and release. */
        x[100] = (f == 25) ? 0.8f : 0.04f;
        AdaptiveAGC_ProcessFloat(&agc, x, y, N);
        assert(fabsf(y[0] - last) < 1e-6f);
        last = y[N - 1];
    }
    assert(agc.smooth_onset_frames >= 20);
    AdaptiveAGC_SetVAD(&agc, 0);
    for (int f = 0; f < 60; ++f) AdaptiveAGC_ProcessFloat(&agc, x, y, N);
    assert(agc.smooth_onset_frames == 0);
}

static void check_crossover(void) {
    TransientCrossover tc;
    TransientCrossover_Init(&tc, 16000, 2200, 5.45f, 0.18f);
    float x[N];
    fill(x, 0.10f);
    assert(!TransientCrossover_ProcessFloat(&tc, x, N));
    float last = x[N - 1];
    fill(x, 0.10f);
    x[128] = 0.9f;
    assert(TransientCrossover_ProcessFloat(&tc, x, N));
    assert(fabsf(x[0] - last) < 0.001f);
    assert(fabsf(x[128]) <= tc.tanh_limit);

    /* Release crosses the old hard bypass threshold inside a frame. */
    last = x[N - 1];
    for (int f = 0; f < tc.hold_duration + 3; ++f) {
        fill(x, 0.10f);
        assert(!TransientCrossover_ProcessFloat(&tc, x, N));
        for (int i = 0; i < N; ++i) {
            assert(fabsf(x[i] - last) < 0.001f);
            last = x[i];
        }
    }
    assert(fabsf(last - 0.1f) < 1e-6f);
    TransientCrossover_Reset(&tc);
    fill(x, 0.0f);
    x[0] = 0.9f;
    assert(TransientCrossover_ProcessFloat(&tc, x, N));
    assert(fabsf(x[0]) <= tc.tanh_limit + 1e-6f);
}

int main(void) {
    check_agc();
    check_smooth_agc();
    check_crossover();
    puts("PASS: peak clamp, expander, limiter attack and release");
    return 0;
}
