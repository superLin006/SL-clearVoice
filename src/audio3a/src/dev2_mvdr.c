/* Adapted from Audio3A origin/dev2 f23a6f3, p2p_dut_node.c.
 * Only the eight-channel v14 configuration is exposed here. */
#include "dev2_mvdr.h"
#include "fast_fft.h"
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MIC_CHANNELS 8
#define P2P_SAMPLE_RATE 16000
#define P2P_FRAME_SAMPLES 256
#define DAS_NFFT       512
#define DAS_BINS       257
#define DAS_HOP        P2P_FRAME_SAMPLES
#define DAS_NUM_STEPS  33
#define DAS_K0         16
#define DAS_K_STEP     1
#define DAS_BAND_BINS  100

struct LinearDasBeamformer {
    FastFFT   fft;
    float     win[DAS_NFFT];
    float     in_prev[MAX_MIC_CHANNELS][DAS_HOP];
    float     ola_buf[DAS_HOP];
    float     phys_pos[MAX_MIC_CHANNELS];
    float     steps[DAS_NUM_STEPS];
    float    *steer_re; /* [DAS_NUM_STEPS * DAS_BAND_BINS * MAX_MIC_CHANNELS] */
    float    *steer_im;
    float     cur_step;
    float     last_solved_step;
    float     noise_rms;
    float     noise_psd[DAS_BAND_BINS];
    bool      noise_psd_primed;
    int       speech_hangover;
    uint32_t  frame_count;
    uint32_t  cov_updates;
    bool      weights_valid;
    float     gamma_coh[DAS_BINS][MAX_MIC_CHANNELS][MAX_MIC_CHANNELS];
    float     rnn_re[DAS_BINS][MAX_MIC_CHANNELS][MAX_MIC_CHANNELS];
    float     rnn_im[DAS_BINS][MAX_MIC_CHANNELS][MAX_MIC_CHANNELS];
    float     w_re[DAS_BINS][MAX_MIC_CHANNELS];
    float     w_im[DAS_BINS][MAX_MIC_CHANNELS];
};

static int linear_das_init(LinearDasBeamformer *das, int num_mics) {
    memset(das, 0, sizeof(*das));
    if (FastFFT_Init(&das->fft, DAS_NFFT) != 0) return -1;

    static const float kPhysPos8[8] = {
        -2.5f, -3.5f, -0.5f, -1.5f, 1.5f, 0.5f, 3.5f, 2.5f
    };
    const float two_pi = 6.28318530717958647692f;
    for (int i = 0; i < DAS_NFFT; ++i) {
        float hann = 0.5f * (1.0f - cosf(two_pi * (float)i / (float)DAS_NFFT));
        das->win[i] = sqrtf(fmaxf(0.0f, hann));
    }
    for (int m = 0; m < num_mics && m < MAX_MIC_CHANNELS; ++m) {
        das->phys_pos[m] = (num_mics == 8) ? kPhysPos8[m] : ((float)m - 0.5f * (float)(num_mics - 1));
    }

    size_t tbl_elems = (size_t)DAS_NUM_STEPS * DAS_BAND_BINS * MAX_MIC_CHANNELS;
    das->steer_re = (float *)calloc(tbl_elems, sizeof(float));
    das->steer_im = (float *)calloc(tbl_elems, sizeof(float));
    if (!das->steer_re || !das->steer_im) {
        free(das->steer_re);
        free(das->steer_im);
        das->steer_re = das->steer_im = NULL;
        return -1;
    }

    for (int g = 0; g < DAS_NUM_STEPS; ++g) {
        float st = -1.60f + 0.10f * (float)g;
        das->steps[g] = st;
        for (int b = 0; b < DAS_BAND_BINS; ++b) {
            int k = DAS_K0 + DAS_K_STEP * b;
            float omega = two_pi * (float)k / (float)DAS_NFFT;
            for (int m = 0; m < num_mics && m < MAX_MIC_CHANNELS; ++m) {
                float phi = omega * (-st * das->phys_pos[m]);
                size_t idx = ((size_t)g * DAS_BAND_BINS + (size_t)b) * MAX_MIC_CHANNELS + (size_t)m;
                das->steer_re[idx] = cosf(phi);
                das->steer_im[idx] = sinf(phi);
            }
        }
    }
    das->cur_step = 0.0f;
    das->last_solved_step = 999.0f;
    das->noise_rms = 0.005f;

    /* Precompute spherical diffuse coherence matrix Gamma_{ab}(k) = sinc(2*f_k*d_{ab}/c) */
    const float pitch_m = 0.035f;
    const float c_snd = 343.0f;
    const float pi_f = 3.14159265358979323846f;
    for (int k = 0; k < DAS_BINS; ++k) {
        float freq_hz = (float)k * (float)P2P_SAMPLE_RATE / (float)DAS_NFFT;
        for (int a = 0; a < num_mics && a < MAX_MIC_CHANNELS; ++a) {
            for (int b = 0; b < num_mics && b < MAX_MIC_CHANNELS; ++b) {
                float g = 1.0f;
                if (a != b && freq_hz > 1e-3f) {
                    float d_ab = fabsf(das->phys_pos[a] - das->phys_pos[b]) * pitch_m;
                    float arg = 2.0f * pi_f * freq_hz * d_ab / c_snd;
                    g = (arg > 1e-5f) ? (sinf(arg) / arg) : 1.0f;
                }
                das->gamma_coh[k][a][b] = g;
                das->rnn_re[k][a][b] = 1e-5f * g;
                das->rnn_im[k][a][b] = 0.0f;
            }
        }
    }

    return 0;
}

LinearDasBeamformer *Dev2MVDR_Create(void) {
    LinearDasBeamformer *das = malloc(sizeof(*das));
    if (das && linear_das_init(das, MAX_MIC_CHANNELS) != 0) {
        free(das);
        return NULL;
    }
    return das;
}

void Dev2MVDR_Destroy(LinearDasBeamformer *das) {
    if (!das) return;
    free(das->steer_re);
    free(das->steer_im);
    free(das);
}

static void mvdr_solve_weights(LinearDasBeamformer *das, const int *idx, int n_fuse) {
    const double two_pi = 6.28318530717958647692;
    const double inv_m = 1.0 / (double)n_fuse;
    const double wmax2 = 2.2 * inv_m; /* Cox white-noise gain cap: ||w||^2 <= 2.2 / M */

    for (int k = 0; k < DAS_BINS; ++k) {
        double freq_hz = (double)k * (double)P2P_SAMPLE_RATE / (double)DAS_NFFT;
        double dl = (freq_hz >= 400.0)
                        ? 0.10
                        : (0.10 + 0.25 * (1.0 - freq_hz / 400.0) * (1.0 - freq_hz / 400.0));

        double d_re[MAX_MIC_CHANNELS];
        double d_im[MAX_MIC_CHANNELS];
        double R_re[MAX_MIC_CHANNELS][MAX_MIC_CHANNELS];
        double R_im[MAX_MIC_CHANNELS][MAX_MIC_CHANNELS];

        double tr = 0.0;
        for (int a = 0; a < n_fuse; ++a) {
            int ma = idx[a];
            double theta = (two_pi * (double)k / (double)DAS_NFFT) *
                           (double)das->cur_step * (double)das->phys_pos[ma];
            d_re[a] = cos(theta);
            d_im[a] = sin(theta);
            tr += (double)das->rnn_re[k][ma][ma];
        }
        tr = tr * inv_m + 1e-10;

        for (int a = 0; a < n_fuse; ++a) {
            int ma = idx[a];
            for (int b = 0; b < n_fuse; ++b) {
                int mb = idx[b];
                if (das->cov_updates >= 5) {
                    double r_re = 0.65 * (double)das->rnn_re[k][ma][mb] +
                                  (0.35 * tr) * (double)das->gamma_coh[k][ma][mb];
                    double r_im = (a == b) ? 0.0 : (0.65 * (double)das->rnn_im[k][ma][mb]);
                    if (a == b) r_re += dl * tr;
                    R_re[a][b] = r_re;
                    R_im[a][b] = r_im;
                } else {
                    R_re[a][b] = (double)das->gamma_coh[k][ma][mb] + ((a == b) ? dl : 0.0);
                    R_im[a][b] = 0.0;
                }
            }
        }

        double L_re[MAX_MIC_CHANNELS][MAX_MIC_CHANNELS] = {{0}};
        double L_im[MAX_MIC_CHANNELS][MAX_MIC_CHANNELS] = {{0}};
        bool chol_ok = true;
        for (int i = 0; i < n_fuse; ++i) {
            double s = R_re[i][i];
            for (int j = 0; j < i; ++j) {
                s -= (L_re[i][j] * L_re[i][j] + L_im[i][j] * L_im[i][j]);
            }
            if (!(s > 1e-18)) {
                chol_ok = false;
                break;
            }
            double lii = sqrt(s);
            L_re[i][i] = lii;
            L_im[i][i] = 0.0;
            for (int r = i + 1; r < n_fuse; ++r) {
                double sr = R_re[r][i];
                double si = R_im[r][i];
                for (int j = 0; j < i; ++j) {
                    sr -= (L_re[r][j] * L_re[i][j] + L_im[r][j] * L_im[i][j]);
                    si -= (L_im[r][j] * L_re[i][j] - L_re[r][j] * L_im[i][j]);
                }
                L_re[r][i] = sr / lii;
                L_im[r][i] = si / lii;
            }
        }

        double w_re[MAX_MIC_CHANNELS] = {0};
        double w_im[MAX_MIC_CHANNELS] = {0};
        bool solved = false;
        if (chol_ok) {
            double y_re[MAX_MIC_CHANNELS];
            double y_im[MAX_MIC_CHANNELS];
            for (int i = 0; i < n_fuse; ++i) {
                double sr = d_re[i];
                double si = d_im[i];
                for (int j = 0; j < i; ++j) {
                    sr -= (L_re[i][j] * y_re[j] - L_im[i][j] * y_im[j]);
                    si -= (L_re[i][j] * y_im[j] + L_im[i][j] * y_re[j]);
                }
                y_re[i] = sr / L_re[i][i];
                y_im[i] = si / L_re[i][i];
            }
            double u_re[MAX_MIC_CHANNELS];
            double u_im[MAX_MIC_CHANNELS];
            for (int i = n_fuse - 1; i >= 0; --i) {
                double sr = y_re[i];
                double si = y_im[i];
                for (int j = i + 1; j < n_fuse; ++j) {
                    sr -= (L_re[j][i] * u_re[j] + L_im[j][i] * u_im[j]);
                    si -= (L_re[j][i] * u_im[j] - L_im[j][i] * u_re[j]);
                }
                u_re[i] = sr / L_re[i][i];
                u_im[i] = si / L_re[i][i];
            }
            double denom = 0.0;
            for (int a = 0; a < n_fuse; ++a) {
                denom += d_re[a] * u_re[a] + d_im[a] * u_im[a];
            }
            if (denom > 1e-15) {
                double wnorm2 = 0.0;
                for (int a = 0; a < n_fuse; ++a) {
                    w_re[a] = u_re[a] / denom;
                    w_im[a] = u_im[a] / denom;
                    wnorm2 += w_re[a] * w_re[a] + w_im[a] * w_im[a];
                }
                if (wnorm2 > wmax2 && wnorm2 > inv_m + 1e-12) {
                    double beta = sqrt((wmax2 - inv_m) / (wnorm2 - inv_m));
                    for (int a = 0; a < n_fuse; ++a) {
                        w_re[a] = beta * w_re[a] + (1.0 - beta) * (d_re[a] * inv_m);
                        w_im[a] = beta * w_im[a] + (1.0 - beta) * (d_im[a] * inv_m);
                    }
                }
                solved = true;
            }
        }
        if (!solved) {
            for (int a = 0; a < n_fuse; ++a) {
                w_re[a] = d_re[a] * inv_m;
                w_im[a] = d_im[a] * inv_m;
            }
        }
        for (int a = 0; a < n_fuse; ++a) {
            das->w_re[k][a] = (float)w_re[a];
            das->w_im[k][a] = (float)w_im[a];
        }
    }
    das->weights_valid = true;
    das->last_solved_step = das->cur_step;
}

void Dev2MVDR_Process(LinearDasBeamformer *das, const int16_t *const arr_ptrs[8],
                      int16_t out_mono[256]) {
    const int idx[MAX_MIC_CHANNELS] = {0,1,2,3,4,5,6,7};
    const int n_fuse = MAX_MIC_CHANNELS;
    Complex32 X[MAX_MIC_CHANNELS][DAS_BINS];
    float blk[DAS_NFFT];
    for (int c = 0; c < n_fuse; ++c) {
        int m = idx[c];
        for (int i = 0; i < DAS_HOP; ++i) {
            blk[i] = das->in_prev[m][i] * das->win[i];
            float cur = (float)arr_ptrs[m][i] / 32768.0f;
            das->in_prev[m][i] = cur;
            blk[DAS_HOP + i] = cur * das->win[DAS_HOP + i];
        }
        FastFFT_RealForward(&das->fft, blk, X[c]);
    }

    double sum_sq = 0.0;
    for (int c = 0; c < n_fuse; ++c) {
        int m = idx[c];
        for (int i = 0; i < DAS_HOP; ++i) {
            float s = (float)arr_ptrs[m][i] / 32768.0f;
            sum_sq += (double)s * (double)s;
        }
    }
    float hop_rms = (float)sqrt(sum_sq / (double)(DAS_HOP * n_fuse));
    if (das->frame_count <= 1) {
        das->noise_rms = hop_rms;
    } else if (hop_rms < das->noise_rms) {
        das->noise_rms = 0.94f * das->noise_rms + 0.06f * hop_rms;
    } else {
        das->noise_rms = 0.9985f * das->noise_rms + 0.0015f * hop_rms;
    }

    /* Excess-SNR weighted 1D SRP-PHAT with normalized active-bin DOA & strict silence gating */
    float snr_w[DAS_BAND_BINS];
    int active_doa = 0;
    int active_sil = 0;
    float ex_sum = 0.0f;
    for (int b = 0; b < DAS_BAND_BINS; ++b) {
        int k = DAS_K0 + DAS_K_STEP * b;
        float pb = 0.0f;
        for (int c = 0; c < n_fuse; ++c) {
            float xr = X[c][k].r;
            float xi = X[c][k].i;
            pb += xr * xr + xi * xi;
        }
        pb /= (float)n_fuse;
        if (das->frame_count <= 1 || !das->noise_psd_primed) {
            das->noise_psd[b] = pb;
        } else if (pb < das->noise_psd[b]) {
            das->noise_psd[b] = 0.90f * das->noise_psd[b] + 0.10f * pb;
        } else {
            das->noise_psd[b] = 0.997f * das->noise_psd[b] + 0.003f * pb;
        }
        float ratio = pb / (das->noise_psd[b] + 1e-12f);
        if (ratio > 2.8f) active_doa++;
        if (ratio > 5.0f) active_sil++;
        float ex = ratio - 1.5f;
        if (ex < 0.0f) ex = 0.0f;
        if (ex > 12.0f) ex = 12.0f;
        ex_sum += ex;
        float sw = ratio - 1.6f;
        if (sw < 0.0f) sw = 0.0f;
        if (sw > 10.0f) sw = 10.0f;
        snr_w[b] = sw;
    }
    das->noise_psd_primed = true;
    float mean_ex = ex_sum / (float)DAS_BAND_BINS;

    bool doa_gate = (active_doa >= 16 && mean_ex > 0.35f && hop_rms > das->noise_rms * 1.32f);
    if (doa_gate) {
        Complex32 U[DAS_BAND_BINS][MAX_MIC_CHANNELS];
        for (int b = 0; b < DAS_BAND_BINS; ++b) {
            if (snr_w[b] <= 0.0f) continue;
            int k = DAS_K0 + DAS_K_STEP * b;
            for (int c = 0; c < n_fuse; ++c) {
                float re = X[c][k].r;
                float im = X[c][k].i;
                float mag = sqrtf(re * re + im * im) + 1e-7f;
                U[b][c].r = re / mag;
                U[b][c].i = im / mag;
            }
        }

        float scores[DAS_NUM_STEPS];
        float score_sum = 0.0f;
        int g_best = 0;
        for (int g = 0; g < DAS_NUM_STEPS; ++g) {
            float sc = 0.0f;
            for (int b = 0; b < DAS_BAND_BINS; ++b) {
                if (snr_w[b] <= 0.0f) continue;
                float sr = 0.0f, si = 0.0f;
                size_t base = ((size_t)g * DAS_BAND_BINS + (size_t)b) * MAX_MIC_CHANNELS;
                for (int c = 0; c < n_fuse; ++c) {
                    int m = idx[c];
                    float cr = das->steer_re[base + (size_t)m];
                    float ci = das->steer_im[base + (size_t)m];
                    float ur = U[b][c].r;
                    float ui = U[b][c].i;
                    sr += ur * cr - ui * ci;
                    si += ur * ci + ui * cr;
                }
                sc += snr_w[b] * (sr * sr + si * si);
            }
            scores[g] = sc;
            score_sum += sc;
            if (sc > scores[g_best]) g_best = g;
        }

        float avg_score = score_sum / (float)DAS_NUM_STEPS;
        if (scores[g_best] > 1.48f * (avg_score + 1e-9f)) {
            float step_est = das->steps[g_best];
            if (g_best > 0 && g_best < DAS_NUM_STEPS - 1) {
                float y0 = scores[g_best - 1];
                float y1 = scores[g_best];
                float y2 = scores[g_best + 1];
                float denom = y0 - 2.0f * y1 + y2;
                if (denom < -1e-6f) {
                    float delta = 0.5f * (y0 - y2) / denom;
                    if (delta < -0.5f) delta = -0.5f;
                    if (delta > 0.5f) delta = 0.5f;
                    step_est += delta * 0.10f;
                }
            }
            if (step_est < -1.65f) step_est = -1.65f;
            if (step_est > 1.65f) step_est = 1.65f;
            das->cur_step = 0.85f * das->cur_step + 0.15f * step_est;
        }
        das->speech_hangover = 25;
    } else if (active_sil >= 6 || hop_rms > das->noise_rms * 1.28f) {
        if (das->speech_hangover < 10) das->speech_hangover = 10;
        else das->speech_hangover--;
    } else if (das->speech_hangover > 0) {
        das->speech_hangover--;
    }

    if (das->frame_count >= 2 && das->speech_hangover == 0) {
        float beta_cov = (das->cov_updates < 20) ? 0.85f : 0.98f;
        float one_m = 1.0f - beta_cov;
        for (int k = 0; k < DAS_BINS; ++k) {
            for (int a = 0; a < n_fuse; ++a) {
                int ma = idx[a];
                float xar = X[a][k].r;
                float xai = X[a][k].i;
                for (int b = 0; b <= a; ++b) {
                    int mb = idx[b];
                    float xbr = X[b][k].r;
                    float xbi = X[b][k].i;
                    float out_re = xar * xbr + xai * xbi;
                    float out_im = (a == b) ? 0.0f : (xai * xbr - xar * xbi);
                    float nr = beta_cov * das->rnn_re[k][ma][mb] + one_m * out_re;
                    float ni = (a == b) ? 0.0f : (beta_cov * das->rnn_im[k][ma][mb] + one_m * out_im);
                    das->rnn_re[k][ma][mb] = nr;
                    das->rnn_im[k][ma][mb] = ni;
                    if (ma != mb) {
                        das->rnn_re[k][mb][ma] = nr;
                        das->rnn_im[k][mb][ma] = -ni;
                    }
                }
            }
        }
        das->cov_updates++;
    }

    Complex32 X_sum[DAS_BINS];
    memset(X_sum, 0, sizeof(X_sum));
    if (!das->weights_valid || (das->frame_count % 8 == 0) ||
        fabsf(das->cur_step - das->last_solved_step) > 0.05f) {
        mvdr_solve_weights(das, idx, n_fuse);
    }
    for (int c = 0; c < n_fuse; ++c) {
        for (int k = 0; k < DAS_BINS; ++k) {
            float wr = das->w_re[k][c];
            float wi = das->w_im[k][c];
            float xr = X[c][k].r;
            float xi = X[c][k].i;
            /* Y(k) = w^H X(k) */
            X_sum[k].r += wr * xr + wi * xi;
            X_sum[k].i += wr * xi - wi * xr;
        }
    }
    das->frame_count++;

    float syn[DAS_NFFT];
    FastFFT_RealInverse(&das->fft, X_sum, syn);
    for (int i = 0; i < DAS_HOP; ++i) {
        float y = das->ola_buf[i] + syn[i] * das->win[i];
        das->ola_buf[i] = syn[DAS_HOP + i] * das->win[DAS_HOP + i];
        float scaled = y * 32767.0f;
        if (scaled > 32767.0f) scaled = 32767.0f;
        else if (scaled < -32768.0f) scaled = -32768.0f;
        out_mono[i] = (int16_t)scaled;
    }
}
