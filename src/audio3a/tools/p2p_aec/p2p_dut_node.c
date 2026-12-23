#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <time.h>
#include <math.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include "p2p_protocol.h"
#include "linear_aec.h"
#include "spatial_dereverb.h"
#include "online_wpe.h"
#include "dev2_mvdr.h"
#include "neural_res_ans.h"
#ifdef AUDIO3A_OPTIONAL_DENOISERS
#include "dfnet3_ans.h"
#endif
#include "dpdfnet_ans.h"
#include "adaptive_agc.h"
#include "transient_crossover.h"
#include "wav_file.h"
#include "webrtc_vad/webrtc_vad.h"
#ifdef AUDIO3A_OPTIONAL_DENOISERS
#include "sherpa-onnx/c-api/c-api.h"
#endif

static atomic_bool g_running = true;
static uint32_t g_last_far_timestamp_ms;
static pthread_mutex_t g_peer_lock = PTHREAD_MUTEX_INITIALIZER;

static void sig_handler(int sig) {
    (void)sig;
    g_running = false;
}

/* Minimal WAV Header Writer */
static void write_wav_header(FILE *fp, uint32_t total_samples, uint32_t sample_rate, uint16_t channels) {
    uint32_t data_bytes = total_samples * channels * sizeof(int16_t);
    uint32_t riff_bytes = 36 + data_bytes;
    uint32_t byte_rate = sample_rate * channels * sizeof(int16_t);
    uint16_t block_align = channels * sizeof(int16_t);
    uint16_t bits_per_sample = 16;
    uint16_t audio_format = 1;

    fseek(fp, 0, SEEK_SET);
    fwrite("RIFF", 1, 4, fp);
    fwrite(&riff_bytes, 4, 1, fp);
    fwrite("WAVEfmt ", 1, 8, fp);
    uint32_t subchunk1_size = 16;
    fwrite(&subchunk1_size, 4, 1, fp);
    fwrite(&audio_format, 2, 1, fp);
    fwrite(&channels, 2, 1, fp);
    fwrite(&sample_rate, 4, 1, fp);
    fwrite(&byte_rate, 4, 1, fp);
    fwrite(&block_align, 2, 1, fp);
    fwrite(&bits_per_sample, 2, 1, fp);
    fwrite("data", 1, 4, fp);
    fwrite(&data_bytes, 4, 1, fp);
}

#define FIFO_MAX_FRAMES 128
#define MAX_MIC_CHANNELS 16
#define FAR_HANGOVER_FRAMES 15  /* 240 ms when playback is active */
#define HANGOVER_FRAMES_MAX 75  /* 75 * 16ms = 1200ms continuous speech reading protection */

typedef struct {
    int16_t frames[FIFO_MAX_FRAMES][P2P_FRAME_SAMPLES];
    int write_idx;
    int read_idx;
    int count;
    bool is_primed;
    pthread_mutex_t lock;
} NetJitterFIFO;

static NetJitterFIFO g_net_fifo;

static void net_fifo_init(NetJitterFIFO *f) {
    memset(f, 0, sizeof(*f));
    pthread_mutex_init(&f->lock, NULL);
}

static void net_fifo_push(NetJitterFIFO *f, const int16_t *pcm) {
    pthread_mutex_lock(&f->lock);
    if (f->count < FIFO_MAX_FRAMES) {
        memcpy(f->frames[f->write_idx], pcm, P2P_FRAME_SAMPLES * sizeof(int16_t));
        f->write_idx = (f->write_idx + 1) % FIFO_MAX_FRAMES;
        f->count++;
    }
    pthread_mutex_unlock(&f->lock);
}

static bool net_fifo_pull(NetJitterFIFO *f, int16_t *out_pcm, int min_prebuffer) {
    pthread_mutex_lock(&f->lock);
    if (!f->is_primed) {
        if (f->count >= min_prebuffer) {
            f->is_primed = true;
        } else {
            pthread_mutex_unlock(&f->lock);
            memset(out_pcm, 0, P2P_FRAME_SAMPLES * sizeof(int16_t));
            return false;
        }
    }
    if (f->count <= 0) {
        f->is_primed = false;
        pthread_mutex_unlock(&f->lock);
        memset(out_pcm, 0, P2P_FRAME_SAMPLES * sizeof(int16_t));
        return false;
    }
    memcpy(out_pcm, f->frames[f->read_idx], P2P_FRAME_SAMPLES * sizeof(int16_t));
    f->read_idx = (f->read_idx + 1) % FIFO_MAX_FRAMES;
    f->count--;
    pthread_mutex_unlock(&f->lock);
    return true;
}

typedef struct {
    int16_t frames[FIFO_MAX_FRAMES][P2P_FRAME_SAMPLES];
    int write_idx;
    int total_pushed;
} SyncDelayLine;

static SyncDelayLine g_ref_delay_line;

static void delay_line_init(SyncDelayLine *dl) {
    memset(dl, 0, sizeof(*dl));
}

static void delay_line_step(SyncDelayLine *dl, const int16_t *in_pcm, int16_t *out_delayed, int delay_frames) {
    if (delay_frames <= 0) {
        memcpy(out_delayed, in_pcm, P2P_FRAME_SAMPLES * sizeof(int16_t));
    } else if (dl->total_pushed < delay_frames) {
        memset(out_delayed, 0, P2P_FRAME_SAMPLES * sizeof(int16_t));
    } else {
        int read_idx = (dl->write_idx - delay_frames + FIFO_MAX_FRAMES) % FIFO_MAX_FRAMES;
        memcpy(out_delayed, dl->frames[read_idx], P2P_FRAME_SAMPLES * sizeof(int16_t));
    }
    memcpy(dl->frames[dl->write_idx], in_pcm, P2P_FRAME_SAMPLES * sizeof(int16_t));
    dl->write_idx = (dl->write_idx + 1) % FIFO_MAX_FRAMES;
    dl->total_pushed++;
}

typedef enum {
    ANS_BACKEND_AUTO = 0,
    ANS_BACKEND_DFNET3,
    ANS_BACKEND_DPDFNET,
    ANS_BACKEND_GTCRN,
    ANS_BACKEND_RNNOISE
} AnsBackend;

typedef struct {
    int   listen_port;
    int   send_port;
    char  peer_ip[64];
    bool  peer_known;
    struct sockaddr_in peer_addr;
    int   delay_frames;
    bool  enable_aec;
    char  mic_device[64];
    int   mic_channels;
    int   ref_channel;       /* -1: use net_ref; >=0: use mic_raw channel as hardware loopback */
    char  spk_device[64];
    char  inject_wav_path[256];
    int   inject_delay_sec;
    float mic_pregain;
    bool  use_calib_table;
    bool  enable_gtcrn;
    AnsBackend ans_backend;
    char  gtcrn_model_path[256];
    char  dfnet_model_path[256];
    float dfnet_atten_lim;
    float dfnet_pf_beta;
    char  dpdfnet_model_path[256];
    int   dpdfnet_threads;
    char  offline_in_wav[256];
    char  offline_out_wav[256];
    char  dump_stages_dir[256];
    bool offline_pace;
    bool denoise_after_nvidia;
    bool post_nvidia_dpdfnet;
    bool protect_weak;
    bool protect_distant;
    bool protect_array;
    float post_dpdfnet_atten_db;
    float first_limit_db, post_limit_db;
    bool dev2_v14;
    bool mvdr_wpe;
    bool bypass_post_nvidia_agc;
    bool  debug_transient;
    bool  enable_dereverb;
    float dereverb_floor;
    bool  enable_wpe;
    int   wpe_taps;
    int   wpe_delay;
    float wpe_alpha;
    float wpe_floor;
    float agc_target_db;
    float agc_max_boost_db;
    bool  enable_input_hpf;
    float hpf_cutoff_hz;
    bool  enable_nvidia;
    char  nvidia_bin_path[256];
    char  nvidia_model_path[256];
    int   nvidia_core_mask;
    int   nvidia_frames;
    int   nvidia_history_ms;
    int   nvidia_overlap_ms;
    float nvidia_dry_gain;
} DUTConfig;

static DUTConfig g_cfg;

static bool snapshot_peer(struct sockaddr_in *addr, uint32_t *timestamp) {
    pthread_mutex_lock(&g_peer_lock);
    bool known = g_cfg.peer_known;
    *addr = g_cfg.peer_addr;
    *timestamp = g_last_far_timestamp_ms;
    pthread_mutex_unlock(&g_peer_lock);
    return known;
}

static FILE *g_spk_pipe = NULL;
static FILE *g_mic_pipe = NULL;

typedef struct {
    float b0, b1, b2;
    float a1, a2;
    float x1, x2;
    float y1, y2;
} MicHPF;

static void mic_hpf_init(MicHPF *hpf, float fc, float fs) {
    if (fc <= 10.0f) {
        hpf->b0 = 1.0f; hpf->b1 = 0.0f; hpf->b2 = 0.0f;
        hpf->a1 = 0.0f; hpf->a2 = 0.0f;
        hpf->x1 = hpf->x2 = hpf->y1 = hpf->y2 = 0.0f;
        return;
    }
    float omega = 2.0f * (float)M_PI * fc / fs;
    float cos_w = cosf(omega);
    float sin_w = sinf(omega);
    float alpha = sin_w / (2.0f * 0.70710678f);
    float a0 = 1.0f + alpha;
    hpf->b0 = (1.0f + cos_w) / (2.0f * a0);
    hpf->b1 = -(1.0f + cos_w) / a0;
    hpf->b2 = (1.0f + cos_w) / (2.0f * a0);
    hpf->a1 = -2.0f * cos_w / a0;
    hpf->a2 = (1.0f - alpha) / a0;
    hpf->x1 = hpf->x2 = 0.0f;
    hpf->y1 = hpf->y2 = 0.0f;
}

static inline float mic_hpf_process(MicHPF *hpf, float x) {
    float y = hpf->b0 * x + hpf->b1 * hpf->x1 + hpf->b2 * hpf->x2 - hpf->a1 * hpf->y1 - hpf->a2 * hpf->y2;
    hpf->x2 = hpf->x1;
    hpf->x1 = x;
    hpf->y2 = hpf->y1;
    hpf->y1 = y;
    return y;
}

typedef struct {
    int num_mics;
    int selected_mic_idx;
    /* Auto channel selection: pick the mic with the widest energy dynamic range.
     * Measured on 6 real board recordings, that mic is also the one with the
     * strongest post-speech decay in 5/6 cases (the 6th differed by 0.2 dB).
     * Static per-mic choice is not viable: the best index shifted across seats. */
    bool auto_select_mic;
    int  asel_frame;
    double asel_hi[MAX_MIC_CHANNELS];   /* running loud-frame energy */
    double asel_lo[MAX_MIC_CHANNELS];   /* running quiet-frame energy */
    bool enable_aec;
    bool enable_dereverb;
    bool enable_wpe;
    bool enable_input_hpf;
    MicHPF mic_hpf[MAX_MIC_CHANNELS];
    MicHPF ref_hpf;
    bool debug_transient;
    bool use_dfnet3;
    bool use_dpdfnet;
    float agc_target_db;
    float agc_max_boost_db;
    VadInst *vad;
    VadInst *vad_near;
    int16_t vad_pending[160];
    int vad_fill;
    /* WPE and spatial synthesis each buffer one frame. */
    struct {
        int16_t estimate[P2P_FRAME_SAMPLES];
        int16_t reference[P2P_FRAME_SAMPLES];
        double mic_energy;
        double mean_residual;
        int near_votes;
    } echo_history[2];
    float mean_hpf_x, mean_hpf_y;
    float vad_hpf_x;
    float vad_hpf_y;
    double near_noise_energy;
    double vad_peak_energy;
    double mic_power_env;
    LinearAEC aec[MAX_MIC_CHANNELS];
    OnlineWpe wpe;
    LinearDasBeamformer *mvdr;
    DPDFNetANS polish;
    SpatialDereverb dereverb;
    float last_coherence;
    float array_support[2];
    NeuralRESANS neural_engine;
    AdaptiveAGC agc;
    AdaptiveAGC post_agc;
    TransientCrossover post_tc;
    #ifdef AUDIO3A_OPTIONAL_DENOISERS
    DFNet3ANS dfnet3;
    #endif
    DPDFNetANS dpdfnet;
    #ifdef AUDIO3A_OPTIONAL_DENOISERS
    const SherpaOnnxOnlineSpeechDenoiser *gtcrn;
    #else
    const void *gtcrn;
    #endif
    int hangover_counter;
    int dt_onset_streak;
    int overlap_hold;
    double ref_energy_env;
    float smooth_gate;
    double e_ref_sum;
    uint32_t frame_idx;
} DUTDspState;

#define AUTO_SELECT_MIC   (-2)   /* sentinel for --select-mic auto */
#define AUTO_SELECT_FRAMES 250   /* ~4 s of audio before locking the channel */

/* Track per-mic dynamic range and lock in the widest once enough audio has been
 * seen. Called before WPE so the decision is based on the raw array. */
static void auto_select_update(DUTDspState *st,
                               int16_t mic_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES]) {
    if (!st->auto_select_mic || st->selected_mic_idx >= 0) return;

    double frame_e[MAX_MIC_CHANNELS];
    double max_e = 0.0;
    for (int m = 0; m < st->num_mics; ++m) {
        double s = 0.0;
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            double v = (double)mic_ch[m][i] / 32768.0;
            s += v * v;
        }
        frame_e[m] = s / P2P_FRAME_SAMPLES;
        if (frame_e[m] > max_e) max_e = frame_e[m];
    }

    /* Only sample frames that are clearly speech or clearly quiet; the middle
     * band is dominated by reverb tails and would flatten the two extremes. */
    if (max_e > 1e-8) {
        for (int m = 0; m < st->num_mics; ++m) {
            if (frame_e[m] > max_e * 0.25) {
                st->asel_hi[m] = fmax(st->asel_hi[m], frame_e[m]);
            } else if (frame_e[m] < max_e * 0.01) {
                st->asel_lo[m] = fmax(st->asel_lo[m], frame_e[m]);
            }
        }
    }

    if (++st->asel_frame < AUTO_SELECT_FRAMES) return;

    int best = 0;
    double best_dr = -1.0;
    for (int m = 0; m < st->num_mics; ++m) {
        double dr = 10.0 * log10(st->asel_hi[m] / st->asel_lo[m]);
        if (dr > best_dr) { best_dr = dr; best = m; }
    }
    st->selected_mic_idx = best;
    printf("[DUT-Main] Auto mic select: Ch%d (dynamic range %.1f dB) after %.1fs\n",
           best, best_dr, st->asel_frame * 0.016f);
}

#ifdef AUDIO3A_OPTIONAL_DENOISERS
static bool resolve_dfnet_model_path(const char *explicit_path, char *out_path, size_t out_size) {
    if (explicit_path && explicit_path[0] != '\0') {
        if (access(explicit_path, R_OK) == 0) {
            snprintf(out_path, out_size, "%s", explicit_path);
            return true;
        }
        return false;
    }

    char exe_dir[512] = "";
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) *slash = '\0';
        const char *rel_candidates[] = {
            "../models/DeepFilterNet3_onnx.tar.gz",
            "../../deepfilternet/models/DeepFilterNet3_onnx.tar.gz",
            "models/DeepFilterNet3_onnx.tar.gz"
        };
        for (size_t i = 0; i < sizeof(rel_candidates) / sizeof(rel_candidates[0]); ++i) {
            char cand[768];
            int nw = snprintf(cand, sizeof(cand), "%s/%s", exe_dir, rel_candidates[i]);
            if (nw > 0 && (size_t)nw < out_size && access(cand, R_OK) == 0) {
                memcpy(out_path, cand, (size_t)nw + 1);
                return true;
            }
        }
    }

    const char *fallback_candidates[] = {
        "./models/DeepFilterNet3_onnx.tar.gz",
        "./deepfilternet/models/DeepFilterNet3_onnx.tar.gz",
        "/root/audio3a_release/models/DeepFilterNet3_onnx.tar.gz"
    };
    for (size_t i = 0; i < sizeof(fallback_candidates) / sizeof(fallback_candidates[0]); ++i) {
        if (access(fallback_candidates[i], R_OK) == 0) {
            snprintf(out_path, out_size, "%s", fallback_candidates[i]);
            return true;
        }
    }
    return false;
}

static bool resolve_gtcrn_model_path(const char *explicit_path, char *out_path, size_t out_size) {
    if (explicit_path && explicit_path[0] != '\0') {
        if (access(explicit_path, R_OK) == 0) {
            snprintf(out_path, out_size, "%s", explicit_path);
            return true;
        }
        return false;
    }

    char exe_dir[512] = "";
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) *slash = '\0';
        const char *rel_candidates[] = {
            "../models/gtcrn_simple.onnx",
            "../models/onnx/gtcrn_simple.onnx",
            "../../models/onnx/gtcrn_simple.onnx",
            "models/gtcrn_simple.onnx"
        };
        for (size_t i = 0; i < sizeof(rel_candidates) / sizeof(rel_candidates[0]); ++i) {
            char cand[768];
            int nw = snprintf(cand, sizeof(cand), "%s/%s", exe_dir, rel_candidates[i]);
            if (nw > 0 && (size_t)nw < out_size && access(cand, R_OK) == 0) {
                memcpy(out_path, cand, (size_t)nw + 1);
                return true;
            }
        }
    }

    const char *fallback_candidates[] = {
        "./models/gtcrn_simple.onnx",
        "./models/onnx/gtcrn_simple.onnx",
        "/root/audio3a_release/models/gtcrn_simple.onnx",
        "/tmp/gtcrn_bench/gtcrn_simple.onnx"
    };
    for (size_t i = 0; i < sizeof(fallback_candidates) / sizeof(fallback_candidates[0]); ++i) {
        if (access(fallback_candidates[i], R_OK) == 0) {
            snprintf(out_path, out_size, "%s", fallback_candidates[i]);
            return true;
        }
    }
    return false;
}

#endif

static bool resolve_dpdfnet_model_path(const char *explicit_path, char *out_path, size_t out_size) {
    if (explicit_path && explicit_path[0] != '\0') {
        if (access(explicit_path, R_OK) == 0) {
            snprintf(out_path, out_size, "%s", explicit_path);
            return true;
        }
        return false;
    }

    char exe_dir[512] = "";
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) *slash = '\0';
        const char *rel_candidates[] = {
            "../models/dpdfnet2.onnx",
            "../models/dpdfnet_baseline.onnx",
            "../../models/onnx/dpdfnet/dpdfnet2.onnx",
            "../../models/onnx/dpdfnet/dpdfnet_baseline.onnx",
            "models/dpdfnet2.onnx"
        };
        for (size_t i = 0; i < sizeof(rel_candidates) / sizeof(rel_candidates[0]); ++i) {
            char cand[768];
            int nw = snprintf(cand, sizeof(cand), "%s/%s", exe_dir, rel_candidates[i]);
            if (nw > 0 && (size_t)nw < out_size && access(cand, R_OK) == 0) {
                memcpy(out_path, cand, (size_t)nw + 1);
                return true;
            }
        }
    }

    const char *fallback_candidates[] = {
        "./models/dpdfnet2.onnx",
        "./models/dpdfnet_baseline.onnx",
        "./models/onnx/dpdfnet/dpdfnet2.onnx",
        "./models/onnx/dpdfnet/dpdfnet_baseline.onnx",
        "/root/audio3a_release/models/dpdfnet2.onnx",
        "/root/audio3a_release/models/dpdfnet_baseline.onnx"
    };
    for (size_t i = 0; i < sizeof(fallback_candidates) / sizeof(fallback_candidates[0]); ++i) {
        if (access(fallback_candidates[i], R_OK) == 0) {
            snprintf(out_path, out_size, "%s", fallback_candidates[i]);
            return true;
        }
    }
    return false;
}

static bool resolve_nvidia_model_path(const char *explicit_path, char *out_path, size_t out_size) {
    if (explicit_path && explicit_path[0] != '\0') {
        if (access(explicit_path, R_OK) == 0) {
            snprintf(out_path, out_size, "%s", explicit_path);
            return true;
        }
        return false;
    }

    char exe_dir[512] = "";
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) *slash = '\0';
        const char *rel_candidates[] = {
            "../models/nvidia-t32-spatial-norm.rknn",
            "models/nvidia-t32-spatial-norm.rknn",
            "../../models/rknn/live/nvidia-t32-spatial-norm.rknn",
            "../../SL-clearVoice/models/rknn/live/nvidia-t32-spatial-norm.rknn",
            "../models/nvidia-t16-spatial-norm.rknn",
            "models/nvidia-t16-spatial-norm.rknn",
            "../../models/rknn/live/nvidia-t16-spatial-norm.rknn",
            "../../SL-clearVoice/models/rknn/live/nvidia-t16-spatial-norm.rknn"
        };
        for (size_t i = 0; i < sizeof(rel_candidates) / sizeof(rel_candidates[0]); ++i) {
            char cand[768];
            int nw = snprintf(cand, sizeof(cand), "%s/%s", exe_dir, rel_candidates[i]);
            if (nw > 0 && (size_t)nw < out_size && access(cand, R_OK) == 0) {
                memcpy(out_path, cand, (size_t)nw + 1);
                return true;
            }
        }
    }

    const char *fallback_candidates[] = {
        "./models/nvidia-t32-spatial-norm.rknn",
        "/root/audio3a_release/models/nvidia-t32-spatial-norm.rknn",
        "/mnt/data/zjw/source/3308/Audio3A/SL-clearVoice/models/rknn/live/nvidia-t32-spatial-norm.rknn",
        "./models/nvidia-t16-spatial-norm.rknn",
        "/root/audio3a_release/models/nvidia-t16-spatial-norm.rknn",
        "/tmp/test_g4e_nv/nvidia-t16-spatial-norm.rknn",
        "/mnt/data/zjw/source/3308/Audio3A/SL-clearVoice/models/rknn/live/nvidia-t16-spatial-norm.rknn",
        "/mnt/data/zjw/source/3308/Audio3A/models/rknn/live/nvidia-t16-spatial-norm.rknn"
    };
    for (size_t i = 0; i < sizeof(fallback_candidates) / sizeof(fallback_candidates[0]); ++i) {
        if (access(fallback_candidates[i], R_OK) == 0) {
            snprintf(out_path, out_size, "%s", fallback_candidates[i]);
            return true;
        }
    }
    return false;
}

static bool resolve_nvidia_bin_path(const char *explicit_path, char *out_path, size_t out_size) {
    if (explicit_path && explicit_path[0] != '\0') {
        if (access(explicit_path, X_OK) == 0) {
            snprintf(out_path, out_size, "%s", explicit_path);
            return true;
        }
        return false;
    }

    char exe_dir[512] = "";
    ssize_t len = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (len > 0) {
        exe_dir[len] = '\0';
        char *slash = strrchr(exe_dir, '/');
        if (slash) *slash = '\0';
        const char *rel_candidates[] = {
            "nvidia_sb_ode_pcm",
            "../bin/nvidia_sb_ode_pcm",
            "bin/nvidia_sb_ode_pcm",
            "nvidia_sb_pcm",
            "../bin/nvidia_sb_pcm"
        };
        for (size_t i = 0; i < sizeof(rel_candidates) / sizeof(rel_candidates[0]); ++i) {
            char cand[768];
            int nw = snprintf(cand, sizeof(cand), "%s/%s", exe_dir, rel_candidates[i]);
            if (nw > 0 && (size_t)nw < out_size && access(cand, X_OK) == 0) {
                memcpy(out_path, cand, (size_t)nw + 1);
                return true;
            }
        }
    }

    const char *fallback_candidates[] = {
        "./nvidia_sb_ode_pcm",
        "./bin/nvidia_sb_ode_pcm",
        "/root/audio3a_release/bin/nvidia_sb_ode_pcm",
        "/tmp/test_g4e_nv/nvidia_sb_ode_pcm",
        "/mnt/data/zjw/source/3308/Audio3A/releases/nvidia_sb_ode_pcm",
        "/mnt/data/zjw/source/3308/Audio3A/SL-clearVoice/out/rk3588-live-freeze/bundle/bin/nvidia_sb_pcm"
    };
    for (size_t i = 0; i < sizeof(fallback_candidates) / sizeof(fallback_candidates[0]); ++i) {
        if (access(fallback_candidates[i], X_OK) == 0) {
            snprintf(out_path, out_size, "%s", fallback_candidates[i]);
            return true;
        }
    }
    return false;
}

/* Offline files retain exactly the input duration. Advance the processor
 * through zero padding, then discard its startup delay and any excess tail. */
typedef struct {
    WavFile *file;
    uint32_t skip;
    uint32_t remaining;
} OfflineSink;

static void write_offline(OfflineSink *sink, const int16_t *pcm, uint32_t count) {
    uint32_t skip = sink->skip < count ? sink->skip : count;
    sink->skip -= skip;
    count -= skip;
    if (count > sink->remaining) count = sink->remaining;
    if (count && WavFile_WriteInt16(sink->file, pcm + skip, count) != (int)count) {
        perror("Offline WAV write");
        exit(1);
    }
    sink->remaining -= count;
}

typedef struct {
    pid_t pid;
    int to_nv_fd;
    int from_nv_fd;
    pthread_t thread;
    atomic_bool running;
    int send_sock;
    FILE *fp_record_clean;
    uint32_t out_seq;
    uint32_t recorded_samples;
    OfflineSink *out_wav;
    AdaptiveAGC post_nv_agc;
    int post_nv_hangover;
    DPDFNetANS *post_denoiser;
    float final_gate;
    /* Sideband follows the worker PCM sequence, even for offline workers
     * which buffer the entire recording. Live slots carry a sequence tag. */
    _Atomic uint32_t *playback;
    size_t playback_slots;
    uint64_t input_frames;
    _Atomic double input_clock_ms;
    double lag_ms[65536], max_lag_ms;
    size_t lag_count;
    uint64_t output_samples;

} NvidiaBridge;

static NvidiaBridge g_nv_bridge;
static double monotonic_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0*t.tv_sec+t.tv_nsec*1e-6;
}
static void pace_to(double target) {
    struct timespec t={(time_t)(target/1000),0};
    t.tv_nsec=(long)((target-t.tv_sec*1000.0)*1e6);
    int e;
    do { e=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&t,NULL); } while(e==EINTR);
    if(e) { fprintf(stderr,"Pacing failed: %d\n",e); exit(1); }
}


static const float kNvidiaPostInitGainLinear = 1.68f; /* +4.5 dB initial makeup baseline after NVIDIA ODE */

typedef enum {
    STAGE_00_RAW_INPUT_AVG = 0,
    STAGE_01_PREGAIN_AVG,
    STAGE_02_LINEAR_AEC,
    STAGE_03_WPE,
    STAGE_04_SPATIAL_FUSION,
    STAGE_05_NEURAL_RES,
    STAGE_06_PRE_AGC,
    STAGE_07_TRANSIENT_XOVER,
    STAGE_08_POST_ANS,
    STAGE_09_POST_AGC,
    STAGE_10_SMOOTH_GATE,
    STAGE_11_NVIDIA_ODE_RAW,
    STAGE_12_FINAL_OUTPUT,
    STAGE_13_POST_NV_ANS,
    STAGE_14_PRE_POLISH,
    STAGE_COUNT
} StageIndex;

typedef struct {
    bool enabled;
    OfflineSink files[STAGE_COUNT];
} StageDump;

static StageDump g_stage_dump = {0};

static const char *kStageFileNames[STAGE_COUNT] = {
    "00_raw_input_avg.wav",
    "01_pregain_avg.wav",
    "02_linear_aec.wav",
    "03_wpe.wav",
    "04_spatial_fusion.wav",
    "05_neural_res.wav",
    "06_pre_agc.wav",
    "07_transient_xover.wav",
    "08_post_ans.wav",
    "09_post_agc.wav",
    "10_smooth_gate.wav",
    "11_nvidia_ode_raw.wav",
    "12_final_output.wav",
    "13_post_nvidia_ans.wav",
    "14_pre_polish.wav"
};

static bool stage_dump_open(const char *dir, const OfflineSink *output, uint32_t nv_delay) {
    if (!dir || dir[0] == '\0') return false;
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "[Warning] Failed to create stage dump dir %s: %s\n", dir, strerror(errno));
        return false;
    }
    for (int i = 0; i < STAGE_COUNT; ++i) {
        if (i == STAGE_14_PRE_POLISH && !g_cfg.post_nvidia_dpdfnet) continue;
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", dir, kStageFileNames[i]);
        /* 00..10 expose the raw frame cadence for gain diagnostics.
         * NVIDIA and final dumps are aligned to their respective delays. */
        uint32_t skip = (i == STAGE_11_NVIDIA_ODE_RAW || i == STAGE_14_PRE_POLISH) ? nv_delay :
                        (i >= STAGE_12_FINAL_OUTPUT ? output->skip : 0);
        g_stage_dump.files[i] = (OfflineSink){
            WavFile_OpenWrite(path, 1, P2P_SAMPLE_RATE), skip, output->remaining
        };
        if (!g_stage_dump.files[i].file) {
            fprintf(stderr, "[Warning] Failed to open stage dump file %s\n", path);
        }
    }
    g_stage_dump.enabled = true;
    printf("[DUT-Dump] Saving per-stage WAVs to: %s\n", dir);
    return true;
}

static void stage_dump_write(StageIndex idx, const int16_t *pcm, int samples) {
    if (!g_stage_dump.enabled || idx < 0 || idx >= STAGE_COUNT) return;
    if (g_stage_dump.files[idx].file) {
        write_offline(&g_stage_dump.files[idx], pcm, samples);
    }
}

static void stage_dump_write_ch_avg(StageIndex idx, int16_t ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES], int num_mics) {
    if (!g_stage_dump.enabled || num_mics <= 0) return;
    int16_t avg[P2P_FRAME_SAMPLES];
    for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
        int32_t sum = 0;
        for (int m = 0; m < num_mics; ++m) sum += ch[m][i];
        avg[i] = (int16_t)(sum / num_mics);
    }
    stage_dump_write(idx, avg, P2P_FRAME_SAMPLES);
}

static void stage_dump_close(void) {
    if (!g_stage_dump.enabled) return;
    for (int i = 0; i < STAGE_COUNT; ++i) {
        if (g_stage_dump.files[i].file) {
            WavFile_Close(g_stage_dump.files[i].file);
            g_stage_dump.files[i].file = NULL;
        }
    }
    g_stage_dump.enabled = false;
}

/* Smooth post-NVIDIA dynamic loudness leveling:
 * Compensates uneven dereverb RMS attenuation across 1m~5m without amplifying silence or clipping peaks. */
static void apply_nvidia_post_leveling(NvidiaBridge *b, int16_t *pcm, int count) {
    if (!b || !pcm || count <= 0) return;
    double sum_sq = 0.0;
    for (int i = 0; i < count; ++i) {
        double x = (double)pcm[i] / 32768.0;
        sum_sq += x * x;
    }
    float rms = (float)sqrt(sum_sq / (double)count);
    /* NVIDIA ODE silence floor is <-90 dBFS; 0.0015f (-56.5 dBFS) catches quiet far-field words */
    if (rms > (g_cfg.dev2_v14 ? 0.0008f : 0.0015f)) {
        b->post_nv_hangover = g_cfg.dev2_v14 ? 60 : 40;
    } else if (b->post_nv_hangover > 0) {
        b->post_nv_hangover--;
    }
    AdaptiveAGC_SetVAD(&b->post_nv_agc, (b->post_nv_hangover > 0) ? 1 : 0);
    AdaptiveAGC_ProcessInt16(&b->post_nv_agc, pcm, pcm, count);
    if (g_cfg.dev2_v14) {
        uint64_t frame = b->output_samples / P2P_FRAME_SAMPLES;
        uint32_t flag = atomic_load(&b->playback[frame % b->playback_slots]);
        /* If the live reader is over four seconds behind, fail closed on idle. */
        bool playing = flag != (uint32_t)(2 * frame);
        float target = b->post_nv_hangover ? 1.0f : (playing ? 0.01f : 0.65f);
        float alpha = target > b->final_gate ? 0.35f : 0.03f;
        float prev = b->final_gate;
        b->final_gate += alpha * (target - prev);
        for (int i = 0; i < count; ++i) {
            float gate = count > 1 ? prev + (b->final_gate - prev) * i / (count - 1) : b->final_gate;
            pcm[i] = (int16_t)(pcm[i] * gate);
        }
    }
}

static void process_nvidia_output(NvidiaBridge *b, int16_t *pcm, int count) {
    if (g_cfg.denoise_after_nvidia) {
        DPDFNetANS_ProcessInt16(b->post_denoiser,pcm,pcm,count);
        stage_dump_write(STAGE_13_POST_NV_ANS,pcm,count);
    }
    if (!g_cfg.bypass_post_nvidia_agc) apply_nvidia_post_leveling(b, pcm, count);
    if (g_cfg.post_nvidia_dpdfnet) {
        stage_dump_write(STAGE_14_PRE_POLISH, pcm, count);
        DPDFNetANS_ProcessInt16(b->post_denoiser, pcm, pcm, count);
        stage_dump_write(STAGE_13_POST_NV_ANS, pcm, count);
    }
    /* Measure availability relative to the first saved sample in the block. */
    if (b->input_clock_ms > 0 && b->out_wav && b->out_wav->remaining &&
        b->out_wav->skip < (uint32_t)count) {
        double lag = monotonic_ms() - b->input_clock_ms -
                     b->out_wav->file->total_samples_per_channel / 16.0;
        b->lag_ms[b->lag_count%65536]=lag;
        b->lag_count++;
        if(lag>b->max_lag_ms) b->max_lag_ms=lag;
    }
    b->output_samples+=count;
}
static int cmp_lag(const void *a,const void *b) {
    double x=*(const double*)a,y=*(const double*)b;
    return (x>y)-(x<y);
}

static void init_mic_gains(float gain_tbl[MAX_MIC_CHANNELS], int num_mics,
                           bool has_custom_gains, const float custom_gains[MAX_MIC_CHANNELS]) {
    /* Calibrated 8-Mic EQ table for RK3588 hw:3,0 PDM capture (-72~-82 dBFS raw -> -30 dBFS balanced, <0.3 dB spread) */
    static const float kCalib8[8] = {290.0f, 84.0f, 81.0f, 80.0f, 89.0f, 250.0f, 92.0f, 88.0f};
    for (int m = 0; m < MAX_MIC_CHANNELS; ++m) {
        gain_tbl[m] = g_cfg.mic_pregain;
    }
    if (has_custom_gains) {
        for (int m = 0; m < num_mics; ++m) gain_tbl[m] = custom_gains[m];
    } else if (g_cfg.use_calib_table && num_mics == 8) {
        for (int m = 0; m < 8; ++m) gain_tbl[m] = kCalib8[m];
    }
}

/* The capture and worker threads can be many frames apart. Mark the
 * trigger by its input sample index, so all live dumps use the same window.
 * The trigger is always on a packet boundary. Keep processing after the end. */
static atomic_uint_fast64_t record_start = UINT64_MAX;
static uint32_t record_length;

static uint32_t recording_count(uint64_t pos) {
    uint64_t start = atomic_load(&record_start);
    if (pos < start) return 0;
    if (!record_length) return P2P_FRAME_SAMPLES;
    if (pos - start >= record_length) return 0;
    uint32_t left = record_length - (uint32_t)(pos - start);
    return left < P2P_FRAME_SAMPLES ? left : P2P_FRAME_SAMPLES;
}

static void* nvidia_online_reader_thread(void *arg) {
    NvidiaBridge *b = (NvidiaBridge*)arg;
    int16_t frame[P2P_FRAME_SAMPLES];
    P2PPacket return_pkt;
    memset(&return_pkt, 0, sizeof(return_pkt));
    return_pkt.magic = P2P_MAGIC;
    return_pkt.samples = P2P_FRAME_SAMPLES;

    /* The H64 worker emits 2176 samples at once (8 or 9 packets).
     * Pace only the live return stream, on the reader thread. Use absolute
     * deadlines to avoid accumulating scheduler jitter. */
    const double period = 1000.0 * P2P_FRAME_SAMPLES / P2P_SAMPLE_RATE;
    double next_send = 0.0;
    while (b->running) {
        size_t needed = sizeof(frame);
        uint8_t *ptr = (uint8_t*)frame;
        while (needed > 0 && b->running) {
            ssize_t r = read(b->from_nv_fd, ptr, needed);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                b->running = false;
                break;
            }
            ptr += r;
            needed -= (size_t)r;
        }
        if (!b->running) break;

        process_nvidia_output(b, frame, P2P_FRAME_SAMPLES);

        if (b->fp_record_clean) {
            uint32_t count = recording_count(b->output_samples - P2P_FRAME_SAMPLES);
            if (count) {
                if (fwrite(frame, sizeof(int16_t), count, b->fp_record_clean) != count) {
                    perror("Clean recording");
                    exit(1);
                }
                b->recorded_samples += count;
            }
        }

        struct sockaddr_in peer;
        uint32_t timestamp;
        if (b->send_sock >= 0 && snapshot_peer(&peer, &timestamp)) {
            return_pkt.timestamp_ms = timestamp;
            double now = monotonic_ms();
            if (next_send < now - period / 2) next_send = now;
            if (next_send > now) pace_to(next_send);
            next_send += period;
            return_pkt.seq = ++b->out_seq;
            return_pkt.flags = g_cfg.enable_aec ? 1 : 0;
            memcpy(return_pkt.pcm, frame, sizeof(frame));

            sendto(b->send_sock, &return_pkt, sizeof(return_pkt), 0,
                   (struct sockaddr*)&peer, sizeof(peer));

            if (b->out_seq % 50 == 0) {
                char ip[INET_ADDRSTRLEN];
                printf("[DUT-Nvidia Stats] P2P Frame:%-5u | Sent to %s:%d\n",
                       b->out_seq, inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip)), g_cfg.send_port);
                fflush(stdout);
            }
        }
    }
    return NULL;
}

static void* nvidia_offline_reader_thread(void *arg) {
    NvidiaBridge *b = arg;
    int16_t frame[P2P_FRAME_SAMPLES];
    for (;;) {
        size_t used = 0;
        while (used < sizeof(frame)) {
            ssize_t n = read(b->from_nv_fd, (uint8_t *)frame + used, sizeof(frame) - used);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) { perror("NVIDIA read"); exit(1); }
            if (!n) break;
            used += (size_t)n;
        }
        if (!used) break;
        if (used % sizeof(int16_t)) { fprintf(stderr, "Incomplete PCM sample\n"); exit(1); }
        int count = (int)(used / sizeof(int16_t));
        stage_dump_write(STAGE_11_NVIDIA_ODE_RAW, frame, count);
        process_nvidia_output(b, frame, count);
        stage_dump_write(STAGE_12_FINAL_OUTPUT, frame, count);
        write_offline(b->out_wav, frame, count);
        if (used < sizeof(frame)) break;
    }
    return NULL;
}

static void write_nvidia_frame(NvidiaBridge *b, const int16_t *pcm, bool playing) {
    if (b->playback) {
        uint64_t frame = b->input_frames++;
        atomic_store(&b->playback[frame % b->playback_slots], (uint32_t)(2 * frame + playing));
    }
    /* A blocking pipe write of one 512-byte frame is atomic. */
    ssize_t n;
    do { n = write(b->to_nv_fd, pcm, P2P_PAYLOAD_BYTES); } while (n < 0 && errno == EINTR);
    if (n != P2P_PAYLOAD_BYTES) { fprintf(stderr, "NVIDIA input pipe failed\n"); exit(1); }
}

static bool nvidia_bridge_start(NvidiaBridge *b, const char *model_path, const char *bin_path,
                                int core_mask, float dry_gain, bool is_offline,
                                int send_sock, FILE *fp_record_clean, OfflineSink *out_wav, DPDFNetANS *post_denoiser) {
    memset(b, 0, sizeof(*b));
    b->send_sock = send_sock;
    b->fp_record_clean = fp_record_clean;
    b->out_wav = out_wav;
    b->post_denoiser = post_denoiser;

    AGCConfig nv_agc_cfg;
    AdaptiveAGC_GetDefaultConfig(&nv_agc_cfg);
    nv_agc_cfg.target_level_rms = powf(10.0f, (g_cfg.agc_target_db + 1.0f) / 20.0f);
    nv_agc_cfg.max_gain_db = 14.0f;         /* Smoothly recovers 1m~5m dereverb energy drop */
    nv_agc_cfg.min_gain_db = -6.0f;
    nv_agc_cfg.noise_gate_threshold = 0.002f; /* -54 dBFS: catches quiet 5m syllables while >35dB above silence floor */
    nv_agc_cfg.attack_time_ms = 10.0f;
    nv_agc_cfg.release_time_ms = 260.0f;
    nv_agc_cfg.silence_standby_gain = 1.0f;
    nv_agc_cfg.enable_eq = false;
    nv_agc_cfg.enable_limiter = true;
    /* Measured on the board: this stage lifts the ODE's silence floor by
     * +8.8 dB while lifting speech only +6.9 dB, so the gap shrinks from 36.9
     * to 35.1 dB and the residue becomes audible. Downward expansion targets
     * exactly that: below-envelope frames get pulled back down while speech
     * keeps its level.
     * Note: an earlier offline trial judged this worse on DNSMOS (OVRL -0.010,
     * P808 -0.052) with only BAK +0.032. DNSMOS penalises the gain movement
     * itself, so it was re-evaluated on physical speech/silence separation,
     * which is what the subjective complaint tracks. */
    nv_agc_cfg.expand_range_db = 18.0f;
    nv_agc_cfg.expand_ratio = 1.0f;
    nv_agc_cfg.expand_max_cut_db = 18.0f;
    if (g_cfg.dev2_v14) {
        /* dev2 v14: fast acquisition, slow tracking and a single end-stage gate.
         * Only this worker's reader thread touches the final AGC. */
        nv_agc_cfg.smooth_mode = true;
        nv_agc_cfg.target_level_rms = powf(10.0f, -16.8f / 20.0f);
        nv_agc_cfg.max_gain_db = fminf(32.0f, g_cfg.agc_max_boost_db);
        nv_agc_cfg.min_gain_db = -12.0f;
        nv_agc_cfg.attack_time_ms = 600.0f;
        nv_agc_cfg.release_time_ms = 1200.0f;
        nv_agc_cfg.noise_gate_threshold = 0.0012f;
        nv_agc_cfg.silence_standby_gain = 10.0f / 3.2f;
        nv_agc_cfg.expand_range_db = nv_agc_cfg.expand_max_cut_db = 0.0f;
        nv_agc_cfg.comp_threshold_db = -19.0f;
        nv_agc_cfg.comp_ratio = 2.5f;
        nv_agc_cfg.comp_upward_boost_db = 1.5f;
        b->final_gate = 1.0f;
        b->playback_slots = is_offline ?
            ((uint64_t)out_wav->remaining + out_wav->skip) / P2P_FRAME_SAMPLES + 1 : 256;
        b->playback = calloc(b->playback_slots, sizeof(*b->playback));
        if (!b->playback) return false;
        for (size_t i = 0; i < b->playback_slots; ++i) atomic_init(&b->playback[i], UINT32_MAX);
    }
    AdaptiveAGC_Init(&b->post_nv_agc, &nv_agc_cfg, P2P_SAMPLE_RATE);
    if (!g_cfg.dev2_v14) {
        b->post_nv_agc.current_gain = kNvidiaPostInitGainLinear;
        b->post_nv_agc.applied_gain = kNvidiaPostInitGainLinear;
        b->post_nv_agc.smoothed_rms = nv_agc_cfg.target_level_rms / kNvidiaPostInitGainLinear;
    }

    int pipe_to[2], pipe_from[2];
    if (pipe(pipe_to) != 0 || pipe(pipe_from) != 0) {
        fprintf(stderr, "[Error] Failed to create pipes for Nvidia bridge: %s\n", strerror(errno));
        return false;
    }

    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "[Error] Failed to fork Nvidia worker: %s\n", strerror(errno));
        close(pipe_to[0]); close(pipe_to[1]);
        close(pipe_from[0]); close(pipe_from[1]);
        return false;
    }

    if (pid == 0) {
        close(pipe_to[1]);
        close(pipe_from[0]);
        dup2(pipe_to[0], STDIN_FILENO);
        dup2(pipe_from[1], STDOUT_FILENO);
        close(pipe_to[0]);
        close(pipe_from[1]);

        char env_mask[32], env_dry[32];
        snprintf(env_mask, sizeof(env_mask), "%d", core_mask);
        snprintf(env_dry, sizeof(env_dry), "%.4f", dry_gain);
        setenv("SB_RKNN_CORE_MASK", env_mask, 1);
        setenv("SB_DRY_GAIN", env_dry, 1);

        char overlap_arg[16], history_arg[16], expected_frames[16];
        snprintf(overlap_arg, sizeof(overlap_arg), "%d", g_cfg.nvidia_overlap_ms);
        snprintf(history_arg, sizeof(history_arg), "%d", g_cfg.nvidia_history_ms);
        snprintf(expected_frames, sizeof(expected_frames), "%d", g_cfg.nvidia_frames);
        setenv("SB_EXPECT_FRAMES", expected_frames, 1);
        execl(bin_path, bin_path, model_path, overlap_arg, history_arg, NULL);
        fprintf(stderr, "[Child Error] execl failed for %s: %s\n", bin_path, strerror(errno));
        _exit(127);
    }

    close(pipe_to[0]);
    close(pipe_from[1]);
    b->pid = pid;
    b->to_nv_fd = pipe_to[1];
    b->from_nv_fd = pipe_from[0];
    b->running = true;

    int err = pthread_create(&b->thread, NULL,
                             is_offline ? nvidia_offline_reader_thread : nvidia_online_reader_thread, b);
    if (err) {
        fprintf(stderr, "Cannot start NVIDIA reader: %s\n", strerror(err));
        close(b->to_nv_fd);
        close(b->from_nv_fd);
        waitpid(b->pid, NULL, 0);
        return false;
    }
    printf("[DUT-Main] Nvidia ODE Neural Dereverb Active (T%d, overlap=%dms, history=%dms, stride=%dms): bin=%s model=%s (core_mask=%d, dry_gain=%.3f)\n",
           g_cfg.nvidia_frames, g_cfg.nvidia_overlap_ms, g_cfg.nvidia_history_ms,
           8 * (g_cfg.nvidia_frames - 1) - g_cfg.nvidia_history_ms - g_cfg.nvidia_overlap_ms,
           bin_path, model_path, core_mask, dry_gain);
    printf("[DUT-Main] Post-NVIDIA AGC: %s\n", g_cfg.bypass_post_nvidia_agc ? "bypassed" : "enabled");
    return true;
}

static void nvidia_bridge_stop(NvidiaBridge *b) {
    if (!b->running && b->pid <= 0) return;
    if (b->to_nv_fd >= 0) {
        close(b->to_nv_fd);
        b->to_nv_fd = -1;
    }
    if (b->thread) {
        pthread_join(b->thread, NULL);
        b->thread = 0;
    }
    if (b->from_nv_fd >= 0) {
        close(b->from_nv_fd);
        b->from_nv_fd = -1;
    }
    if (b->pid > 0) {
        int status;
        waitpid(b->pid, &status, 0);
        b->pid = 0;
        if(!WIFEXITED(status) || WEXITSTATUS(status)!=0) {
            fprintf(stderr,"NVIDIA worker failed\n"); exit(1);
        }
    }
    free(b->playback);
    b->playback = NULL;
    if(b->lag_count) {
        size_t n=b->lag_count<65536?b->lag_count:65536;
        qsort(b->lag_ms,n,sizeof(double),cmp_lag);
        fprintf(stderr,"{\"output_samples\":%llu,\"availability_p95_ms\":%.3f,\"availability_max_ms\":%.3f,\"order\":\"%s\"}\n",
            (unsigned long long)b->out_wav->file->total_samples_per_channel,b->lag_ms[(size_t)(.95*(n-1))],b->max_lag_ms,
            g_cfg.post_nvidia_dpdfnet ? "dpdf-nvidia-dpdf" : (b->post_denoiser ? "nvidia-dpdf" : "dpdf-nvidia"));
    }
    b->running = false;
}

static int dut_dsp_init(DUTDspState *st, int num_mics, int selected_mic_idx,
                        bool enable_aec, AnsBackend ans_backend,
                        bool enable_gtcrn, const char *gtcrn_model_override,
                        const char *dfnet_model_override,
                        float dfnet_atten_lim, float dfnet_pf_beta,
                        const char *dpdfnet_model_override, int dpdfnet_threads,
                        bool debug_transient,
                        bool enable_dereverb, float dereverb_floor,
                        bool enable_wpe, int wpe_taps, int wpe_delay,
                        float wpe_alpha, float wpe_floor,
                        float agc_target_db, float agc_max_boost_db,
                        bool enable_input_hpf, float hpf_cutoff_hz) {
    memset(st, 0, sizeof(*st));
    st->num_mics = num_mics;
    st->selected_mic_idx = selected_mic_idx;
    st->auto_select_mic = (selected_mic_idx == AUTO_SELECT_MIC);
    if (st->auto_select_mic) {
        /* Keep the whole array until the decision is made, then lock the winner. */
        st->selected_mic_idx = -1;
        for (int m = 0; m < MAX_MIC_CHANNELS; ++m) {
            st->asel_hi[m] = 1e-12;
            st->asel_lo[m] = 1e-12;
        }
    }
    st->enable_aec = enable_aec;
    st->debug_transient = debug_transient;
    st->agc_target_db = agc_target_db;
    st->agc_max_boost_db = agc_max_boost_db;
    st->smooth_gate = 0.05f;
    st->near_noise_energy = 1.0e-8;

    /* 0. Array Input High-Pass Filter (cuts 50Hz hum & structural vibration on mics & reference) */
    st->enable_input_hpf = enable_input_hpf && (hpf_cutoff_hz > 10.0f);
    if (st->enable_input_hpf) {
        for (int m = 0; m < MAX_MIC_CHANNELS; ++m) {
            mic_hpf_init(&st->mic_hpf[m], hpf_cutoff_hz, (float)P2P_SAMPLE_RATE);
        }
        mic_hpf_init(&st->ref_hpf, hpf_cutoff_hz, (float)P2P_SAMPLE_RATE);
        printf("[DUT-Main] Array Input HPF Active: %.1f Hz (2nd-order Butterworth, suppresses 50Hz hum)\n",
               hpf_cutoff_hz);
    } else {
        printf("[DUT-Main] Array Input HPF: [DISABLED]\n");
    }

    /* 1. WebRTC VAD: Mode 3 for active-echo DT guard, Mode 1 for quiet pure-near-end speech */
    st->vad = WebRtcVad_Create();
    if (!st->vad || WebRtcVad_Init(st->vad) != 0 || WebRtcVad_set_mode(st->vad, 3) != 0) {
        fprintf(stderr, "[Warning] WebRTC VAD init failed\n");
    }
    st->vad_near = WebRtcVad_Create();
    if (!st->vad_near || WebRtcVad_Init(st->vad_near) != 0 || WebRtcVad_set_mode(st->vad_near, 1) != 0) {
        fprintf(stderr, "[Warning] WebRTC near-end VAD init failed\n");
    }

    /* 2. Linear AEC for each microphone */
    LinearAECConfig aec_cfg;
    LinearAEC_GetDefaultConfig(&aec_cfg);
    aec_cfg.sample_rate = P2P_SAMPLE_RATE;
    aec_cfg.num_partitions = 8;
    aec_cfg.step_size = 0.25f;
    for (int m = 0; m < num_mics; ++m) {
        LinearAEC_Init(&st->aec[m], &aec_cfg);
    }

    /* 3. Causal Streaming Neural Speech Denoiser (DeepFilterNet 3 or GTCRN) */
#ifdef AUDIO3A_OPTIONAL_DENOISERS
    bool try_dfnet3 = (ans_backend == ANS_BACKEND_DFNET3 || ans_backend == ANS_BACKEND_AUTO);
    if (try_dfnet3) {
        char df_path[512];
        if (resolve_dfnet_model_path(dfnet_model_override, df_path, sizeof(df_path))) {
            if (DFNet3ANS_Init(&st->dfnet3, df_path, dfnet_atten_lim, dfnet_pf_beta) == 0) {
                st->use_dfnet3 = true;
                printf("[DUT-Main] Streaming DeepFilterNet 3 ANS Active (16k<->48k Bridge): %s (atten=%.0fdB, pf=%.3f)\n",
                       df_path, dfnet_atten_lim, dfnet_pf_beta);
            } else {
                fprintf(stderr, "[Warning] Failed to initialize DeepFilterNet 3 from %s; falling back.\n", df_path);
            }
        } else if (ans_backend == ANS_BACKEND_DFNET3) {
            fprintf(stderr, "[Warning] DeepFilterNet3_onnx.tar.gz not found; falling back.\n");
        }
    }

#else
    if (ans_backend == ANS_BACKEND_DFNET3 || ans_backend == ANS_BACKEND_GTCRN) {
        fprintf(stderr, "This build supports --ans dpdfnet or rnnoise; optional backends are disabled.\n");
        exit(2);
    }
    (void)dfnet_model_override; (void)dfnet_atten_lim; (void)dfnet_pf_beta;
    (void)gtcrn_model_override; (void)enable_gtcrn;
#endif
    bool try_dpdfnet = (!st->use_dfnet3 && ans_backend == ANS_BACKEND_DPDFNET);
    if (try_dpdfnet) {
        char dp_path[512];
        if (resolve_dpdfnet_model_path(dpdfnet_model_override, dp_path, sizeof(dp_path))) {
            if (DPDFNetANS_Init(&st->dpdfnet, dp_path, dpdfnet_threads) == 0) {
                st->use_dpdfnet = true;
                if (g_cfg.dev2_v14) DPDFNetANS_SetPreGain(&st->dpdfnet, 2.5f);
                if (g_cfg.post_nvidia_dpdfnet && DPDFNetANS_Init(&st->polish, dp_path, 1) != 0) {
                    fprintf(stderr, "Failed to open independent post-NVIDIA DPDFNet2 session\n");
                    return -1;
                }
                /* CEVA's offline spectrum blend, using the four-hop input
                 * history for streaming. Equal weights at all frequencies. */
                if (isfinite(g_cfg.first_limit_db)) {
                    float db = g_cfg.first_limit_db;
                    DPDFNetANS_SetBandAttenLimitDB(&st->dpdfnet, db, db, 2000.0f);
                    printf("[DUT-Main] First DPDFNet2 full-band limit %.2f dB\n", db);
                }
                if (isfinite(g_cfg.post_limit_db)) {
                    float db = g_cfg.post_limit_db;
                    DPDFNetANS_SetBandAttenLimitDB(&st->polish, db, db, 2000.0f);
                    printf("[DUT-Main] Second DPDFNet2 full-band limit %.2f dB\n", db);
                }
                if (g_cfg.protect_weak) {
                    DPDFNetANS_EnableSpeechProtection(&st->polish);
                    printf("[DUT-Main] Post-ANS weak speech protection enabled\n");
                    if (g_cfg.protect_array) printf("[DUT-Main] 8-mic adaptive recovery enabled\n");
                }
                if (g_cfg.post_dpdfnet_atten_db > 0.0f) {
                    DPDFNetANS_SetBandAttenLimitDB(&st->polish, 4.0f, g_cfg.post_dpdfnet_atten_db, 2000.0f);
                    printf("[DUT-Main] Aligned post-ANS dry weights: -4 / -%.1f dB\n", g_cfg.post_dpdfnet_atten_db);
                }
                printf("[DUT-Main] Streaming DPDFNet ANS Active (%dT, 10ms FIFO Bridge): %s\n",
                       dpdfnet_threads > 0 ? dpdfnet_threads : 1, dp_path);
            } else {
                fprintf(stderr, "[Warning] Failed to initialize DPDFNet from %s; falling back.\n", dp_path);
            }
        } else {
            fprintf(stderr, "[Warning] DPDFNet ONNX model not found; falling back.\n");
        }
    }

#ifdef AUDIO3A_OPTIONAL_DENOISERS
    bool try_gtcrn = (!st->use_dfnet3 && !st->use_dpdfnet && ans_backend != ANS_BACKEND_RNNOISE && enable_gtcrn);
    if (try_gtcrn) {
        char model_path[512];
        if (resolve_gtcrn_model_path(gtcrn_model_override, model_path, sizeof(model_path))) {
            SherpaOnnxOnlineSpeechDenoiserConfig sd_cfg;
            memset(&sd_cfg, 0, sizeof(sd_cfg));
            sd_cfg.model.gtcrn.model = model_path;
            sd_cfg.model.num_threads = 1;
            sd_cfg.model.provider = "cpu";
            sd_cfg.model.debug = 0;
            st->gtcrn = SherpaOnnxCreateOnlineSpeechDenoiser(&sd_cfg);
            if (st->gtcrn) {
                /* Pre-warm ONNX Runtime arena and thread state BEFORE opening ALSA streams */
                float zero_pcm[P2P_FRAME_SAMPLES] = {0};
                for (int w = 0; w < 10; ++w) {
                    const SherpaOnnxDenoisedAudio *wu =
                        SherpaOnnxOnlineSpeechDenoiserRun(st->gtcrn, zero_pcm, P2P_FRAME_SAMPLES, P2P_SAMPLE_RATE);
                    if (wu) SherpaOnnxDestroyDenoisedAudio(wu);
                }
                SherpaOnnxOnlineSpeechDenoiserReset(st->gtcrn);
                printf("[DUT-Main] Streaming Online GTCRN ANS Active (Warmed, 1T): %s (shift=%d @ %dHz)\n",
                       model_path,
                       SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(st->gtcrn),
                       SherpaOnnxOnlineSpeechDenoiserGetSampleRate(st->gtcrn));
            } else {
                fprintf(stderr, "[Warning] Failed to create GTCRN denoiser from %s; falling back to RNNoise+Crossover.\n",
                        model_path);
            }
        } else {
            fprintf(stderr, "[Warning] gtcrn_simple.onnx not found; falling back to RNNoise+Crossover.\n");
        }
    } else if (ans_backend == ANS_BACKEND_RNNOISE || (!st->use_dfnet3 && !st->use_dpdfnet && !enable_gtcrn)) {
        printf("[DUT-Main] Neural post-ANS set to RNNoise fallback.\n");
    }

#endif

    /* 4. Neural RES (+ RNNoise fallback ANS only when DFNet3/DPDFNet/GTCRN are inactive) */
    NeuralConfig neural_cfg;
    NeuralRESANS_GetDefaultConfig(&neural_cfg);
    neural_cfg.min_gain_linear = 0.005f; /* -46dB deep silence floor */
    neural_cfg.res_aggressiveness = 1.25f;
    neural_cfg.ans_aggressiveness = 1.5f;
    neural_cfg.enable_neural_ans = (!st->use_dfnet3 && !st->use_dpdfnet && st->gtcrn == NULL);
    neural_cfg.enable_neural_res = true;
    if (NeuralRESANS_Init(&st->neural_engine, &neural_cfg) != 0) {
        fprintf(stderr, "[Error] Failed to initialize Neural RES engine!\n");
        return -1;
    }
    printf("[DUT-Main] Neural AI RES Engine initialized (%s)\n",
           st->use_dfnet3 ? "RES only; DeepFilterNet 3 handles ANS"
                          : (st->use_dpdfnet ? "RES only; DPDFNet handles ANS"
                                             : (st->gtcrn ? "RES only; GTCRN handles ANS" : "Deep GRU + RNNoise ANS fallback")));

    /* 5. Two-Stage Adaptive AGC:
     *    - Pre-ANS AGC lifts quiet far-field PDM speech into DFNet3/DPDFNet/GTCRN working band (-21 dBFS)
     *    - Post-ANS AGC runs on denoised speech (zero noise bias) to lock 1m~5m output to target dBFS
     */
    bool has_post_ans = (st->use_dfnet3 || st->use_dpdfnet || st->gtcrn != NULL);
    AGCConfig agc_cfg;
    AdaptiveAGC_GetDefaultConfig(&agc_cfg);
    agc_cfg.target_level_rms = has_post_ans ? 0.0891f : powf(10.0f, st->agc_target_db / 20.0f);
    agc_cfg.max_gain_db = has_post_ans ? fminf(18.0f, st->agc_max_boost_db) : st->agc_max_boost_db;
    agc_cfg.min_gain_db = -12.0f;
    agc_cfg.noise_gate_threshold = 0.00008f; /* ~-82 dBFS for low-level voiced frames */
    agc_cfg.attack_time_ms = 10.0f;
    agc_cfg.release_time_ms = 220.0f;
    agc_cfg.silence_standby_gain = has_post_ans ? 2.5f : 1.0f; /* +8 dB far-field readiness pre-ANS only */
    /* Keep reverb tails and background below the speech lift. Without this the
     * AGC applies its full speech gain to inter-word frames, which is what makes
     * the "ghost noise" audible (measured 0.8-4.2 dB MORE gain on non-speech). */
    agc_cfg.expand_range_db = 18.0f;
    agc_cfg.expand_ratio = 1.0f;
    agc_cfg.expand_max_cut_db = 18.0f;
    AdaptiveAGC_Init(&st->agc, &agc_cfg, P2P_SAMPLE_RATE);

    AGCConfig post_agc_cfg;
    AdaptiveAGC_GetDefaultConfig(&post_agc_cfg);
    post_agc_cfg.target_level_rms = powf(10.0f, st->agc_target_db / 20.0f);
    post_agc_cfg.max_gain_db = has_post_ans ? fmaxf(0.0f, st->agc_max_boost_db - 18.0f) : 0.0f;
    post_agc_cfg.min_gain_db = -12.0f;
    post_agc_cfg.noise_gate_threshold = 0.0003f; /* ~-70 dBFS after denoising */
    post_agc_cfg.attack_time_ms = 10.0f;
    post_agc_cfg.release_time_ms = 280.0f;
    post_agc_cfg.silence_standby_gain = 1.0f; /* Keep post-ANS silence floor deep black (<-85 dBFS) */
    post_agc_cfg.enable_eq = false; /* Pre-AGC already applied 85Hz HPF + presence EQ */
    post_agc_cfg.enable_limiter = true;
    AdaptiveAGC_Init(&st->post_agc, &post_agc_cfg, P2P_SAMPLE_RATE);

    if (g_cfg.dev2_v14) {
        printf("[DUT-Main] Single smooth output AGC (-16.8 dBFS), pre/post ANS AGC bypassed\n");
    } else {
        printf("[DUT-Main] Calibrated AGC Initialized: Target=%.1f dBFS, TotalMaxBoost=+%.1f dB (%s)\n",
               st->agc_target_db, st->agc_max_boost_db,
               has_post_ans ? "Two-Stage Pre+Post ANS" : "Single-Stage Pre");
    }

    /* 6. Harmonic-Preserving 2.2 kHz Transient Crossover Filter (post-AGC, pre-GTCRN) */
    TransientCrossover_Init(&st->post_tc, (float)P2P_SAMPLE_RATE, 2200.0f, 5.45f, 0.18f);
    st->post_tc.hold_duration = 4;
    st->post_tc.min_hp_gain = 0.08f;
    printf("[DUT-Main] 2.2kHz transient crossover: %s\n", g_cfg.dev2_v14 ? "bypassed" : "active");

    /* 7. Multi-Channel Online RLS-WPE + Spatial Dereverberation */
    if (g_cfg.mvdr_wpe) {
        st->mvdr = Dev2MVDR_Create();
        if (!st->mvdr) return -1;
    }
    st->enable_wpe = enable_wpe;
    if (st->enable_wpe && st->num_mics >= 2) {
        OnlineWpeConfig wpe_cfg;
        OnlineWpe_DefaultConfig(&wpe_cfg, st->mvdr ? 1 : st->num_mics);
        if (wpe_taps > 0) wpe_cfg.taps = wpe_taps;
        if (wpe_delay > 0) wpe_cfg.delay = wpe_delay;
        if (wpe_alpha > 0.0f) wpe_cfg.alpha = wpe_alpha;
        if (wpe_floor > 0.0f) wpe_cfg.power_floor = wpe_floor;
        if (OnlineWpe_Init(&st->wpe, &wpe_cfg) == 0) {
            printf("[DUT-Main] %d-Mic Online RLS-WPE Active (T=%d, D=%d, alpha=%.3f, floor=%.1e)\n",
                   st->wpe.config.num_mics, st->wpe.config.taps, st->wpe.config.delay,
                   st->wpe.config.alpha, st->wpe.config.power_floor);
        } else {
            if (st->mvdr || g_cfg.protect_array) return -1;
            fprintf(stderr, "[Warning] Failed to initialize OnlineWpe; disabling WPE.\n");
            st->enable_wpe = false;
        }
    } else {
        st->enable_wpe = false;
    }

    st->enable_dereverb = enable_dereverb;
    st->last_coherence = 1.0f;
    if (st->enable_dereverb && st->num_mics >= 2 && st->selected_mic_idx < 0) {
        SpatialDereverbConfig dr_cfg;
        dr_cfg.sample_rate = P2P_SAMPLE_RATE;
        dr_cfg.num_mics = st->num_mics;
        dr_cfg.min_gain = dereverb_floor > 0.0f ? dereverb_floor : 0.25f;
        dr_cfg.smooth_alpha_rise = 0.50f;
        dr_cfg.smooth_alpha_decay = 0.82f;
        dr_cfg.enabled = true;
        if (SpatialDereverb_Init(&st->dereverb, &dr_cfg) == 0) {
            printf("[DUT-Main] %d-Mic Blind Spatial Dereverberation Active (Floor=%.2f, DOA-free)\n",
                   st->num_mics, dr_cfg.min_gain);
        } else {
            st->enable_dereverb = false;
        }
    } else {
        st->enable_dereverb = false;
    }

    return 0;
}

static void dut_dsp_destroy(DUTDspState *st) {
    Dev2MVDR_Destroy(st->mvdr);
    st->mvdr = NULL;
    DPDFNetANS_Destroy(&st->polish);
    if (st->enable_wpe) {
        OnlineWpe_Destroy(&st->wpe);
        st->enable_wpe = false;
    }
    if (st->enable_dereverb) {
        SpatialDereverb_Reset(&st->dereverb);
    }
    if (st->use_dfnet3) {
#ifdef AUDIO3A_OPTIONAL_DENOISERS
        DFNet3ANS_Destroy(&st->dfnet3);
#endif
        st->use_dfnet3 = false;
    }
    if (st->use_dpdfnet) {
        DPDFNetANS_Destroy(&st->dpdfnet);
        st->use_dpdfnet = false;
    }
    if (st->gtcrn) {
#ifdef AUDIO3A_OPTIONAL_DENOISERS
        SherpaOnnxDestroyOnlineSpeechDenoiser(st->gtcrn);
#endif
        st->gtcrn = NULL;
    }
    NeuralRESANS_Destroy(&st->neural_engine);
    if (st->vad) {
        WebRtcVad_Free(st->vad);
        st->vad = NULL;
    }
    if (st->vad_near) {
        WebRtcVad_Free(st->vad_near);
        st->vad_near = NULL;
    }
}

/* Both stateful detectors must consume each 10 ms block once, even when
 * an earlier block in this 16 ms call already contained speech. */
static void detect_speech(DUTDspState *st, const int16_t *pcm, bool *active, bool *near) {
    *active = *near = false;
    for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
        st->vad_pending[st->vad_fill++] = pcm[i];
        if (st->vad_fill == 160) {
            if (st->vad && WebRtcVad_Process(st->vad, P2P_SAMPLE_RATE, st->vad_pending, 160) == 1)
                *active = true;
            if (st->vad_near && WebRtcVad_Process(st->vad_near, P2P_SAMPLE_RATE, st->vad_pending, 160) == 1)
                *near = true;
            st->vad_fill = 0;
        }
    }
}

static int spatial_delay_frames(const DUTDspState *st) {
    return (int)st->enable_wpe + (st->mvdr != NULL) + (st->enable_dereverb && st->selected_mic_idx < 0);
}

static void beam_then_wpe(DUTDspState *st, const int16_t *const channels[8], int16_t *mono) {
    Dev2MVDR_Process(st->mvdr, channels, mono);
    /* With v14, 03 is the beam and 04 is its one-channel WPE output. */
    stage_dump_write(STAGE_03_WPE, mono, P2P_FRAME_SAMPLES);
    const int16_t *in[] = {mono};
    int16_t *out[] = {mono};
    OnlineWpe_ProcessInt16(&st->wpe, in, out);
}

/* Power of the mean divided by mean channel power. A short smoothed
 * difference discounts rumble. Off-axis speech may also be incoherent, so
 * this adjusts the recovery weight only, never the speech decision. */
static float array_support(const int16_t ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES]) {
    double shared = 0.0, total = 0.0;
    for (int i = 4; i < P2P_FRAME_SAMPLES; ++i) {
        double sum = 0.0;
        for (int m = 0; m < 8; ++m) {
            const int16_t *x = ch[m] + i;
            double v = x[0] + 2*x[-1] - 2*x[-3] - x[-4];
            sum += v;
            total += v*v;
        }
        shared += sum*sum;
    }
    return (float)(shared / (8.0 * total + 1.0));
}

static void dut_dsp_process_frame(DUTDspState *st,
                                  int16_t mic_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES],
                                  const int16_t ref_signal[P2P_FRAME_SAMPLES],
                                  int16_t aec_error_fused[P2P_FRAME_SAMPLES],
                                  int16_t clean_out[P2P_FRAME_SAMPLES]) {
    int16_t ref_delayed[P2P_FRAME_SAMPLES];
    int16_t aec_error_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES];
    int16_t echo_est_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES];
    int16_t echo_est_fused[P2P_FRAME_SAMPLES];

    delay_line_step(&g_ref_delay_line, ref_signal, ref_delayed, g_cfg.delay_frames);
    st->e_ref_sum = 0.0;

    /* 0. Array Input High-Pass Filtering (removes 50Hz electrical hum & mechanical vibration) */
    if (st->enable_input_hpf) {
        for (int m = 0; m < st->num_mics; ++m) {
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                float filtered = mic_hpf_process(&st->mic_hpf[m], (float)mic_ch[m][i]);
                if (filtered > 32767.0f) filtered = 32767.0f;
                else if (filtered < -32768.0f) filtered = -32768.0f;
                mic_ch[m][i] = (int16_t)filtered;
            }
        }
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            float filtered = mic_hpf_process(&st->ref_hpf, (float)ref_delayed[i]);
            if (filtered > 32767.0f) filtered = 32767.0f;
            else if (filtered < -32768.0f) filtered = -32768.0f;
            ref_delayed[i] = (int16_t)filtered;
        }
    }

    if (st->enable_aec) {
        /* 1. Multi-AEC: independently cancel echo on each mic to preserve phase */
        for (int m = 0; m < st->num_mics; ++m) {
            /* During startup the adaptive path is still the output. Reduce
             * its learning rate if speech is detected on top of playback. */
            bool early_overlap = st->aec[m].convergence_frames < AEC_CONVERGENCE_FRAMES &&
                                 st->ref_energy_env >= 0.02 && st->hangover_counter > 0;
            st->aec[m].config.step_size = early_overlap ? 0.035f : 0.25f;
            LinearAEC_ProcessInt16(&st->aec[m], mic_ch[m], ref_delayed, aec_error_ch[m], echo_est_ch[m]);
        }
        stage_dump_write_ch_avg(STAGE_02_LINEAR_AEC, aec_error_ch, st->num_mics);

        if (g_cfg.protect_array) {
            /* Match the one-frame delay of WPE and one frame of RES. */
            DPDFNetANS_SetArraySupport(&st->dpdfnet, st->array_support[0]);
            st->array_support[0] = st->array_support[1];
            st->array_support[1] = array_support(aec_error_ch);
        }

        /* 1b. Multi-channel Online RLS-WPE dereverberation before spatial fusion.
         *     Runs on all mics even in single-mic mode: the other channels still
         *     provide the prediction context, only the output channel is selected. */
        auto_select_update(st, mic_ch);
        if (!st->mvdr && st->enable_wpe && st->num_mics >= 2) {
            const int16_t *wpe_in[MAX_MIC_CHANNELS];
            int16_t *wpe_out[MAX_MIC_CHANNELS];
            for (int m = 0; m < st->num_mics; ++m) {
                wpe_in[m] = aec_error_ch[m];
                wpe_out[m] = aec_error_ch[m];
            }
            OnlineWpe_ProcessInt16(&st->wpe, wpe_in, wpe_out);
        }
        if (!st->mvdr) stage_dump_write_ch_avg(STAGE_03_WPE, aec_error_ch, st->num_mics);

        /* 2. Broadside Beamforming & Spatial Dereverberation across linear residual channels */
        double mic_fused_energy = 0.0;
        if (st->selected_mic_idx >= 0 && st->selected_mic_idx < st->num_mics) {
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                aec_error_fused[i] = aec_error_ch[st->selected_mic_idx][i];
                echo_est_fused[i] = echo_est_ch[st->selected_mic_idx][i];
                float mf = mic_ch[st->selected_mic_idx][i] / 32768.0f;
                mic_fused_energy += mf * mf;
            }
        } else if (st->enable_dereverb && st->num_mics >= 2) {
            const int16_t *err_ptrs[MAX_MIC_CHANNELS];
            for (int m = 0; m < st->num_mics; ++m) {
                err_ptrs[m] = aec_error_ch[m];
            }
            st->last_coherence = SpatialDereverb_ProcessInt16(&st->dereverb, err_ptrs, aec_error_fused);

            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                int32_t est_sum = 0;
                int32_t mic_sum = 0;
                for (int m = 0; m < st->num_mics; ++m) {
                    est_sum += echo_est_ch[m][i];
                    mic_sum += mic_ch[m][i];
                }
                echo_est_fused[i] = (int16_t)(est_sum / st->num_mics);
                float mf = (mic_sum / st->num_mics) / 32768.0f;
                mic_fused_energy += mf * mf;
            }
        } else {
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                int32_t err_sum = 0;
                int32_t est_sum = 0;
                int32_t mic_sum = 0;
                for (int m = 0; m < st->num_mics; ++m) {
                    err_sum += aec_error_ch[m][i];
                    est_sum += echo_est_ch[m][i];
                    mic_sum += mic_ch[m][i];
                }
                aec_error_fused[i] = (int16_t)(err_sum / st->num_mics);
                echo_est_fused[i] = (int16_t)(est_sum / st->num_mics);
                float mf = (mic_sum / st->num_mics) / 32768.0f;
                mic_fused_energy += mf * mf;
            }
        }

        /* MVDR can steer at residual playback. Keep a second, unsteered
         * energy check in the same units as the near-end HPF. Delay this
         * scalar with the echo evidence, never the audio sent to WPE. */
        double mean_residual = 0.0;
        if (st->mvdr) {
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                float x = aec_error_fused[i] / 32768.0f;
                float y = 0.96f * (st->mean_hpf_y + x - st->mean_hpf_x);
                st->mean_hpf_x = x;
                st->mean_hpf_y = y;
                mean_residual += y * y;
            }
            mean_residual /= P2P_FRAME_SAMPLES;
            const int16_t *channels[8];
            for (int m = 0; m < 8; ++m) channels[m] = aec_error_ch[m];
            beam_then_wpe(st, channels, aec_error_fused);
        }

        /* Compare the residual with the acoustic echo at the microphones,
         * not with the (potentially much louder) digital playback reference. */
        int near_votes = 0;
        for (int m = 0; m < st->num_mics; ++m) {
            const LinearAEC *aec = &st->aec[m];
            if (aec->fg_valid && aec->error_energy > 0.25f * aec->near_energy)
                ++near_votes;
        }
        int delay = spatial_delay_frames(st);
        for (int k = 0; k < delay; ++k) {
            int16_t prev[P2P_FRAME_SAMPLES];
            memcpy(prev, st->echo_history[k].estimate, sizeof(prev));
            memcpy(st->echo_history[k].estimate, echo_est_fused, sizeof(prev));
            memcpy(echo_est_fused, prev, sizeof(prev));
            memcpy(prev, st->echo_history[k].reference, sizeof(prev));
            memcpy(st->echo_history[k].reference, ref_delayed, sizeof(prev));
            memcpy(ref_delayed, prev, sizeof(prev));
            double energy = st->echo_history[k].mic_energy;
            st->echo_history[k].mic_energy = mic_fused_energy;
            mic_fused_energy = energy;
            double prev_mean = st->echo_history[k].mean_residual;
            st->echo_history[k].mean_residual = mean_residual;
            mean_residual = prev_mean;
            int votes = st->echo_history[k].near_votes;
            st->echo_history[k].near_votes = near_votes;
            near_votes = votes;
        }
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            float r = ref_delayed[i] / 32768.0f;
            st->e_ref_sum += r * r;
        }

        double err_fused_energy = 0.0;
        double err_hpf_energy = 0.0;
        int16_t vad_hpf[P2P_FRAME_SAMPLES];
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            float e = aec_error_fused[i] / 32768.0f;
            err_fused_energy += e * e;

            /* Strip DC & <100 Hz fan/mic hum before VAD & near-end SNR check */
            float x = (float)aec_error_fused[i];
            float y = 0.96f * (st->vad_hpf_y + x - st->vad_hpf_x);
            st->vad_hpf_x = x;
            st->vad_hpf_y = y;
            float clamped = y;
            if (clamped > 32767.0f) clamped = 32767.0f;
            else if (clamped < -32768.0f) clamped = -32768.0f;
            vad_hpf[i] = (int16_t)clamped;
            float eh = clamped / 32768.0f;
            err_hpf_energy += eh * eh;
        }
        err_fused_energy /= (double)P2P_FRAME_SAMPLES;
        err_hpf_energy /= (double)P2P_FRAME_SAMPLES;

        bool was_far_active = st->ref_energy_env >= 0.02;
        st->ref_energy_env = fmax(st->e_ref_sum, st->ref_energy_env * 0.85);
        /* Boost only the classifier input. A decaying peak preserves the
         * level of gaps relative to voiced frames. Energy tests stay unscaled. */
        st->vad_peak_energy = fmax(err_hpf_energy, st->vad_peak_energy * 0.98);
        if (st->ref_energy_env < 0.02 && st->vad_peak_energy < 4.0e-4) {
            float scale = fminf(128.0f, 0.02f / sqrtf((float)st->vad_peak_energy + 1e-12f));
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i)
                vad_hpf[i] = (int16_t)(vad_hpf[i] * scale);
        }
        bool is_vad_active, is_vad_near;
        detect_speech(st, vad_hpf, &is_vad_active, &is_vad_near);

        if (st->ref_energy_env < 0.02) {
            if (st->frame_idx < 25) {
                if (!is_vad_near) {
                    st->near_noise_energy = 0.80 * st->near_noise_energy + 0.20 * err_hpf_energy;
                }
            } else if (err_hpf_energy < st->near_noise_energy) {
                st->near_noise_energy = 0.85 * st->near_noise_energy + 0.15 * err_hpf_energy;
            } else if (!is_vad_near) {
                st->near_noise_energy = 0.98 * st->near_noise_energy + 0.02 * err_hpf_energy;
            } else {
                st->near_noise_energy = 0.999 * st->near_noise_energy + 0.001 * err_hpf_energy;
            }
        }

        /* An echo tail can momentarily exceed the current microphone level.
         * Compare against a decaying peak instead of just that quiet frame. */
        st->mic_power_env = fmax(mic_fused_energy, 0.8 * st->mic_power_env);
        bool far_active = st->ref_energy_env >= 0.02;
        if (was_far_active != far_active) st->dt_onset_streak = 0;
        double overlap_threshold = fmax(1.6e-5, 2.0 * st->near_noise_energy);
        bool candidate;
        if (!far_active) {
            double onset_energy = fmax(2.0e-9, st->near_noise_energy * 2.0);
            candidate = is_vad_near && err_hpf_energy > onset_energy;
        } else {
            /* Require support from multiple converged cancellers and the
             * fused residual. Avoid opening on a loud, well-cancelled echo. */
            int quorum = (st->num_mics + 1) / 2;
            candidate = (is_vad_active || is_vad_near) && near_votes >= quorum &&
                        err_hpf_energy > overlap_threshold &&
                        (!st->mvdr || mean_residual > overlap_threshold) &&
                        err_fused_energy * P2P_FRAME_SAMPLES > 0.12 * st->mic_power_env;
        }
        if (!candidate) st->dt_onset_streak = 0;
        else if (st->dt_onset_streak < 3) ++st->dt_onset_streak;
        bool is_dt_onset = st->dt_onset_streak >= (far_active ? 3 : 2);

        /* VAD/DTD onset guard for high-crest impulses (leave spectrum intact for post-AGC crossover) */
        float pk_fused = 0.0f;
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            float v = fabsf((float)aec_error_fused[i] / 32768.0f);
            if (v > pk_fused) pk_fused = v;
        }
        float cr_fused = pk_fused / (sqrtf((float)err_fused_energy) + 1e-6f);
        bool is_transient_hit = (cr_fused > 5.0f && pk_fused > 0.06f);
        if (st->debug_transient && is_transient_hit) {
            printf("[Transient-Pre] t=%.2fs cr=%.2f pk=%.3f\n", st->frame_idx * 0.016f, cr_fused, pk_fused);
        }

        /* Quiet playback gaps can trigger the sensitive near-only VAD.
         * Give overlap its own expiry: a near-only hold cannot by itself
         * open the return path when playback starts or resumes. Keep a
         * preceding local word if its unscaled level supports double-talk. */
        bool onset = is_dt_onset && !is_transient_hit;
        if (st->overlap_hold > 0) --st->overlap_hold;
        if (far_active) {
            if (onset) st->overlap_hold = FAR_HANGOVER_FRAMES;
            st->hangover_counter = st->overlap_hold;
            if (!was_far_active && !st->overlap_hold)
                NeuralRESANS_ClearSpeechGain(&st->neural_engine);
        } else {
            bool continuing = st->hangover_counter > 0 && is_vad_near && !is_transient_hit &&
                              err_hpf_energy > fmax(5.0e-9, st->near_noise_energy * 1.5);
            if (onset || continuing) {
                st->hangover_counter = HANGOVER_FRAMES_MAX;
                /* With playback quiet, an established local voice needs
                 * 6 dB above noise and -60 dBFS. Use the higher threshold
                 * for new speech in the presence of echo. */
                if (err_hpf_energy > fmax(1.0e-6, 4.0 * st->near_noise_energy))
                    st->overlap_hold = FAR_HANGOVER_FRAMES;
            } else if (st->hangover_counter > 0) {
                --st->hangover_counter;
            }
        }

        /* 4. Neural RES (+ RNNoise fallback only if GTCRN inactive) */
        stage_dump_write(STAGE_04_SPATIAL_FUSION, aec_error_fused, P2P_FRAME_SAMPLES);
        NeuralRESANS_SetVAD(&st->neural_engine, (st->hangover_counter > 0) ? 1 : 0);
        st->neural_engine.config.res_aggressiveness = (far_active && st->hangover_counter > 0) ? 0.16f : 1.25f;
        NeuralRESANS_ProcessInt16(&st->neural_engine, aec_error_fused, echo_est_fused, ref_delayed, clean_out);
        stage_dump_write(STAGE_05_NEURAL_RES, clean_out, P2P_FRAME_SAMPLES);
    } else {
        /* Bypass AEC */
        const int16_t *arr_ptrs[MAX_MIC_CHANNELS];
        int16_t wpe_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES];
        stage_dump_write_ch_avg(STAGE_02_LINEAR_AEC, mic_ch, st->num_mics);
        auto_select_update(st, mic_ch);
        if (!st->mvdr && st->enable_wpe && st->num_mics >= 2) {
            const int16_t *wpe_in[MAX_MIC_CHANNELS];
            int16_t *wpe_out[MAX_MIC_CHANNELS];
            for (int m = 0; m < st->num_mics; ++m) {
                wpe_in[m] = mic_ch[m];
                wpe_out[m] = wpe_ch[m];
                arr_ptrs[m] = wpe_ch[m];
            }
            OnlineWpe_ProcessInt16(&st->wpe, wpe_in, wpe_out);
            stage_dump_write_ch_avg(STAGE_03_WPE, wpe_ch, st->num_mics);
        } else {
            for (int m = 0; m < st->num_mics; ++m) {
                arr_ptrs[m] = mic_ch[m];
            }
            if (!st->mvdr) stage_dump_write_ch_avg(STAGE_03_WPE, mic_ch, st->num_mics);
        }

        if (st->selected_mic_idx >= 0 && st->selected_mic_idx < st->num_mics) {
            /* arr_ptrs already points at the WPE output when WPE is active */
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i)
                aec_error_fused[i] = arr_ptrs[st->selected_mic_idx][i];
        } else if (st->mvdr) {
            beam_then_wpe(st, arr_ptrs, aec_error_fused);
        } else if (st->enable_dereverb && st->num_mics >= 2) {
            st->last_coherence = SpatialDereverb_ProcessInt16(&st->dereverb, arr_ptrs, aec_error_fused);
        } else {
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                int32_t sum = 0;
                for (int m = 0; m < st->num_mics; ++m) sum += arr_ptrs[m][i];
                aec_error_fused[i] = (int16_t)(sum / st->num_mics);
            }
        }
        stage_dump_write(STAGE_04_SPATIAL_FUSION, aec_error_fused, P2P_FRAME_SAMPLES);
        bool active, near;
        detect_speech(st, aec_error_fused, &active, &near);
        if (active) {
            st->hangover_counter = HANGOVER_FRAMES_MAX;
        } else if (st->hangover_counter > 0) {
            st->hangover_counter--;
        }
        NeuralRESANS_SetVAD(&st->neural_engine, (st->hangover_counter > 0) ? 1 : 0);
        if (g_cfg.dev2_v14) {
            /* No far-end residual gate in bypass mode with downstream ANS. */
            memcpy(clean_out, aec_error_fused, P2P_PAYLOAD_BYTES);
        } else {
            NeuralRESANS_ProcessInt16(&st->neural_engine, aec_error_fused, NULL, NULL, clean_out);
        }
        stage_dump_write(STAGE_05_NEURAL_RES, clean_out, P2P_FRAME_SAMPLES);
    }

    /* 5. Stage-1 Adaptive AGC (Conditions speech into DFNet3/DPDFNet/GTCRN; caps Double-Talk pumping) */
    bool has_post_ans = (st->use_dfnet3 || st->use_dpdfnet || st->gtcrn != NULL);
    bool suppress_echo = st->ref_energy_env >= 0.02 && !st->hangover_counter;
    float pre_max_boost = suppress_echo
                              ? (has_post_ans ? 4.0f : 8.0f)
                              : (has_post_ans ? fminf(18.0f, st->agc_max_boost_db) : st->agc_max_boost_db);
    st->agc.max_gain_linear = powf(10.0f, pre_max_boost / 20.0f);
    AdaptiveAGC_SetVAD(&st->agc, (st->hangover_counter > 0) ? 1 : 0);
    if (!g_cfg.dev2_v14) AdaptiveAGC_ProcessInt16(&st->agc, clean_out, clean_out, P2P_FRAME_SAMPLES);
    stage_dump_write(STAGE_06_PRE_AGC, clean_out, P2P_FRAME_SAMPLES);

    /* 6. Post-AGC Harmonic-Preserving Transient Crossover + Causal Streaming ANS */
    bool post_hit = !g_cfg.dev2_v14 && TransientCrossover_ProcessInt16(&st->post_tc, clean_out, P2P_FRAME_SAMPLES);
    if (st->debug_transient && post_hit) {
        printf("[Transient-Post] t=%.2fs frame=%u\n", st->frame_idx * 0.016f, st->frame_idx);
    }
    stage_dump_write(STAGE_07_TRANSIENT_XOVER, clean_out, P2P_FRAME_SAMPLES);

    if (st->use_dfnet3) {
#ifdef AUDIO3A_OPTIONAL_DENOISERS
        DFNet3ANS_ProcessInt16(&st->dfnet3, clean_out, clean_out, P2P_FRAME_SAMPLES);
#endif
    } else if (st->use_dpdfnet && !g_cfg.denoise_after_nvidia) {
        if (g_cfg.protect_distant)
            DPDFNetANS_SetNearSpeech(&st->dpdfnet, st->ref_energy_env < 0.02 && st->hangover_counter > 0);
        DPDFNetANS_ProcessInt16(&st->dpdfnet, clean_out, clean_out, P2P_FRAME_SAMPLES);
    }
#ifdef AUDIO3A_OPTIONAL_DENOISERS
    else if (st->gtcrn) {
        float gtcrn_in[P2P_FRAME_SAMPLES];
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            gtcrn_in[i] = (float)clean_out[i] / 32768.0f;
        }
        const SherpaOnnxDenoisedAudio *denoised =
            SherpaOnnxOnlineSpeechDenoiserRun(st->gtcrn, gtcrn_in, P2P_FRAME_SAMPLES, P2P_SAMPLE_RATE);
        if (denoised) {
            if (denoised->n >= P2P_FRAME_SAMPLES && denoised->samples) {
                for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                    float v = denoised->samples[i] * 32767.0f;
                    if (v > 32767.0f) v = 32767.0f;
                    else if (v < -32768.0f) v = -32768.0f;
                    clean_out[i] = (int16_t)v;
                }
            } else {
                /* First 16ms STFT OLA warmup frame emits 0 samples */
                memset(clean_out, 0, sizeof(int16_t) * P2P_FRAME_SAMPLES);
            }
            SherpaOnnxDestroyDenoisedAudio(denoised);
        }
    }
#endif
    stage_dump_write(STAGE_08_POST_ANS, clean_out, P2P_FRAME_SAMPLES);

    if (g_cfg.dev2_v14) {
        /* Move the only AGC/gate to the NVIDIA reader. */
        stage_dump_write(STAGE_09_POST_AGC, clean_out, P2P_FRAME_SAMPLES);
        const float og = 3.2f;
        for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
            float v = ((float)clean_out[i] / 32768.0f) * og;
            if (v > 0.78f) v = 0.78f + 0.16f * tanhf((v - 0.78f) / 0.16f);
            else if (v < -0.78f) v = -0.78f + 0.16f * tanhf((v + 0.78f) / 0.16f);
            float s = v * 32767.0f;
            if (s > 32767.0f) s = 32767.0f;
            else if (s < -32768.0f) s = -32768.0f;
            clean_out[i] = (int16_t)lrintf(s);
        }
        stage_dump_write(STAGE_10_SMOOTH_GATE, clean_out, P2P_FRAME_SAMPLES);
        st->frame_idx++;
        return;
    }

    /* 6b. Stage-2 Post-ANS Broadcast AGC (runs on denoised speech -> levels 1m~5m accurately) */
    if (has_post_ans) {
        float post_max_boost = suppress_echo
                                   ? 5.0f
                                   : fmaxf(0.0f, st->agc_max_boost_db - 18.0f);
        st->post_agc.max_gain_linear = powf(10.0f, post_max_boost / 20.0f);
        AdaptiveAGC_SetVAD(&st->post_agc, (st->hangover_counter > 0) ? 1 : 0);
        AdaptiveAGC_ProcessInt16(&st->post_agc, clean_out, clean_out, P2P_FRAME_SAMPLES);
    }
    stage_dump_write(STAGE_09_POST_AGC, clean_out, P2P_FRAME_SAMPLES);

    /* 7. Soft Exponential Gain Smoother
     *    Keep pure near-end idle floor gentle (-12 dB) when neural post-ANS is active
     *    so weak syllable onsets/tails aren't truncated, while keeping active echo at -40 dB. */
    float near_idle_gate = has_post_ans ? 0.25f : 0.05f;
    float idle_gate = (st->ref_energy_env < 0.02) ? near_idle_gate : 0.01f;
    float target_gate = (st->hangover_counter > 0) ? 1.0f : idle_gate;
    float alpha = (target_gate > st->smooth_gate) ? 0.35f : 0.03f;
    float start_gate = st->smooth_gate;
    st->smooth_gate = (1.0f - alpha) * st->smooth_gate + alpha * target_gate;
    float gate_step = (st->smooth_gate - start_gate) / (P2P_FRAME_SAMPLES - 1);
    for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
        float gate = i == P2P_FRAME_SAMPLES - 1 ? st->smooth_gate : start_gate + i * gate_step;
        clean_out[i] = (int16_t)(clean_out[i] * gate);
    }
    stage_dump_write(STAGE_10_SMOOTH_GATE, clean_out, P2P_FRAME_SAMPLES);
    st->frame_idx++;
}

static void* spk_thread_func(void *arg) {
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        perror("[DUT-Spk] Socket failed");
        return NULL;
    }

    int opt = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in bind_addr;
    memset(&bind_addr, 0, sizeof(bind_addr));
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_port = htons(g_cfg.listen_port);
    bind_addr.sin_addr.s_addr = INADDR_ANY;

    if (bind(sock, (struct sockaddr*)&bind_addr, sizeof(bind_addr)) < 0) {
        perror("[DUT-Spk] Bind failed");
        close(sock);
        return NULL;
    }

    struct timeval tv = { .tv_sec = 0, .tv_usec = 100000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    printf("[DUT-Spk] Listening on UDP 0.0.0.0:%d for Far-end audio...\n", g_cfg.listen_port);

    P2PPacket pkt;
    while (g_running) {
        struct sockaddr_in from_addr;
        socklen_t from_len = sizeof(from_addr);
        ssize_t n = recvfrom(sock, &pkt, sizeof(pkt), MSG_TRUNC, (struct sockaddr*)&from_addr, &from_len);
        if (n <= 0) continue;

        if (n != sizeof(pkt) || pkt.magic != P2P_MAGIC || pkt.samples != P2P_FRAME_SAMPLES) continue;

        pthread_mutex_lock(&g_peer_lock);
        g_last_far_timestamp_ms = pkt.timestamp_ms;

        if (!g_cfg.peer_known || from_addr.sin_addr.s_addr != g_cfg.peer_addr.sin_addr.s_addr) {
            memcpy(&g_cfg.peer_addr, &from_addr, sizeof(from_addr));
            g_cfg.peer_addr.sin_port = htons(g_cfg.send_port);
            inet_ntop(AF_INET, &from_addr.sin_addr, g_cfg.peer_ip, sizeof(g_cfg.peer_ip));
            g_cfg.peer_known = true;
            printf("[DUT-Spk] Connected to Far-End Peer: %s:%d\n", g_cfg.peer_ip, g_cfg.send_port);
        }

        pthread_mutex_unlock(&g_peer_lock);
        net_fifo_push(&g_net_fifo, pkt.pcm);
    }

    close(sock);
    return NULL;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static bool parse_nonnegative_int(const char *text, int *value) {
    char *end = NULL;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno || end == text || *end || parsed < 0 || parsed > INT_MAX) return false;
    *value = (int)parsed;
    return true;
}

/* A PCM16 input multiplied by this gain must fit the int32 clamp. */
static bool parse_gain(const char *text, float *gain) {
    char *end;
    errno = 0;
    float parsed = strtof(text, &end);
    if (errno || end == text || *end || !isfinite(parsed) || parsed < 0 || parsed > 65535)
        return false;
    *gain = parsed;
    return true;
}

/* For CEVA semantics, 0 dB selects aligned input and +inf disables mixing. */
static bool parse_attn_limit(const char *text, float *limit) {
    char *end;
    errno = 0;
    float v = strtof(text, &end);
    if (errno || end == text || *end || isnan(v) || v < 0.0f) return false;
    *limit = v;
    return true;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    memset(&g_cfg, 0, sizeof(g_cfg));
    g_cfg.listen_port = P2P_PORT_TO_DUT;
    g_cfg.send_port = P2P_PORT_FROM_DUT;
    g_cfg.delay_frames = 0;   /* Default 0 for hardware soft loopback */
    g_cfg.enable_aec = true;
    strncpy(g_cfg.mic_device, "hw:3,0", sizeof(g_cfg.mic_device) - 1);
    g_cfg.mic_channels = 10;  /* Default: 10ch (8 Mics + 2 Loopback) */
    g_cfg.ref_channel = 8;    /* Default: Ch8 is Primary Loopback Ref */
    strncpy(g_cfg.spk_device, "hw:3,0", sizeof(g_cfg.spk_device) - 1);
    g_cfg.inject_delay_sec = 0;
    g_cfg.mic_pregain = 8.0f; /* 8.0x (+18dB) uniform fallback when --no-calib-table */
    g_cfg.use_calib_table = true; /* Default true: equalizes 8-mic physical sensitivity */
    g_cfg.enable_input_hpf = true;
    g_cfg.hpf_cutoff_hz = 80.0f; /* 80Hz 2nd-order HPF: suppresses 50Hz hum while preserving 85-150Hz voice */
    g_cfg.enable_gtcrn = true;
    g_cfg.ans_backend = ANS_BACKEND_AUTO;
    g_cfg.dfnet_atten_lim = 100.0f;
    g_cfg.first_limit_db = g_cfg.post_limit_db = INFINITY;
    g_cfg.dfnet_pf_beta = 0.02f;
    g_cfg.dpdfnet_threads = 1;
    g_cfg.enable_dereverb = true;
    g_cfg.dereverb_floor = 0.25f; /* -12 dB suppression floor */
    g_cfg.enable_wpe = false;
    g_cfg.wpe_taps = 4;
    g_cfg.wpe_delay = 2;
    g_cfg.wpe_alpha = 0.99f;
    g_cfg.wpe_floor = 1e-4f;
    g_cfg.agc_target_db = -17.0f;
    g_cfg.agc_max_boost_db = 40.0f;
    g_cfg.enable_nvidia = false;
    g_cfg.nvidia_core_mask = 7;
    g_cfg.nvidia_frames = 32;
    g_cfg.nvidia_history_ms = -1;
    g_cfg.nvidia_overlap_ms = -1;
    g_cfg.nvidia_dry_gain = 0.0f;

    float custom_gains[MAX_MIC_CHANNELS] = {0};
    int custom_gain_count = 0;
    bool explicit_gain_override = false;
    bool explicit_nvidia_post_agc = false;
    int selected_mic_idx = -1; /* -1: all mics array fusion; >=0: test specific single mic */

    const char *raw_multi_path = NULL;
    const char *raw_clean_path = NULL;
    const char *raw_err_path = NULL;
    int record_sec = 0;
    bool record_exit = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--peer-ip") == 0 && i + 1 < argc) {
            strncpy(g_cfg.peer_ip, argv[++i], sizeof(g_cfg.peer_ip) - 1);
            inet_pton(AF_INET, g_cfg.peer_ip, &g_cfg.peer_addr.sin_addr);
            g_cfg.peer_addr.sin_family = AF_INET;
            g_cfg.peer_addr.sin_port = htons(g_cfg.send_port);
            g_cfg.peer_known = true;
        } else if (strcmp(argv[i], "--delay-frames") == 0 && i + 1 < argc) {
            g_cfg.delay_frames = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--bypass") == 0) {
            g_cfg.enable_aec = false;
        } else if (strcmp(argv[i], "--aec") == 0) {
            g_cfg.enable_aec = true;
        } else if (strcmp(argv[i], "--inject-speech") == 0 && i + 1 < argc) {
            strncpy(g_cfg.inject_wav_path, argv[++i], sizeof(g_cfg.inject_wav_path) - 1);
        } else if (strcmp(argv[i], "--inject-delay-sec") == 0 && i + 1 < argc) {
            g_cfg.inject_delay_sec = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--record-raw") == 0 ||
                    strcmp(argv[i], "--record-10ch") == 0 ||
                    strcmp(argv[i], "--record-8ch") == 0 ||
                    strcmp(argv[i], "--record-6ch") == 0) && i + 1 < argc) {
            raw_multi_path = argv[++i];
        } else if (strcmp(argv[i], "--record-err") == 0 && i + 1 < argc) {
            raw_err_path = argv[++i];
        } else if (strcmp(argv[i], "--record-clean") == 0 && i + 1 < argc) {
            raw_clean_path = argv[++i];
        } else if (strcmp(argv[i], "--mic-device") == 0 && i + 1 < argc) {
            strncpy(g_cfg.mic_device, argv[++i], sizeof(g_cfg.mic_device) - 1);
        } else if (strcmp(argv[i], "--mic-channels") == 0 && i + 1 < argc) {
            g_cfg.mic_channels = atoi(argv[++i]);
            if (g_cfg.mic_channels == 10) g_cfg.ref_channel = 8;
            else if (g_cfg.mic_channels == 6) g_cfg.ref_channel = 4;
            else if (g_cfg.mic_channels == 8) g_cfg.ref_channel = -1;
        } else if (strcmp(argv[i], "--ref-channel") == 0 && i + 1 < argc) {
            g_cfg.ref_channel = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--mic-pregain") == 0 && i + 1 < argc) {
            if (!parse_gain(argv[++i], &g_cfg.mic_pregain)) {
                fprintf(stderr, "Invalid microphone gain\n");
                return 2;
            }
            g_cfg.use_calib_table = false;
            explicit_gain_override = true;
        } else if (strcmp(argv[i], "--calib-table") == 0) {
            g_cfg.use_calib_table = true;
            explicit_gain_override = true;
        } else if (strcmp(argv[i], "--no-calib-table") == 0) {
            g_cfg.use_calib_table = false;
            explicit_gain_override = true;
        } else if (strcmp(argv[i], "--hpf-cutoff") == 0 && i + 1 < argc) {
            g_cfg.hpf_cutoff_hz = (float)atof(argv[++i]);
            g_cfg.enable_input_hpf = (g_cfg.hpf_cutoff_hz > 10.0f);
        } else if (strcmp(argv[i], "--no-hpf") == 0) {
            g_cfg.enable_input_hpf = false;
            g_cfg.hpf_cutoff_hz = 0.0f;
        } else if (strcmp(argv[i], "--mic-gains") == 0 && i + 1 < argc) {
            char *gstr = strdup(argv[++i]);
            if (!gstr) return 1;
            char *cursor = gstr, *token;
            custom_gain_count = 0;
            while ((token = strsep(&cursor, ",")) != NULL) {
                if (custom_gain_count == MAX_MIC_CHANNELS ||
                    !parse_gain(token, &custom_gains[custom_gain_count])) {
                    free(gstr);
                    fprintf(stderr, "Invalid microphone gain list\n");
                    return 2;
                }
                ++custom_gain_count;
            }
            free(gstr);
            explicit_gain_override = true;
        } else if (strcmp(argv[i], "--select-mic") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            selected_mic_idx = (strcmp(v, "auto") == 0) ? AUTO_SELECT_MIC : atoi(v);
        } else if (strcmp(argv[i], "--spk-device") == 0 && i + 1 < argc) {
            strncpy(g_cfg.spk_device, argv[++i], sizeof(g_cfg.spk_device) - 1);
        } else if (strcmp(argv[i], "--record-sec") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &record_sec)) {
                fprintf(stderr, "Invalid recording duration\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--record-exit") == 0) {
            record_exit = true;
        } else if (strcmp(argv[i], "--ans") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "dfnet3") == 0) g_cfg.ans_backend = ANS_BACKEND_DFNET3;
            else if (strcmp(mode, "dpdfnet") == 0) g_cfg.ans_backend = ANS_BACKEND_DPDFNET;
            else if (strcmp(mode, "gtcrn") == 0) g_cfg.ans_backend = ANS_BACKEND_GTCRN;
            else if (strcmp(mode, "rnnoise") == 0) {
                g_cfg.ans_backend = ANS_BACKEND_RNNOISE;
                g_cfg.enable_gtcrn = false;
            } else {
                g_cfg.ans_backend = ANS_BACKEND_AUTO;
            }
        } else if (strcmp(argv[i], "--dfnet-model") == 0 && i + 1 < argc) {
            strncpy(g_cfg.dfnet_model_path, argv[++i], sizeof(g_cfg.dfnet_model_path) - 1);
            if (g_cfg.ans_backend == ANS_BACKEND_AUTO) g_cfg.ans_backend = ANS_BACKEND_DFNET3;
        } else if (strcmp(argv[i], "--dfnet-atten-lim") == 0 && i + 1 < argc) {
            g_cfg.dfnet_atten_lim = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--dfnet-pf-beta") == 0 && i + 1 < argc) {
            g_cfg.dfnet_pf_beta = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--dpdfnet-model") == 0 && i + 1 < argc) {
            strncpy(g_cfg.dpdfnet_model_path, argv[++i], sizeof(g_cfg.dpdfnet_model_path) - 1);
            g_cfg.ans_backend = ANS_BACKEND_DPDFNET;
        } else if (strcmp(argv[i], "--dpdfnet-threads") == 0 && i + 1 < argc) {
            g_cfg.dpdfnet_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--gtcrn-model") == 0 && i + 1 < argc) {
            strncpy(g_cfg.gtcrn_model_path, argv[++i], sizeof(g_cfg.gtcrn_model_path) - 1);
            if (g_cfg.ans_backend == ANS_BACKEND_AUTO) g_cfg.ans_backend = ANS_BACKEND_GTCRN;
        } else if (strcmp(argv[i], "--no-gtcrn") == 0) {
            g_cfg.enable_gtcrn = false;
            g_cfg.ans_backend = ANS_BACKEND_RNNOISE;
        } else if (strcmp(argv[i], "--no-dereverb") == 0) {
            g_cfg.enable_dereverb = false;
        } else if (strcmp(argv[i], "--dereverb") == 0) {
            g_cfg.enable_dereverb = true;
        } else if (strcmp(argv[i], "--dereverb-floor") == 0 && i + 1 < argc) {
            g_cfg.dereverb_floor = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--wpe") == 0) {
            g_cfg.enable_wpe = true;
        } else if (strcmp(argv[i], "--no-wpe") == 0) {
            g_cfg.enable_wpe = false;
        } else if (strcmp(argv[i], "--wpe-taps") == 0 && i + 1 < argc) {
            g_cfg.wpe_taps = atoi(argv[++i]);
            g_cfg.enable_wpe = true;
        } else if (strcmp(argv[i], "--wpe-delay") == 0 && i + 1 < argc) {
            g_cfg.wpe_delay = atoi(argv[++i]);
            g_cfg.enable_wpe = true;
        } else if (strcmp(argv[i], "--wpe-alpha") == 0 && i + 1 < argc) {
            g_cfg.wpe_alpha = (float)atof(argv[++i]);
            g_cfg.enable_wpe = true;
        } else if (strcmp(argv[i], "--wpe-floor") == 0 && i + 1 < argc) {
            g_cfg.wpe_floor = (float)atof(argv[++i]);
            g_cfg.enable_wpe = true;
        } else if (strcmp(argv[i], "--agc-target-db") == 0 && i + 1 < argc) {
            g_cfg.agc_target_db = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--agc-max-boost") == 0 && i + 1 < argc) {
            g_cfg.agc_max_boost_db = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--debug-transient") == 0) {
            g_cfg.debug_transient = true;
        } else if (strcmp(argv[i], "--nvidia") == 0 || strcmp(argv[i], "--enable-nvidia") == 0) {
            g_cfg.enable_nvidia = true;
        } else if (strcmp(argv[i], "--no-nvidia") == 0) {
            g_cfg.enable_nvidia = false;
        } else if (strcmp(argv[i], "--nvidia-rknn") == 0 && i + 1 < argc) {
            strncpy(g_cfg.nvidia_model_path, argv[++i], sizeof(g_cfg.nvidia_model_path) - 1);
            g_cfg.enable_nvidia = true;
        } else if (strcmp(argv[i], "--nvidia-bin") == 0 && i + 1 < argc) {
            strncpy(g_cfg.nvidia_bin_path, argv[++i], sizeof(g_cfg.nvidia_bin_path) - 1);
            g_cfg.enable_nvidia = true;
        } else if (strcmp(argv[i], "--nvidia-frames") == 0 ||
                   strcmp(argv[i], "--nvidia-history-ms") == 0 ||
                   strcmp(argv[i], "--nvidia-overlap-ms") == 0) {
            const char *option = argv[i];
            int value;
            if (i + 1 >= argc || !parse_nonnegative_int(argv[++i], &value)) {
                fprintf(stderr, "%s requires a nonnegative integer\n", option);
                return 2;
            }
            if (strcmp(option, "--nvidia-frames") == 0) g_cfg.nvidia_frames = value;
            else if (strcmp(option, "--nvidia-history-ms") == 0) g_cfg.nvidia_history_ms = value;
            else g_cfg.nvidia_overlap_ms = value;
        } else if (strcmp(argv[i], "--nvidia-core-mask") == 0 && i + 1 < argc) {
            g_cfg.nvidia_core_mask = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--nvidia-dry-gain") == 0 && i + 1 < argc) {
            g_cfg.nvidia_dry_gain = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--pace") == 0) {
            g_cfg.offline_pace = true;
        } else if (strcmp(argv[i], "--bypass-post-nvidia-agc") == 0) {
            g_cfg.bypass_post_nvidia_agc = true;
            explicit_nvidia_post_agc = true;
        } else if (strcmp(argv[i], "--post-nvidia-agc") == 0) {
            g_cfg.bypass_post_nvidia_agc = false;
            explicit_nvidia_post_agc = true;

        } else if (strcmp(argv[i], "--protect-distant-speech") == 0 ||
                   strcmp(argv[i], "--protect-array-speech") == 0) {
            if (strcmp(argv[i], "--protect-array-speech") == 0) g_cfg.protect_array = true;
            g_cfg.post_nvidia_dpdfnet = true;
            g_cfg.protect_weak = true;
            g_cfg.protect_distant = true;
        } else if (strcmp(argv[i], "--protect-weak-speech") == 0) {
            g_cfg.post_nvidia_dpdfnet = true;
            g_cfg.protect_weak = true;
        } else if (strcmp(argv[i], "--post-nvidia-dpdfnet") == 0) {
            g_cfg.post_nvidia_dpdfnet = true;
        } else if (strcmp(argv[i], "--dpdfnet-attn-limit-db") == 0 ||
                   strcmp(argv[i], "--dpdfnet-post-attn-limit-db") == 0) {
            const char *option = argv[i];
            float *db = strcmp(option, "--dpdfnet-attn-limit-db") == 0
                            ? &g_cfg.first_limit_db : &g_cfg.post_limit_db;
            if (++i >= argc || !parse_attn_limit(argv[i], db)) {
                fprintf(stderr, "%s requires a nonnegative dB value or inf\n", option);
                return 2;
            }
        } else if (strcmp(argv[i], "--post-dpdfnet-atten-db") == 0) {
            if (++i >= argc || !parse_gain(argv[i], &g_cfg.post_dpdfnet_atten_db)) {
                fprintf(stderr, "--post-dpdfnet-atten-db requires a nonnegative number\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--no-post-nvidia-dpdfnet") == 0) {
            g_cfg.post_nvidia_dpdfnet = false;
        } else if (strcmp(argv[i], "--dev2-v14") == 0 || strcmp(argv[i], "--dev2-mvdr-wpe") == 0) {
            g_cfg.mvdr_wpe = true;
            g_cfg.enable_dereverb = false;
            g_cfg.enable_wpe = true;
            g_cfg.wpe_taps = 8;
            g_cfg.wpe_delay = 1;
            g_cfg.wpe_alpha = 0.994f;
            g_cfg.wpe_floor = 8e-5f;
            if (strcmp(argv[i], "--dev2-v14") == 0) {
                g_cfg.dev2_v14 = true;
                g_cfg.nvidia_dry_gain = 0.07f;
                g_cfg.post_nvidia_dpdfnet = true;
                g_cfg.bypass_post_nvidia_agc = false;
                explicit_nvidia_post_agc = true;
            }
        } else if (strcmp(argv[i], "--denoise-after-nvidia") == 0) {
            g_cfg.denoise_after_nvidia = true;
        } else if (strcmp(argv[i], "--offline-wav") == 0 && i + 2 < argc) {
            strncpy(g_cfg.offline_in_wav, argv[++i], sizeof(g_cfg.offline_in_wav) - 1);
            strncpy(g_cfg.offline_out_wav, argv[++i], sizeof(g_cfg.offline_out_wav) - 1);
        } else if (strcmp(argv[i], "--dump-stages") == 0 && i + 1 < argc) {
            strncpy(g_cfg.dump_stages_dir, argv[++i], sizeof(g_cfg.dump_stages_dir) - 1);
        }
    }

    if (g_cfg.nvidia_frames != 16 && g_cfg.nvidia_frames != 32) {
        fprintf(stderr, "--nvidia-frames must be 16 or 32\n");
        return 2;
    }
    if (g_cfg.nvidia_history_ms < 0) g_cfg.nvidia_history_ms = g_cfg.nvidia_frames == 32 ? 64 : 16;
    if (g_cfg.nvidia_overlap_ms < 0) g_cfg.nvidia_overlap_ms = g_cfg.nvidia_frames == 32 ? 48 : 8;
    if (!explicit_nvidia_post_agc) g_cfg.bypass_post_nvidia_agc = g_cfg.nvidia_frames == 32;
    int nvidia_window_ms = 8 * (g_cfg.nvidia_frames - 1);
    if (g_cfg.nvidia_history_ms % 8 || g_cfg.nvidia_overlap_ms % 8 ||
        g_cfg.nvidia_history_ms >= nvidia_window_ms ||
        g_cfg.nvidia_overlap_ms > (nvidia_window_ms - g_cfg.nvidia_history_ms) / 2) {
        fprintf(stderr, "NVIDIA history/overlap must be multiples of 8ms with history + 2*overlap <= window\n");
        return 2;
    }

    if (g_cfg.offline_in_wav[0] != '\0' && !explicit_gain_override) {
        /* Replay preserves file samples; apply input gain only when explicitly requested. */
        g_cfg.mic_pregain = 1.0f;
        g_cfg.use_calib_table = false;
    }

    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);
    signal(SIGPIPE, SIG_IGN);

    int num_mics = (g_cfg.mic_channels == 10) ? 8 :
                   ((g_cfg.mic_channels == 6) ? 4 :
                   (g_cfg.ref_channel >= 0 ? g_cfg.ref_channel : g_cfg.mic_channels));
    if (g_cfg.mvdr_wpe && (num_mics != 8 || selected_mic_idx != -1 ||
                            !g_cfg.enable_wpe || g_cfg.enable_dereverb)) {
        fprintf(stderr, "dev2 MVDR requires eight array microphones, WPE and --no-dereverb\n");
        return 2;
    }
    if (g_cfg.protect_array && (num_mics != 8 || selected_mic_idx != -1 || !g_cfg.enable_aec ||
        !g_cfg.enable_wpe || g_cfg.mvdr_wpe || g_cfg.enable_dereverb)) {
        fprintf(stderr, "--protect-array-speech requires 8-mic AEC, multi-channel WPE and --no-dereverb\n");
        return 2;
    }
    if (isfinite(g_cfg.first_limit_db) && (g_cfg.ans_backend != ANS_BACKEND_DPDFNET ||
        g_cfg.denoise_after_nvidia || g_cfg.protect_distant)) {
        fprintf(stderr, "--dpdfnet-attn-limit-db requires first-pass DPDFNet2 without distant protection\n");
        return 2;
    }
    if (isfinite(g_cfg.post_limit_db) && (!g_cfg.post_nvidia_dpdfnet ||
        g_cfg.protect_weak || g_cfg.post_dpdfnet_atten_db > 0.0f)) {
        fprintf(stderr, "--dpdfnet-post-attn-limit-db requires a second pass without other post blends\n");
        return 2;
    }
    if (g_cfg.protect_weak && (!g_cfg.post_nvidia_dpdfnet || g_cfg.dev2_v14 ||
                               g_cfg.post_dpdfnet_atten_db > 0.0f)) {
        fprintf(stderr, "--protect-weak-speech requires the second pass without v14 or fixed blending\n");
        return 2;
    }
    if (g_cfg.post_dpdfnet_atten_db > 0 && !g_cfg.post_nvidia_dpdfnet) {
        fprintf(stderr, "--post-dpdfnet-atten-db requires --post-nvidia-dpdfnet or --dev2-v14\n");
        return 2;
    }
    if ((g_cfg.post_nvidia_dpdfnet || g_cfg.dev2_v14) &&
        (!g_cfg.enable_nvidia || g_cfg.ans_backend != ANS_BACKEND_DPDFNET || g_cfg.denoise_after_nvidia)) {
        fprintf(stderr, "dev2 cascade requires --nvidia --ans dpdfnet, incompatible with --denoise-after-nvidia\n");
        return 2;
    }
    if (g_cfg.dev2_v14 && g_cfg.nvidia_frames != 32) {
        fprintf(stderr, "dev2 v14 profile requires T32\n");
        return 2;
    }
    if (g_cfg.dev2_v14 && g_cfg.bypass_post_nvidia_agc) {
        fprintf(stderr, "dev2 v14 requires its single output AGC\n");
        return 2;
    }
    if (g_cfg.dev2_v14 && !g_cfg.offline_in_wav[0] && !explicit_gain_override) {
        g_cfg.mic_pregain = 10.0f;
        g_cfg.use_calib_table = false;
    }
    bool has_custom_gains = custom_gain_count > 0;
    if (has_custom_gains && custom_gain_count != num_mics) {
        fprintf(stderr, "Expected one gain per microphone (%d values)\n", num_mics);
        return 2;
    }
    if ((uint64_t)record_sec * P2P_SAMPLE_RATE > UINT32_MAX) {
        fprintf(stderr, "Invalid recording duration\n");
        return 2;
    }
    if (num_mics < 1 || num_mics > g_cfg.mic_channels || g_cfg.mic_channels > MAX_MIC_CHANNELS ||
        ((g_cfg.enable_wpe || g_cfg.enable_dereverb) && num_mics > ONLINE_WPE_MAX_MICS) ||
        g_cfg.delay_frames < 0 || g_cfg.delay_frames >= FIFO_MAX_FRAMES) {
        fprintf(stderr, "Invalid microphone layout or reference delay\n");
        return 2;
    }

    printf("==============================================================\n");
    printf("  P2P AI Echo Cancellation DUT Node (RK3588 %d-Mic Array)\n", num_mics);
    printf("  dev2 MVDR + mono WPE: %s | v14 leveling: %s | DPDFNet2 polish: %s\n",
           g_cfg.mvdr_wpe ? "on" : "off", g_cfg.dev2_v14 ? "on" : "off",
           g_cfg.post_nvidia_dpdfnet ? "on" : "off");
    printf("  Microphone Array:  %d Mics\n", num_mics);
    printf("  Ref Channel:       %s (Ch%d)\n", (g_cfg.ref_channel >= 0) ? "Hardware Loopback" : "Network Stream", g_cfg.ref_channel);
    printf("  AEC Mode:          %s\n", g_cfg.enable_aec ? "[ENABLED] (Multi-AEC + Neural RES)" : "[BYPASS]");
    printf("  Mic Device:        %s (%d channels total)\n", g_cfg.mic_device, g_cfg.mic_channels);
    printf("  Speaker Device:    %s\n", g_cfg.spk_device);
    if (selected_mic_idx >= 0) {
        printf("  Mic Mode:          [SINGLE MIC TEST MODE] (Only Ch%d active)\n", selected_mic_idx);
    } else {
        printf("  Mic Mode:          [8-MIC BEAMFORMING ARRAY]\n");
    }
    if (has_custom_gains) {
        printf("  Pre-Gain:          Custom Per-Mic Gains Table\n");
    } else if (g_cfg.use_calib_table && num_mics == 8) {
        printf("  Pre-Gain:          Auto-Calibrated 8-Mic EQ Table (290/84/81/80/89/250/92/88x)\n");
    } else {
        printf("  Pre-Gain:          %.1fx (Uniform)\n", g_cfg.mic_pregain);
    }
    printf("  Input HPF Mode:    %s (Cutoff=%.1f Hz, 2nd-order Butterworth)\n",
           g_cfg.enable_input_hpf ? "[ENABLED]" : "[DISABLED]", g_cfg.hpf_cutoff_hz);
    printf("  Pre-Delay Offset:  %d frames (%d ms)\n", g_cfg.delay_frames, g_cfg.delay_frames * 16);
    printf("  Online WPE Mode:   %s (T=%d, D=%d, alpha=%.3f, floor=%.1e)\n",
           g_cfg.mvdr_wpe ? "[ENABLED] (Post-MVDR mono WPE)" :
           (g_cfg.enable_wpe ? "[ENABLED] (Multi-Ch Causal RLS-WPE)" : "[DISABLED]"),
           g_cfg.wpe_taps, g_cfg.wpe_delay, g_cfg.wpe_alpha, g_cfg.wpe_floor);
    printf("  Dereverb Mode:     %s (Floor=%.2f, DOA-free)\n",
           g_cfg.enable_dereverb ? "[ENABLED] (Blind Spatial Coherence Filter)" : "[DISABLED]",
           g_cfg.dereverb_floor);
    printf("  Nvidia Dereverb:   %s (CoreMask=%d, DryGain=%.3f)\n",
           g_cfg.enable_nvidia ? "[ENABLED] (NPU Single-Step ODE Dereverb)" : "[DISABLED]",
           g_cfg.nvidia_core_mask, g_cfg.nvidia_dry_gain);
    printf("==============================================================\n\n");

    if(g_cfg.denoise_after_nvidia &&
       (!g_cfg.enable_nvidia || g_cfg.ans_backend!=ANS_BACKEND_DPDFNET)) {
        fprintf(stderr,"--denoise-after-nvidia requires --nvidia --ans dpdfnet\n");
        return 2;
    }
    if(g_cfg.offline_pace && !g_cfg.offline_in_wav[0]) {
        fprintf(stderr,"--pace is for --offline-wav replay\n"); return 2;
    }
    delay_line_init(&g_ref_delay_line);

    DUTDspState dsp;
    if (dut_dsp_init(&dsp, num_mics, selected_mic_idx, g_cfg.enable_aec,
                     g_cfg.ans_backend, g_cfg.enable_gtcrn, g_cfg.gtcrn_model_path,
                     g_cfg.dfnet_model_path, g_cfg.dfnet_atten_lim, g_cfg.dfnet_pf_beta,
                     g_cfg.dpdfnet_model_path, g_cfg.dpdfnet_threads,
                     g_cfg.debug_transient,
                     g_cfg.enable_dereverb, g_cfg.dereverb_floor,
                     g_cfg.enable_wpe, g_cfg.wpe_taps, g_cfg.wpe_delay,
                     g_cfg.wpe_alpha, g_cfg.wpe_floor,
                     g_cfg.agc_target_db, g_cfg.agc_max_boost_db,
                     g_cfg.enable_input_hpf, g_cfg.hpf_cutoff_hz) != 0) {
        return 1;
    }

    DPDFNetANS *post_denoiser = g_cfg.post_nvidia_dpdfnet ? &dsp.polish :
                                (g_cfg.denoise_after_nvidia ? &dsp.dpdfnet : NULL);
    /* Optional Offline Multi-Channel WAV Mode (shares identical DSP pipeline with live P2P) */
    if(g_cfg.ans_backend==ANS_BACKEND_DPDFNET && !dsp.use_dpdfnet) {
        fprintf(stderr,"Required DPDFNet backend unavailable\n"); dut_dsp_destroy(&dsp);return 1;
    }
    if (g_cfg.offline_in_wav[0] != '\0') {
        WavFile *in_wav = WavFile_OpenRead(g_cfg.offline_in_wav);
        if (!in_wav) {
            fprintf(stderr, "[Error] Cannot open offline input WAV: %s\n", g_cfg.offline_in_wav);
            dut_dsp_destroy(&dsp);
            return 1;
        }
        if (in_wav->sample_rate != P2P_SAMPLE_RATE || in_wav->bits_per_sample != 16 ||
            in_wav->channels < num_mics || in_wav->channels > MAX_MIC_CHANNELS) {
            fprintf(stderr, "Expected 16 kHz PCM16 with at least %d input channels\n", num_mics);
            WavFile_Close(in_wav);
            dut_dsp_destroy(&dsp);
            return 1;
        }
        WavFile *out_wav = WavFile_OpenWrite(g_cfg.offline_out_wav, 1, P2P_SAMPLE_RATE);
        if (!out_wav) {
            fprintf(stderr, "[Error] Cannot open offline output WAV: %s\n", g_cfg.offline_out_wav);
            WavFile_Close(in_wav);
            dut_dsp_destroy(&dsp);
            return 1;
        }
        uint32_t source_samples = in_wav->total_samples_per_channel;
        /* WPE, spatial synthesis and NeuralRES each introduce one hop.
         * DPDFNet2: one FIFO hop, one STFT hop and four model hops. */
        uint32_t front_delay = (spatial_delay_frames(&dsp) + dsp.enable_aec) * P2P_FRAME_SAMPLES;
        uint32_t ans_delay = dsp.use_dpdfnet ? DPDFNET_DELAY_SAMPLES :
                             (dsp.neural_engine.config.enable_neural_ans ? 320 : 0);
        uint32_t nv_delay = front_delay + (g_cfg.denoise_after_nvidia ? 0 : ans_delay);
        uint32_t total_delay = front_delay + ans_delay +
                               (g_cfg.post_nvidia_dpdfnet ? DPDFNET_DELAY_SAMPLES : 0);
        OfflineSink output = {out_wav, total_delay, source_samples};
        printf("[DUT-Offline] Compensating %u samples of pipeline delay\n", total_delay);
        int in_ch = in_wav->channels;
        int16_t raw_buf[P2P_FRAME_SAMPLES * MAX_MIC_CHANNELS];
        int16_t mic_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES];
        int16_t ref_sig[P2P_FRAME_SAMPLES];
        int16_t aec_err[P2P_FRAME_SAMPLES];
        int16_t clean_out[P2P_FRAME_SAMPLES];
        float gain_tbl[MAX_MIC_CHANNELS];
        init_mic_gains(gain_tbl, num_mics, has_custom_gains, custom_gains);
        if (g_cfg.dump_stages_dir[0] != '\0') {
            stage_dump_open(g_cfg.dump_stages_dir, &output, nv_delay);
        }

        if (g_cfg.enable_nvidia) {
            char nv_model[512] = "", nv_bin[512] = "";
            if (!resolve_nvidia_model_path(g_cfg.nvidia_model_path, nv_model, sizeof(nv_model)) ||
                !resolve_nvidia_bin_path(g_cfg.nvidia_bin_path, nv_bin, sizeof(nv_bin))) {
                fprintf(stderr, "[Error] Required NVIDIA model or executable not found\n");
                exit(1);
            } else {
                if (!nvidia_bridge_start(&g_nv_bridge, nv_model, nv_bin,
                                    g_cfg.nvidia_core_mask, g_cfg.nvidia_dry_gain,
                                    true, -1, NULL, &output,
                                    post_denoiser)) return 1;
            }
        }

        size_t cap_frames = 32768;
        double *frame_ms = (double *)malloc(cap_frames * sizeof(double));
        double sum_ms = 0.0;
        double max_ms = 0.0;
        uint32_t over16 = 0;
        uint32_t frames = 0;
        if(g_cfg.offline_pace) usleep(800000);
        double input_clock=monotonic_ms();
        if(g_cfg.offline_pace) g_nv_bridge.input_clock_ms=input_clock;
        bool read_failed = false;
        uint64_t needed = (uint64_t)source_samples + total_delay;
        for (uint64_t pos = 0; pos < needed; pos += P2P_FRAME_SAMPLES) {
            uint32_t valid = pos < source_samples ? (uint32_t)(source_samples - pos) : 0;
            if (valid > P2P_FRAME_SAMPLES) valid = P2P_FRAME_SAMPLES;
            if (valid && WavFile_ReadInt16(in_wav, raw_buf, valid) != (int)valid) {
                fprintf(stderr, "Truncated input WAV\n");
                read_failed = true;
                break;
            }
            memset(raw_buf + valid * in_ch, 0,
                   (P2P_FRAME_SAMPLES - valid) * in_ch * sizeof(*raw_buf));
            if(g_cfg.offline_pace) pace_to(input_clock+(frames+1)*16.0);
            if (g_stage_dump.enabled) {
                int16_t raw_avg[P2P_FRAME_SAMPLES];
                int active_ch = (num_mics < in_ch) ? num_mics : in_ch;
                for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                    int32_t sum = 0;
                    for (int m = 0; m < active_ch; ++m) sum += raw_buf[i * in_ch + m];
                    raw_avg[i] = (int16_t)(active_ch > 0 ? (sum / active_ch) : 0);
                }
                stage_dump_write(STAGE_00_RAW_INPUT_AVG, raw_avg, P2P_FRAME_SAMPLES);
            }
            for (int m = 0; m < num_mics && m < in_ch; ++m) {
                float g = gain_tbl[m];
                for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                    int32_t v = (int32_t)((float)raw_buf[i * in_ch + m] * g);
                    if (v > 32767) v = 32767;
                    else if (v < -32768) v = -32768;
                    mic_ch[m][i] = (int16_t)v;
                }
            }
            stage_dump_write_ch_avg(STAGE_01_PREGAIN_AVG, mic_ch, num_mics);
            if (g_cfg.ref_channel >= 0 && g_cfg.ref_channel < in_ch) {
                for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                    ref_sig[i] = raw_buf[i * in_ch + g_cfg.ref_channel];
                }
            } else {
                memset(ref_sig, 0, sizeof(ref_sig));
            }
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            dut_dsp_process_frame(&dsp, mic_ch, ref_sig, aec_err, clean_out);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double dt_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
            sum_ms += dt_ms;
            if (dt_ms > max_ms) max_ms = dt_ms;
            if (dt_ms > 16.0) over16++;
            if (frame_ms) {
                if (frames >= cap_frames) {
                    cap_frames *= 2;
                    double *tmp = (double *)realloc(frame_ms, cap_frames * sizeof(double));
                    if (tmp) frame_ms = tmp;
                    else { free(frame_ms); frame_ms = NULL; }
                }
                if (frame_ms) frame_ms[frames] = dt_ms;
            }
            if (g_cfg.enable_nvidia) {
                write_nvidia_frame(&g_nv_bridge, clean_out, dsp.ref_energy_env >= 0.02);
            } else {
                stage_dump_write(STAGE_12_FINAL_OUTPUT, clean_out, P2P_FRAME_SAMPLES);
                write_offline(&output, clean_out, P2P_FRAME_SAMPLES);
            }
            frames++;
        }
        WavFile_Close(in_wav);
        if (g_cfg.enable_nvidia) {
            nvidia_bridge_stop(&g_nv_bridge);
        }
        WavFile_Close(out_wav);
        stage_dump_close();
        if (read_failed || output.remaining ||
            (g_cfg.enable_nvidia && g_nv_bridge.output_samples != (uint64_t)frames * P2P_FRAME_SAMPLES)) {
            fprintf(stderr, "Incomplete offline replay\n");
            free(frame_ms);
            dut_dsp_destroy(&dsp);
            return 1;
        }
        double avg_ms = frames ? (sum_ms / frames) : 0.0;
        double p95_ms = max_ms;
        if (frame_ms && frames > 0) {
            qsort(frame_ms, frames, sizeof(double), cmp_double_asc);
            size_t p95_idx = (size_t)(0.95 * (double)(frames - 1));
            p95_ms = frame_ms[p95_idx];
        }
        free(frame_ms);
        printf("[DUT-Offline] Processed %u frames (%.2f s) | avg=%.3f ms/16ms (RTF=%.4f), p95=%.3f ms, max=%.3f ms, >16ms=%u -> %s\n",
               frames, source_samples / (float)P2P_SAMPLE_RATE,
               avg_ms, avg_ms / 16.0, p95_ms, max_ms, over16, g_cfg.offline_out_wav);
        dut_dsp_destroy(&dsp);
        return 0;
    }

    /* 5. Open Audio Pipes:
     * CRITICAL for rockchip_multi Software Digital Loopback Mode 14:
     * arecord (capture DMA + loopback tap) MUST open and start streaming BEFORE aplay,
     * otherwise aplay advances the loopback TX FIFO while capture isn't reading, shifting
     * Ch8/9 behind Ch0~7 by 600~900ms and breaking LinearAEC causal alignment!
     */
    char mic_cmd[256];
    snprintf(mic_cmd, sizeof(mic_cmd),
             "arecord -D %s --period-size=256 --buffer-size=8192 -r 16000 -c %d -f S16_LE -t raw 2>/dev/null",
             g_cfg.mic_device, g_cfg.mic_channels);
    g_mic_pipe = popen(mic_cmd, "r");

    if (g_mic_pipe) {
        int16_t warmup_mic[P2P_FRAME_SAMPLES * MAX_MIC_CHANNELS];
        for (int w = 0; w < 6; ++w) {
            size_t got = fread(warmup_mic, sizeof(int16_t), P2P_FRAME_SAMPLES * g_cfg.mic_channels, g_mic_pipe);
            if (got == 0) break;
        }
    }

    /* Use an 8192-sample playback ring with 2048-sample (128ms) start_threshold (-R 128000):
     * gives ~380ms headroom above the steady-state 2048-sample fill so rockchip-i2s-tdm
     * neither wraps/repeats 2048-sample DMA blocks in Ch8 nor hits high latency. */
    char spk_cmd[256];
    snprintf(spk_cmd, sizeof(spk_cmd),
             "aplay -D %s --period-size=256 --buffer-size=8192 -R 128000 -r 16000 -c 2 -f S16_LE -t raw 2>/dev/null",
             g_cfg.spk_device);
    g_spk_pipe = popen(spk_cmd, "w");

    /* Pre-fill aplay buffer with 8 frames (2048 stereo samples = 128ms) of silence to match -R 128000 */
    if (g_spk_pipe) {
        int16_t zero_spk[P2P_FRAME_SAMPLES * 2] = {0};
        for (int p = 0; p < 8; ++p) {
            fwrite(zero_spk, sizeof(int16_t), P2P_FRAME_SAMPLES * 2, g_spk_pipe);
        }
        fflush(g_spk_pipe);
    }

    net_fifo_init(&g_net_fifo);
    pthread_t spk_tid;
    if (pthread_create(&spk_tid, NULL, spk_thread_func, NULL) != 0) {
        fprintf(stderr, "Cannot start playback thread\n");
        return 1;
    }

    int send_sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (send_sock < 0) { perror("UDP sender"); return 1; }

    FILE *fp_inject = NULL;
    if (g_cfg.inject_wav_path[0] != '\0') {
        fp_inject = fopen(g_cfg.inject_wav_path, "rb");
        if (fp_inject) {
            fseek(fp_inject, 44, SEEK_SET); /* Skip 44-byte WAV header */
            printf("[DUT-Main] Benchmark Speech Injection Active: %s\n", g_cfg.inject_wav_path);
        }
    }

    FILE *fp_record_raw = NULL;
    FILE *fp_record_err = NULL;
    FILE *fp_record_clean = NULL;
    uint32_t recorded_samples = 0;
    uint32_t target_samples = (uint32_t)record_sec * P2P_SAMPLE_RATE;

    if (raw_multi_path) {
        fp_record_raw = fopen(raw_multi_path, "wb");
        if (fp_record_raw) {
            write_wav_header(fp_record_raw, target_samples ? target_samples : 60 * P2P_SAMPLE_RATE, P2P_SAMPLE_RATE, (uint16_t)g_cfg.mic_channels);
            fflush(fp_record_raw);
            printf("[DUT-Main] %d-Ch Raw Recording Active: %s\n", g_cfg.mic_channels, raw_multi_path);
        }
    }
    if (raw_err_path) {
        fp_record_err = fopen(raw_err_path, "wb");
        if (fp_record_err) {
            write_wav_header(fp_record_err, target_samples ? target_samples : 60 * P2P_SAMPLE_RATE, P2P_SAMPLE_RATE, 1);
            fflush(fp_record_err);
            printf("[DUT-Main] Linear AEC Error Recording Active: %s\n", raw_err_path);
        }
    }
    if (raw_clean_path) {
        fp_record_clean = fopen(raw_clean_path, "wb");
        if (fp_record_clean) {
            write_wav_header(fp_record_clean, target_samples ? target_samples : 60 * P2P_SAMPLE_RATE, P2P_SAMPLE_RATE, 1);
            fflush(fp_record_clean);
            printf("[DUT-Main] 3A Clean Output Recording Active: %s\n", raw_clean_path);
        }
    }

    int16_t mic_raw[P2P_FRAME_SAMPLES * MAX_MIC_CHANNELS];
    int16_t mic_ch[MAX_MIC_CHANNELS][P2P_FRAME_SAMPLES];
    int16_t ref_signal[P2P_FRAME_SAMPLES];
    int16_t spk_now[P2P_FRAME_SAMPLES];
    int16_t aec_error_fused[P2P_FRAME_SAMPLES];
    int16_t clean_out[P2P_FRAME_SAMPLES];

    memset(spk_now, 0, sizeof(spk_now));

    P2PPacket return_pkt;
    return_pkt.magic = P2P_MAGIC;
    return_pkt.samples = P2P_FRAME_SAMPLES;
    uint32_t out_seq = 0;
    uint64_t capture_pos = 0;
    record_length = target_samples;
    if (!target_samples) atomic_store(&record_start, 0);
    int last_printed_sec = -1;

    /* Gain vector across mic channels */
    float mic_gain[MAX_MIC_CHANNELS];
    init_mic_gains(mic_gain, num_mics, has_custom_gains, custom_gains);

    if (g_cfg.enable_nvidia) {
        char nv_model[512] = "", nv_bin[512] = "";
        if (!resolve_nvidia_model_path(g_cfg.nvidia_model_path, nv_model, sizeof(nv_model)) ||
            !resolve_nvidia_bin_path(g_cfg.nvidia_bin_path, nv_bin, sizeof(nv_bin))) {
            fprintf(stderr, "[Error] Required NVIDIA model or executable not found\n");
            exit(1);
        } else {
            if (!nvidia_bridge_start(&g_nv_bridge, nv_model, nv_bin,
                                g_cfg.nvidia_core_mask, g_cfg.nvidia_dry_gain,
                                false, send_sock, fp_record_clean, NULL,
                                post_denoiser)) return 1;
        }
    }

    printf("[DUT-Main] Audio loop running! (Press Ctrl+C to terminate)\n");

    while (g_running) {
        size_t n = fread(mic_raw, sizeof(int16_t), P2P_FRAME_SAMPLES * g_cfg.mic_channels, g_mic_pipe);
        if (n < (size_t)(P2P_FRAME_SAMPLES * g_cfg.mic_channels)) {
            if (feof(g_mic_pipe) || ferror(g_mic_pipe)) break;
            continue;
        }

        /* 2. Pull net far-end audio and write to speaker (apply -3 dB headroom to avoid PA clipping) */
        bool has_net_ref = net_fifo_pull(&g_net_fifo, spk_now, 3);
        if (has_net_ref) {
            if (atomic_load(&record_start) == UINT64_MAX) {
                atomic_store(&record_start, capture_pos);
                printf("\n======================================================================\n");
                printf(" [DUT-Record] Far-end audio detected. Recording %d seconds.\n", record_sec);
                if (record_sec >= 60) {
                    printf(" Keep quiet for 30 seconds, then speak for double-talk.\n");
                }
                fflush(stdout);
            }
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                spk_now[i] = (int16_t)(spk_now[i] * 0.707f);
            }
        }
        if (g_spk_pipe) {
            int16_t spk_stereo[P2P_FRAME_SAMPLES * 2];
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                int16_t val = spk_now[i];
                spk_stereo[2 * i] = val;
                spk_stereo[2 * i + 1] = val;
            }
            size_t w = fwrite(spk_stereo, sizeof(int16_t), P2P_FRAME_SAMPLES * 2, g_spk_pipe);
            if (w < (size_t)(P2P_FRAME_SAMPLES * 2)) {
                pclose(g_spk_pipe);
                g_spk_pipe = popen(spk_cmd, "w");
            } else {
                fflush(g_spk_pipe);
            }
        }

        /* 2. De-interleave mic channels and apply PDM pre-gain (Ch8/9 loopback remains 1.0x) */
        static const int kPhysicalMicMap4[4] = {3, 2, 0, 1};
        for (int m = 0; m < num_mics; ++m) {
            int raw_ch = (num_mics == 4 && g_cfg.mic_channels == 6) ? kPhysicalMicMap4[m] : m;
            float gain = mic_gain[m];
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                int32_t val = (int32_t)((float)mic_raw[i * g_cfg.mic_channels + raw_ch] * gain);
                if (val > 32767) val = 32767;
                if (val < -32768) val = -32768;
                mic_ch[m][i] = (int16_t)val;

            }
        }

        /* Record unchanged capture samples; calibration belongs to mic_ch only */
        uint32_t count = recording_count(capture_pos);
        capture_pos += P2P_FRAME_SAMPLES;
        if (count && fp_record_raw &&
            fwrite(mic_raw, sizeof(int16_t) * g_cfg.mic_channels, count, fp_record_raw) != count) {
            perror("Raw recording");
            exit(1);
        }

        if (g_cfg.ref_channel >= 0 && g_cfg.ref_channel < g_cfg.mic_channels) {
            /* True Hardware Loopback Reference */
            for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                ref_signal[i] = mic_raw[i * g_cfg.mic_channels + g_cfg.ref_channel];
            }
        } else {
            /* Network Reference */
            memcpy(ref_signal, spk_now, sizeof(spk_now));
        }

        /* Optional speech injection for local simulation */
        if (fp_inject && has_net_ref) {
            bool allow_inject = true;
            if (g_cfg.inject_delay_sec > 0 && recorded_samples < (uint32_t)g_cfg.inject_delay_sec * P2P_SAMPLE_RATE) {
                allow_inject = false;
            }
            if (allow_inject) {
                int16_t inj[P2P_FRAME_SAMPLES];
                size_t r = fread(inj, sizeof(int16_t), P2P_FRAME_SAMPLES, fp_inject);
                if (r < (size_t)P2P_FRAME_SAMPLES) {
                    fseek(fp_inject, 44, SEEK_SET);
                    size_t r2 = fread(&inj[r], sizeof(int16_t), P2P_FRAME_SAMPLES - r, fp_inject);
                    (void)r2;
                }
                for (int m = 0; m < num_mics; ++m) {
                    int raw_ch = (num_mics == 4 && g_cfg.mic_channels == 6) ? kPhysicalMicMap4[m] : m;
                    for (int i = 0; i < P2P_FRAME_SAMPLES; ++i) {
                        int32_t mixed = (int32_t)mic_ch[m][i] + (int32_t)inj[i];
                        if (mixed > 32767) mixed = 32767;
                        if (mixed < -32768) mixed = -32768;
                        mic_ch[m][i] = (int16_t)mixed;
                        mic_raw[i * g_cfg.mic_channels + raw_ch] = (int16_t)mixed;
                    }
                }
            }
        }



        dut_dsp_process_frame(&dsp, mic_ch, ref_signal, aec_error_fused, clean_out);

        if (count && fp_record_err &&
            fwrite(aec_error_fused, sizeof(int16_t), count, fp_record_err) != count) {
            perror("AEC recording");
            exit(1);
        }

        if (g_cfg.enable_nvidia) {
            write_nvidia_frame(&g_nv_bridge, clean_out, dsp.ref_energy_env >= 0.02);
        } else {
            if (count && fp_record_clean &&
                fwrite(clean_out, sizeof(int16_t), count, fp_record_clean) != count) {
                perror("Clean recording");
                exit(1);
            }

            struct sockaddr_in peer;
            uint32_t timestamp;
            if (snapshot_peer(&peer, &timestamp)) {
                return_pkt.timestamp_ms = timestamp;
                return_pkt.seq = ++out_seq;
                return_pkt.flags = g_cfg.enable_aec ? 1 : 0;
                memcpy(return_pkt.pcm, clean_out, sizeof(clean_out));

                sendto(send_sock, &return_pkt, sizeof(return_pkt), 0,
                       (struct sockaddr*)&peer, sizeof(peer));

                if (out_seq % 50 == 0) {
                    float agc_gain = AdaptiveAGC_GetCurrentGain(&dsp.agc) *
                                     ((dsp.use_dfnet3 || dsp.use_dpdfnet || dsp.gtcrn != NULL) ? AdaptiveAGC_GetCurrentGain(&dsp.post_agc) : 1.0f);
                    if (num_mics >= 8) {
                        printf("[DUT Stats] Frame:%-5u | ERLE M0:%3.0f M1:%3.0f M2:%3.0f M3:%3.0f M4:%3.0f M5:%3.0f M6:%3.0f M7:%3.0f dB | State:%s | AGC:%+5.1fdB\n",
                               out_seq,
                               LinearAEC_GetERLE(&dsp.aec[0]), LinearAEC_GetERLE(&dsp.aec[1]),
                               LinearAEC_GetERLE(&dsp.aec[2]), LinearAEC_GetERLE(&dsp.aec[3]),
                               LinearAEC_GetERLE(&dsp.aec[4]), LinearAEC_GetERLE(&dsp.aec[5]),
                               LinearAEC_GetERLE(&dsp.aec[6]), LinearAEC_GetERLE(&dsp.aec[7]),
                               (dsp.hangover_counter > 0) ? "TALK   " : "SILENCE",
                               20.0f * log10f(agc_gain + 1e-6f));
                    } else {
                        printf("[DUT Stats] Frame:%-5u | ERLE M0:%4.1f M1:%4.1f M2:%4.1f M3:%4.1f dB | State:%s | AGC:%+5.1fdB\n",
                               out_seq,
                               LinearAEC_GetERLE(&dsp.aec[0]),
                               (num_mics > 1) ? LinearAEC_GetERLE(&dsp.aec[1]) : 0,
                               (num_mics > 2) ? LinearAEC_GetERLE(&dsp.aec[2]) : 0,
                               (num_mics > 3) ? LinearAEC_GetERLE(&dsp.aec[3]) : 0,
                               (dsp.hangover_counter > 0) ? "TALK   " : "SILENCE",
                               20.0f * log10f(agc_gain + 1e-6f));
                    }
                    fflush(stdout);
                }
            }
        }

        if (count) {
            recorded_samples += count;
            int cur_sec = (int)(recorded_samples / P2P_SAMPLE_RATE);
            if (record_sec >= 60 && cur_sec != last_printed_sec && cur_sec % 5 == 0 && cur_sec < record_sec) {
                last_printed_sec = cur_sec;
                if (cur_sec == 30) {
                    printf("\n**********************************************************************\n");
                    printf(" [Test Time: %2d / %2ds] >>>>> PLEASE SPEAK NOW! (Double-talk started) <<<<<\n", cur_sec, record_sec);
                    printf("**********************************************************************\n\n");
                } else if (cur_sec < 30) {
                    printf(" [Test Time: %2d / %2ds] Far-end playing... (Please remain silent)\n", cur_sec, record_sec);
                } else {
                    printf(" [Test Time: %2d / %2ds] Double-talk active... (Keep talking naturally)\n", cur_sec, record_sec);
                }
                fflush(stdout);
            }
            if (target_samples > 0 && recorded_samples >= target_samples) {
                printf("\n[DUT-Record] Target %u seconds completed!\n", record_sec);
                fflush(stdout);
                if (record_exit) g_running = false;
            }
        }
    }

    printf("\n[DUT] Shutting down...\n");
    g_running = false;
    pthread_join(spk_tid, NULL);
    if (g_cfg.enable_nvidia) {
        nvidia_bridge_stop(&g_nv_bridge);
    }

    dut_dsp_destroy(&dsp);
    if (fp_inject) fclose(fp_inject);
    if (fp_record_raw) {
        write_wav_header(fp_record_raw, recorded_samples, P2P_SAMPLE_RATE, (uint16_t)g_cfg.mic_channels);
        fclose(fp_record_raw);
        printf("[DUT-Main] Finalized Raw WAV: %s (%.1f s)\n", raw_multi_path, (float)recorded_samples / P2P_SAMPLE_RATE);
    }
    if (fp_record_err) {
        write_wav_header(fp_record_err, recorded_samples, P2P_SAMPLE_RATE, 1);
        fclose(fp_record_err);
        printf("[DUT-Main] Finalized Linear Error WAV: %s (%.1f s)\n", raw_err_path, (float)recorded_samples / P2P_SAMPLE_RATE);
    }
    if (fp_record_clean) {
        uint32_t final_clean_samples = g_cfg.enable_nvidia ? g_nv_bridge.recorded_samples : recorded_samples;
        write_wav_header(fp_record_clean, final_clean_samples, P2P_SAMPLE_RATE, 1);
        fclose(fp_record_clean);
        printf("[DUT-Main] Finalized 3A Clean WAV: %s (%.1f s)\n", raw_clean_path, (float)final_clean_samples / P2P_SAMPLE_RATE);
    }
    close(send_sock);
    if (g_mic_pipe) pclose(g_mic_pipe);
    if (g_spk_pipe) pclose(g_spk_pipe);

    return 0;
}
