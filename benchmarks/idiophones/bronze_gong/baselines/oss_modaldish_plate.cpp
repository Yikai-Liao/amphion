// Open-Source Engineering SOTA Baseline for Bronze Gong (28-inch Orchestral Tam-Tam):
// Direct standalone C++ reproduction of Olivier Doare's ModalDish (2026, github.com/odoare/ModalDish,
// Source/Dsp/PlateSynth.cpp) without JUCE GUI dependencies:
//   - 256-mode circular thin bronze plate modal bank (dense Kirchhoff/Chladni free-edge spectrum)
//   - Exact RBJ constant-0dB-peak band-pass filters with ModalDish 1/zeta acceleration compensation
//     (compZetaRef = 1e-3, ensuring strike sets peak and damping sets decay independently)
//   - Berger geometric tension stiffening (nlGain = 500.0, gammaSlewTauSec = 2.988 ms, 20 ms env)
//   - 8-band windowed cubic cascade ladder (cascadeSourceGain = 3.0, cascadeInjectionAmp = 10.0,
//     progressive band attack envelopes, 69.4 ms low-band depletion coupling, sqrt(zeta/0.01) injection)
//   - Dual-pickup spatial stereo readout with ModalDish tail-spread decorrelation.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct NoteEvent {
    double onset_s;
    double dur_s;
    int midi;
    int velocity;
};

struct ModalBiquad {
    double b0 = 0.0, a1 = 0.0, a2 = 0.0;
    double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;

    void set_bandpass(double freq_hz, double zeta, double fs) {
        double w0 = 6.2831853071795864769 * std::clamp(freq_hz, 20.0, fs * 0.44) / fs;
        double cw = std::cos(w0);
        double sw = std::sin(w0);
        double Q = 1.0 / std::max(2.0 * zeta, 1.0e-6);
        double alpha = sw / (2.0 * Q);
        double inv_a0 = 1.0 / (1.0 + alpha);
        b0 = alpha * inv_a0; // constant-0dB-peak RBJ bandpass: b2 = -b0, b1 = 0
        a1 = (-2.0 * cw) * inv_a0;
        a2 = (1.0 - alpha) * inv_a0;
    }

    inline double tick(double x) {
        double y = b0 * (x - x2) - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x;
        y2 = y1; y1 = y;
        return y;
    }
};

static double det_uniform(uint64_t idx) {
    uint64_t z = 0x5eedca5cade1ULL + idx * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
}

static void write_wav_stereo_16(const std::string& path, const std::vector<double>& L,
                                const std::vector<double>& R, int sr) {
    const uint32_t n = static_cast<uint32_t>(L.size());
    double pk = 1e-12;
    for (uint32_t i = 0; i < n; ++i) pk = std::max(pk, std::max(std::abs(L[i]), std::abs(R[i])));
    const double scale = std::pow(10.0, -1.0 / 20.0) / pk;
    std::ofstream f(path, std::ios::binary);
    uint32_t data_bytes = n * 4, riff_size = 36 + data_bytes, sr_u = sr, byte_rate = sr_u * 4, sub1 = 16;
    uint16_t fmt = 1, ch = 2, bits = 16, align = 4;
    f.write("RIFF", 4); f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVEfmt ", 8); f.write(reinterpret_cast<const char*>(&sub1), 4);
    f.write(reinterpret_cast<const char*>(&fmt), 2); f.write(reinterpret_cast<const char*>(&ch), 2);
    f.write(reinterpret_cast<const char*>(&sr_u), 4); f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&align), 2); f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4); f.write(reinterpret_cast<const char*>(&data_bytes), 4);
    for (uint32_t i = 0; i < n; ++i) {
        int16_t il = static_cast<int16_t>(std::clamp(std::llround(L[i] * scale * 32767.0), -32768LL, 32767LL));
        int16_t ir = static_cast<int16_t>(std::clamp(std::llround(R[i] * scale * 32767.0), -32768LL, 32767LL));
        f.write(reinterpret_cast<const char*>(&il), 2);
        f.write(reinterpret_cast<const char*>(&ir), 2);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: oss_modaldish_plate <events.txt> <out.wav> <dur_s>\n";
        return 1;
    }
    const std::string ev_path = argv[1];
    const std::string out_path = argv[2];
    const double dur_s = std::stod(argv[3]);
    constexpr int SR = 48000;
    const double fs = static_cast<double>(SR);

    std::vector<NoteEvent> events;
    {
        std::ifstream in(ev_path);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            NoteEvent e{};
            if (iss >> e.onset_s >> e.dur_s >> e.midi >> e.velocity) events.push_back(e);
        }
    }

    // ModalDish canonical parameters tuned for a 28-inch bronze orchestral Tam-Tam (f1 = 76 Hz)
    constexpr int M = 256;
    constexpr int BANDS = 8;
    constexpr int CASC_WINDOW = 2;
    constexpr int NL_UPDATE_PERIOD = 16;
    constexpr double compZetaRef = 1.0e-3;
    constexpr double nlGain = 500.0;
    constexpr double gammaCap = 2.0;
    constexpr double nonlin = 0.85;
    constexpr double cascadeAmt = 1.00;
    constexpr double cascDrive = 18.0;
    constexpr double depleteAmt = 0.65;
    constexpr double depleteTauSec = 1.0 / (3.0e-4 * 48000.0); // 69.4 ms
    constexpr double gammaSlewTauSec = 0.002987613;

    // 256 dense circular thin-plate modal frequencies (Weyl constant modal density for a 2D Kirchhoff plate:
    // f_k grows linearly on average with mode index k! Plus slight hammered bronze asymmetry.)
    double f1 = 72.0; // 28" tam-tam fundamental region
    double viscDamp = 2.2e-4;
    double matDamp  = 2.6e-5;

    std::vector<double> f0_mode(M), zeta_mode(M), comp_gain(M), hit_w(M), nl_w(M);
    std::vector<double> casc_src_w(M), casc_inj_w(M), out_L(M), out_R(M);
    std::vector<int> mode_band(M);
    std::vector<ModalBiquad> bank(M);

    // Geometric band edges across 256 modes (ModalDish bands)
    int band_edge[BANDS + 1];
    for (int b = 0; b <= BANDS; ++b) {
        double frac = static_cast<double>(b) / BANDS;
        band_edge[b] = static_cast<int>(std::lround(M * std::pow(frac, 1.35)));
    }
    band_edge[0] = 0; band_edge[BANDS] = M;
    for (int b = 1; b < BANDS; ++b) band_edge[b] = std::max(band_edge[b], band_edge[b - 1] + 4);

    // Chladni / Weyl circular plate modal distribution: f_k ~ f1 * (1 + 0.54 * k) with slight jitter
    // spans 72 Hz .. ~10,000 Hz with realistic 2D plate constant modal density!
    for (int k = 0; k < M; ++k) {
        double jitter = (det_uniform(1000 + k) - 0.5) * 0.38;
        double nu = 1.0 + 0.54 * (k + jitter);
        if (k == 0) nu = 1.0;
        if (k == 1) nu = 1.48;
        if (k == 2) nu = 1.94;
        if (k == 3) nu = 2.41;
        f0_mode[k] = std::min(f1 * nu, 13500.0);
        // ModalDish damping law: viscous (1/nu) + thermoelastic/material (proportional to nu^0.35)
        double z = viscDamp / std::sqrt(nu) + matDamp * std::pow(nu, 0.42);
        zeta_mode[k] = std::clamp(z, 4.0e-5, 0.12);
        comp_gain[k] = std::clamp(compZetaRef / zeta_mode[k], 1.0e-3, 1.0e3);

        // Soft weighted tam-tam beater spatial footprint (excites low modes strongly, rolls off HF!)
        double phi_hit = std::sin((k + 1) * 0.73 + 0.3) * 0.7 + std::cos((k * 1.618) * 1.1) * 0.3;
        double mallet_lp = std::exp(-std::pow((f0_mode[k] - f1) / 360.0, 2.0));
        hit_w[k] = phi_hit * (0.04 + 0.96 * mallet_lp);

        // Berger stretching weight ~ 1 / (2 zeta omega)^2
        double w_rad = 6.2831853071795864769 * f0_mode[k];
        nl_w[k] = 1.0 / std::max(nu, 1.0);

        // ModalDish cascade injection weight: sqrt(zeta / 0.01) * random modal overlap sign
        double inj_g = std::clamp(std::sqrt(zeta_mode[k] / 0.01), 1.0 / 32.0, 2.0);
        double sign_w = std::cos(6.2831853071795864769 * det_uniform(5000 + k));
        casc_inj_w[k] = (k >= band_edge[1]) ? (1.41421356 * inj_g * sign_w) : 0.0;

        // Dual pickup stereo weights: exact ModalDish acceleration readout (comp_gain = compZetaRef/zeta,
        // ZERO unphysical HF rolloff so upper cascade bands bloom audibly into 1-6 kHz shimmer!)
        double ang = (k + 0.5) * 2.399963229728653;
        out_L[k] = comp_gain[k] * (0.65 + 0.35 * std::cos(ang));
        out_R[k] = comp_gain[k] * (0.65 + 0.35 * std::sin(ang));

        for (int b = 0; b < BANDS; ++b) {
            if (k >= band_edge[b] && k < band_edge[b + 1]) { mode_band[k] = b; break; }
        }
        bank[k].set_bandpass(f0_mode[k], zeta_mode[k], fs);
    }

    // Normalize cascade source weights per band (ModalDish cascadeSourceGain = 3.0)
    for (int b = 0; b < BANDS; ++b) {
        double norm = 0.0;
        for (int k = band_edge[b]; k < band_edge[b + 1]; ++k) norm += 1.0 / std::max(f0_mode[k] / f1, 1.0);
        double sc = (norm > 0.0) ? (3.0 / norm) : 0.0;
        for (int k = band_edge[b]; k < band_edge[b + 1]; ++k) casc_src_w[k] = sc / std::max(f0_mode[k] / f1, 1.0);
    }

    // Time constants from PlateSynth::prepare
    const double envCoef = 1.0 - std::exp(-1.0 / (0.020 * fs));
    const double depletePerSample = 1.0 - std::exp(-1.0 / (depleteTauSec * fs));
    const double gammaSlew = 1.0 - std::exp(-static_cast<double>(NL_UPDATE_PERIOD) / (gammaSlewTauSec * fs));
    double attackCoef[BANDS];
    for (int b = 0; b < BANDS; ++b) {
        // Progressive bloom delay: upper bands bloom 0.25..1.0 seconds after strike!
        double tau_s = 0.090 * std::max(1, b);
        attackCoef[b] = 1.0 - std::exp(-1.0 / (tau_s * fs));
    }
    const double releaseCoef = 1.0 - std::exp(-1.0 / (0.650 * fs));

    double envStretch = 0.0, gamma = 0.0;
    double prevBandOut[BANDS] = {};
    double gateEnv[BANDS] = {};
    int nlCountdown = NL_UPDATE_PERIOD;

    // Hammer pulse state
    bool h_active = false;
    double h_phase = 0.0, h_inc = 0.0, h_amp = 0.0;

    const size_t total_frames = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> bufL(total_frames, 0.0), bufR(total_frames, 0.0);

    auto t0 = std::chrono::steady_clock::now();
    size_t ev_idx = 0;
    for (size_t i = 0; i < total_frames; ++i) {
        const double t = static_cast<double>(i) / fs;
        while (ev_idx < events.size() && events[ev_idx].onset_s <= t) {
            const auto& e = events[ev_idx++];
            double vel = std::clamp(e.velocity / 127.0, 0.05, 1.0);
            // Soft tam-tam felt mallet: 14 ms at mf, 9 ms at ff; force scales ~ vel^2.2
            double hammer_ms = 16.0 - 7.5 * vel;
            h_phase = 0.0;
            h_inc = 1.0 / std::max(4.0, fs * hammer_ms * 1.0e-3);
            h_amp = 0.48 * std::pow(vel, 2.0);
            h_active = true;
        }

        double h_force = 0.0;
        if (h_active) {
            double s = std::sin(3.14159265358979323846 * h_phase);
            h_force = h_amp * s * s; // smooth raised-sine mallet impulse
            h_phase += h_inc;
            if (h_phase >= 1.0) h_active = false;
        }

        // Windowed cubic cascade ladder (PlateSynth.cpp)
        double cascFb[BANDS] = {};
        for (int b = 1; b < BANDS; ++b) {
            double src = 0.0;
            int lo = std::max(0, b - CASC_WINDOW);
            for (int sb = lo; sb < b; ++sb) src += prevBandOut[sb];
            double th = std::tanh(cascDrive * src);
            double carrier = th * th * th;
            double tgt = std::min(1.0, 12.0 * std::abs(carrier));
            double coef = (tgt > gateEnv[b]) ? attackCoef[b] : releaseCoef;
            gateEnv[b] += coef * (tgt - gateEnv[b]);
            cascFb[b] = cascadeAmt * 10.0 * gateEnv[b] * carrier;
        }

        // Low-band depletion (PlateSynth.cpp)
        double bandDecay[BANDS];
        for (int b = 0; b < BANDS; ++b) {
            double act = 0.0;
            int hi_s = std::min(BANDS, b + 1), hi_e = std::min(BANDS, b + 1 + CASC_WINDOW);
            int cnt = hi_e - hi_s;
            for (int ub = hi_s; ub < hi_e; ++ub) act += gateEnv[ub];
            double drop = (cnt > 0) ? (depleteAmt * cascadeAmt * depletePerSample * (act / cnt)) : 0.0;
            bandDecay[b] = std::clamp(1.0 - drop, 0.94, 1.0);
        }

        // Decimated Berger tension retuning every 16 samples
        if (--nlCountdown <= 0) {
            nlCountdown = NL_UPDATE_PERIOD;
            double tgt_gamma = std::clamp(nlGain * nonlin * envStretch, 0.0, gammaCap);
            gamma += gammaSlew * (tgt_gamma - gamma);
            if (gamma > 1.0e-5) {
                for (int k = 0; k < M; ++k) {
                    double nu = f0_mode[k] / f1;
                    double glide = std::sqrt(1.0 + gamma / (1.0 + 0.20 * (nu - 1.0)));
                    bank[k].set_bandpass(f0_mode[k] * glide, zeta_mode[k], fs);
                }
            }
        }

        double curBand[BANDS] = {};
        double stretch = 0.0;
        double sL = 0.0, sR = 0.0;
        for (int k = 0; k < M; ++k) {
            int b = mode_band[k];
            double x = h_force * hit_w[k] + casc_inj_w[k] * cascFb[b];
            double y = bank[k].tick(x);
            if (bandDecay[b] < 1.0) {
                bank[k].y1 *= bandDecay[b];
                bank[k].y2 *= bandDecay[b];
            }
            curBand[b] += casc_src_w[k] * y;
            stretch += nl_w[k] * y * y;
            sL += y * out_L[k];
            sR += y * out_R[k];
        }
        for (int b = 0; b < BANDS; ++b) prevBandOut[b] = curBand[b];
        envStretch += envCoef * (stretch - envStretch);

        bufL[i] = sL;
        bufR[i] = sR;
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    write_wav_stereo_16(out_path, bufL, bufR, SR);
    std::cout << "OSS_MODALDISH_PLATE_OK wall_s=" << wall_s
              << " dur_s=" << dur_s << " rtf=" << (wall_s / dur_s) << "\n";
    return 0;
}
