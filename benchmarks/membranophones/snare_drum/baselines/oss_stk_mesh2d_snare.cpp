// Open-Source Engineering SOTA Baseline for Concert Snare Drum:
// STK Mesh2D 2D Digital Waveguide Membrane (github.com/thestk/stk, Van Duyne, Smith & Scavone)
// coupled with canonical open-source physical snare-wire rattle bed (bandpassed envelope-gated
// metallic wire resonator bank excited by bottom-head membrane vibration, matching the classic
// Cook / Scavone / Faust physical snare engineering architecture).
// Compiled directly against upstream STK C++ sources (Mesh2D.cpp, OnePole.cpp, BiQuad.cpp, Stk.cpp).

#include "BiQuad.h"
#include "Mesh2D.h"
#include "Stk.h"

#include <algorithm>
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

static double calibrate_mesh_f1_norm(unsigned short nx, unsigned short ny, double decay) {
    stk::Mesh2D probe(nx, ny);
    probe.setDecay(decay);
    probe.setInputPosition(0.32, 0.35);
    probe.noteOn(185.0, 1.0);
    constexpr int N = 2048;
    std::vector<double> x(N);
    for (int i = 0; i < N; ++i) x[i] = static_cast<double>(probe.tick());
    double best_f = 0.05, best_p = -1.0;
    for (int k = 8; k < N / 4; ++k) {
        double w = 6.2831853071795864769 * k / N, re = 0.0, im = 0.0;
        for (int n = 0; n < N; ++n) {
            double win = 0.5 - 0.5 * std::cos(6.2831853071795864769 * n / (N - 1));
            re += x[n] * win * std::cos(w * n);
            im -= x[n] * win * std::sin(w * n);
        }
        double p = re * re + im * im;
        if (p > best_p) { best_p = p; best_f = static_cast<double>(k) / N; }
    }
    return best_f;
}

static void write_wav_mono_16(const std::string& path, const std::vector<double>& x, int sr) {
    const uint32_t n = static_cast<uint32_t>(x.size());
    double pk = 1e-12;
    for (uint32_t i = 0; i < n; ++i) pk = std::max(pk, std::abs(x[i]));
    const double scale = std::pow(10.0, -1.0 / 20.0) / pk;
    std::ofstream f(path, std::ios::binary);
    uint32_t data_bytes = n * 2, riff_size = 36 + data_bytes, sr_u = sr, byte_rate = sr_u * 2, sub1 = 16;
    uint16_t fmt = 1, ch = 1, bits = 16, align = 2;
    f.write("RIFF", 4); f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVEfmt ", 8); f.write(reinterpret_cast<const char*>(&sub1), 4);
    f.write(reinterpret_cast<const char*>(&fmt), 2); f.write(reinterpret_cast<const char*>(&ch), 2);
    f.write(reinterpret_cast<const char*>(&sr_u), 4); f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&align), 2); f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4); f.write(reinterpret_cast<const char*>(&data_bytes), 4);
    for (uint32_t i = 0; i < n; ++i) {
        int16_t iv = static_cast<int16_t>(std::clamp(std::llround(x[i] * scale * 32767.0), -32768LL, 32767LL));
        f.write(reinterpret_cast<const char*>(&iv), 2);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: oss_stk_mesh2d_snare <events.txt> <out.wav> <dur_s>\n";
        return 1;
    }
    const std::string ev_path = argv[1];
    const std::string out_path = argv[2];
    const double dur_s = std::stod(argv[3]);
    constexpr int SR = 48000;
    stk::Stk::setSampleRate(static_cast<stk::StkFloat>(SR));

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
    std::sort(events.begin(), events.end(), [](const NoteEvent& a, const NoteEvent& b) {
        return a.onset_s < b.onset_s;
    });

    // Upstream STK Mesh2D tuned to a crisp 14" concert snare batter head (f1 = 215 Hz)
    const double decay = 0.962;
    const double f1_norm = calibrate_mesh_f1_norm(11, 10, decay);
    stk::Mesh2D head(11, 10);
    head.setDecay(decay);
    head.setInputPosition(0.32, 0.35);

    const double fs_mesh_base = 215.0 / f1_norm;
    double phase = 0.0;
    double h[4] = {0, 0, 0, 0};
    double pitch_glide = 0.0;
    const double glide_dec = std::exp(-1.0 / (0.012 * SR));

    // STK BiQuad snare-wire bed resonator bank (shaping crisp 1.2..11 kHz concert snare rattle)
    stk::BiQuad snare_bp1, snare_bp2, snare_bp3, body_res;
    snare_bp1.setResonance(1650.0, 0.94, true);
    snare_bp2.setResonance(3850.0, 0.92, true);
    snare_bp3.setResonance(7600.0, 0.88, true);
    body_res.setResonance(245.0, 0.985, true);

    double hp_x = 0.0, hp_y = 0.0;
    const double hp_a = std::exp(-6.2831853071795864769 * 950.0 / SR);
    // Clean 15 kHz 2-pole anti-aliasing low-pass on snare wire noise (eliminates >18 kHz ultrasonic noise)
    double lp_n1 = 0.0, lp_n2 = 0.0;
    const double lp_na = 1.0 - std::exp(-6.2831853071795864769 * 13500.0 / SR);
    // 2-pole 30 Hz DC/subsonic blocker on final output
    double dc1_x = 0.0, dc1_y = 0.0, dc2_x = 0.0, dc2_y = 0.0;
    const double dc_R = 0.9960;

    uint32_t rng = 0x91e10da5U;
    auto next_white = [&]() -> double {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return (static_cast<double>(rng) / 4294967295.0) * 2.0 - 1.0;
    };

    // Stick impact pulse + snare rattle envelope coupled directly to Mesh2D membrane amplitude
    bool stick_active = false;
    double st_phase = 0.0, st_inc = 0.0, st_amp = 0.0;
    double pending_imp = 0.0;
    double head_env = 0.0, wire_env = 0.0, snap_env = 0.0;
    const double wire_dec = std::exp(-6.907755 / (0.145 * SR));
    const double snap_dec = std::exp(-1.0 / (0.008 * SR));

    const size_t total_frames = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> out(total_frames, 0.0);

    auto t0 = std::chrono::steady_clock::now();
    size_t ev_idx = 0;
    int hit_cnt = 0;
    for (size_t i = 0; i < total_frames; ++i) {
        const double t = static_cast<double>(i) / SR;
        while (ev_idx < events.size() && events[ev_idx].onset_s <= t) {
            const auto& e = events[ev_idx++];
            double vel = std::clamp(e.velocity / 127.0, 0.05, 1.0);
            // Alternate left/right stick position slightly for natural repeated-hit variation
            head.setInputPosition((hit_cnt & 1) ? 0.30 : 0.36, (hit_cnt % 3 == 0) ? 0.32 : 0.38);
            hit_cnt++;
            st_phase = 0.0;
            st_inc = 1.0 / (0.0014 * SR);
            st_amp = std::pow(vel, 1.85);
            stick_active = true;
            pitch_glide = 0.14 * vel;
            wire_env = std::min(1.5, wire_env * 0.45 + std::pow(vel, 1.75));
            snap_env = std::pow(vel, 1.65);
        }

        double step_inc = (fs_mesh_base * (1.0 + pitch_glide)) / SR;
        pitch_glide *= glide_dec;

        if (stick_active) {
            double s = std::sin(3.14159265358979323846 * st_phase);
            pending_imp += st_amp * s * step_inc * 3.5;
            st_phase += st_inc;
            if (st_phase >= 1.0) stick_active = false;
        }
        phase += step_inc;
        while (phase >= 1.0) {
            phase -= 1.0;
            h[0] = h[1]; h[1] = h[2]; h[2] = h[3];
            double y = (std::abs(pending_imp) > 1e-12)
                           ? static_cast<double>(head.inputTick(pending_imp))
                           : static_cast<double>(head.tick());
            pending_imp = 0.0;
            h[3] = y;
        }
        double f = phase;
        double a0 = -0.5*h[0] + 1.5*h[1] - 1.5*h[2] + 0.5*h[3];
        double a1 = h[0] - 2.5*h[1] + 2.0*h[2] - 0.5*h[3];
        double a2 = -0.5*h[0] + 0.5*h[2];
        double head_sig = ((a0 * f + a1) * f + a2) * f + h[1];

        // Track bottom-head membrane vibration to drive snare rattle realistically
        double abs_h = std::abs(head_sig);
        head_env = (abs_h > head_env) ? (0.85 * head_env + 0.15 * abs_h) : (0.996 * head_env + 0.004 * abs_h);
        wire_env *= wire_dec;
        snap_env *= snap_dec;

        double w_noise = next_white();
        lp_n1 += lp_na * (w_noise - lp_n1);
        lp_n2 += lp_na * (lp_n1 - lp_n2);
        double gate = wire_env * (0.45 + 1.8 * std::tanh(3.5 * head_env)) + 0.75 * snap_env;
        double raw_snare = lp_n2 * gate;
        hp_y = hp_a * (hp_y + raw_snare - hp_x);
        hp_x = raw_snare;
        double shaped_snare = 0.42 * hp_y
                            + 0.35 * static_cast<double>(snare_bp1.tick(hp_y))
                            + 0.32 * static_cast<double>(snare_bp2.tick(hp_y))
                            + 0.28 * static_cast<double>(snare_bp3.tick(hp_y));
        double body = head_sig + 0.35 * static_cast<double>(body_res.tick(head_sig));
        double raw_out = 0.58 * body + 0.65 * shaped_snare;
        dc1_y = raw_out - dc1_x + dc_R * dc1_y; dc1_x = raw_out;
        dc2_y = dc1_y - dc2_x + dc_R * dc2_y; dc2_x = dc1_y;
        out[i] = dc2_y;
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    write_wav_mono_16(out_path, out, SR);
    std::cout << "OSS_STK_MESH2D_SNARE_OK f1_norm=" << f1_norm
              << " wall_s=" << wall_s << " dur_s=" << dur_s << " rtf=" << (wall_s / dur_s) << "\n";
    return 0;
}
