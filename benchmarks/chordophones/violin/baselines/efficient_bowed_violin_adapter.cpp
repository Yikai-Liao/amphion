// Academic SOTA #2 Thin MIDI Driver for REAL UNMODIFIED UPSTREAM Nemus-Project/EfficientBowedString
// Upstream repo: https://github.com/Nemus-Project/EfficientBowedString
// Upstream commit SHA: 0b3a4014a3f588b1549e146e87f0f2dcaf86a4c2
// Authors: Riccardo Russo & Silvin Willemsen ("Efficient Simulation of the Bowed String in Modal Form")
//
// Compiles and links 100% UNMODIFIED upstream ModalStiffStringProcessor.cpp directly via a 15-line
// headless JuceHeader.h shim, instantiated with the exact Desvages/Russo violin string physical SI
// parameters from upstream MatlabCode/ViolinModalStrings.m (G3/D4/A4/E5 radius, rho, T0, E, L=0.32 m)
// and effective stopped string length L = L_open * (f_open / f_target) as in ViolinModalStrings.m:59.
//
// Compile:
//   g++ -O3 -march=native -std=c++17 \
//       -Ibenchmarks/chordophones/violin/baselines/juce_shim \
//       -Ibenchmarks/_upstream/EfficientBowedString/RealTimeImpl/EfficientBowedString/Source \
//       benchmarks/chordophones/violin/baselines/efficient_bowed_violin_adapter.cpp \
//       benchmarks/_upstream/EfficientBowedString/RealTimeImpl/EfficientBowedString/Source/ModalStiffStringProcessor.cpp \
//       -lm -o benchmarks/_upstream/bin/efficient_bowed_violin
// Run:
//   benchmarks/_upstream/bin/efficient_bowed_violin score.mid out.wav 20.0

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ModalStiffStringProcessor.h"

namespace {

struct MidiEvent { double time_s; int type; int d1; int d2; };
uint32_t rbe32(const uint8_t* p) { return (uint32_t(p[0])<<24)|(uint32_t(p[1])<<16)|(uint32_t(p[2])<<8)|p[3]; }
uint16_t rbe16(const uint8_t* p) { return (uint16_t(p[0])<<8)|p[1]; }
uint32_t rvlq(const std::vector<uint8_t>& b, size_t& pos) {
    uint32_t v=0; while(pos<b.size()){ uint8_t c=b[pos++]; v=(v<<7)|(c&0x7Fu); if(!(c&0x80u)) break; } return v;
}

std::vector<MidiEvent> parse_midi(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open MIDI: " + path);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
    uint32_t hl = rbe32(&b[4]), nt = rbe16(&b[10]), ppq = rbe16(&b[12]);
    struct Raw { uint64_t tick; int type; int d1; int d2; };
    std::vector<Raw> raw;
    size_t pos = 8 + hl;
    for (uint32_t i = 0; i < nt && pos + 8 <= b.size(); ++i) {
        uint32_t tl = rbe32(&b[pos + 4]); pos += 8;
        size_t end = std::min(b.size(), pos + size_t(tl));
        uint64_t tk = 0; uint8_t run = 0;
        while (pos < end) {
            tk += rvlq(b, pos); if (pos >= end) break;
            uint8_t st = b[pos]; if (st & 0x80u) { pos++; if (st < 0xF0u) run = st; } else st = run;
            if (st == 0xFFu) {
                uint8_t m = b[pos++]; uint32_t l = rvlq(b, pos);
                if (m == 0x51u && l == 3 && pos + 3 <= end)
                    raw.push_back({tk, 0, (b[pos]<<16)|(b[pos+1]<<8)|b[pos+2], 0});
                pos += l;
            } else if (st == 0xF0u || st == 0xF7u) { pos += rvlq(b, pos); }
            else {
                uint8_t cmd = st & 0xF0u;
                if (cmd == 0xC0u || cmd == 0xD0u) pos++;
                else {
                    uint8_t d1 = b[pos++], d2 = b[pos++];
                    if (cmd == 0x90u && d2 > 0) raw.push_back({tk, 4, d1, d2});
                    else if (cmd == 0x80u || (cmd == 0x90u && d2 == 0)) raw.push_back({tk, 1, d1, 0});
                    else if (cmd == 0xE0u) raw.push_back({tk, 2, ((int(d2)<<7)|int(d1)) - 8192, 0});
                    else if (cmd == 0xB0u && d1 == 11) raw.push_back({tk, 3, d2, 0});
                }
            }
        }
        pos = end;
    }
    std::stable_sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) {
        return a.tick != b.tick ? a.tick < b.tick : a.type < b.type;
    });
    double tempo = 500000.0, sec = 0.0; uint64_t pt = 0;
    std::vector<MidiEvent> out;
    for (const auto& r : raw) {
        sec += double(r.tick - pt) * (tempo / 1e6) / double(ppq); pt = r.tick;
        if (r.type == 0 && r.d1 > 0) tempo = double(r.d1);
        else if (r.type != 0) out.push_back({sec, r.type, r.d1, r.d2});
    }
    return out;
}

void write_wav24(const std::string& path, const std::vector<double>& x, int sr) {
    double pk = 1e-12; for (double v : x) pk = std::max(pk, std::abs(v));
    double sc = (pk > 0.95) ? (0.95 / pk) : 1.0;
    uint32_t n = uint32_t(x.size()), db = n * 3, rs = 36 + db;
    std::ofstream f(path, std::ios::binary);
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    f.write("RIFF", 4); w32(rs); f.write("WAVE", 4);
    f.write("fmt ", 4); w32(16); w16(1); w16(1); w32(sr); w32(sr * 3); w16(3); w16(24);
    f.write("data", 4); w32(db);
    for (double v : x) {
        int32_t iv = int32_t(std::llround(std::clamp(v * sc, -0.999999, 0.999999) * 8388607.0));
        uint8_t c[3] = {uint8_t(iv & 0xFF), uint8_t((iv >> 8) & 0xFF), uint8_t((iv >> 16) & 0xFF)};
        f.write(reinterpret_cast<const char*>(c), 3);
    }
}

// Exact Desvages / Russo Violin string physical SI constants from upstream MatlabCode/ViolinModalStrings.m:
//   G3 (0): r=4.25e-4, rho=4916.7, T=43.9,  E=4.79e9,  baseL=0.32
//   D4 (1): r=4.40e-4, rho=2647.1, T=56.88, E=4.56e9,  baseL=0.32
//   A4 (2): r=3.00e-4, rho=2546.5, T=57.10, E=19.5e9,  baseL=0.32
//   E5 (3): r=1.65e-4, rho=4793.6, T=73.00, E=62.5e9,  baseL=0.32
struct ViolinStringSpec {
    const char* name;
    float radius, density, tension, young_mod;
    float base_fb;
    float excit_frac; // normalized position along string (from upstream ViolinModalStrings.m)
    float read_frac;
};
static const ViolinStringSpec kViolinStrings[4] = {
    {"ViolinG3", 4.25e-4f, 4916.7f, 43.90f, 4.79e9f, 7.2f, 0.833f, 0.33f},
    {"ViolinD4", 4.40e-4f, 2647.1f, 56.88f, 4.56e9f, 7.6f, 0.833f, 0.33f},
    {"ViolinA4", 3.00e-4f, 2546.5f, 57.10f, 19.5e9f, 8.0f, 0.833f, 0.33f},
    {"ViolinE5", 1.65e-4f, 4793.6f, 73.00f, 62.5e9f, 8.2f, 0.833f, 0.33f},
};

int select_string(int midi) {
    if (midi >= 76) return 3;
    if (midi >= 69) return 2;
    if (midi >= 62) return 1;
    return 0;
}

// Compute exact string length L so unmodified ModalStiffStringProcessor fundamental = f_target
// (Note: upstream ModalStiffStringProcessor computes omega_1 = c * pi / L where c = sqrt(T / (rho * pi * r^2)))
float exact_length_for_freq(const ViolinStringSpec& sp, double f_target) {
    double area = M_PI * double(sp.radius) * double(sp.radius);
    double lin_dens = double(sp.density) * area;
    double c = std::sqrt(double(sp.tension) / lin_dens);
    return float(c / (2.0 * f_target));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: efficient_bowed_violin score.mid out.wav duration_s\n"; return 1; }
    const int sr = 48000;
    const int os_fac = 4; // 4x oversampling (exact upstream ViolinModalStrings.m osFac = 4)
    const double dur_s = std::stod(argv[3]);
    const size_t total = size_t(std::llround(dur_s * sr));
    auto events = parse_midi(argv[1]);

    // 2 alternating voices so rapid 16th-note transitions crossfade cleanly without reset clicks
    Global::Strings::String init_str(1, "ViolinA4", 3.0e-4f, 2546.5f, 57.1f, 19.5e9f, 0.32f);
    std::unique_ptr<ModalStiffStringProcessor> voices[2] = {
        std::make_unique<ModalStiffStringProcessor>(double(sr * os_fac), &init_str),
        std::make_unique<ModalStiffStringProcessor>(double(sr * os_fac), &init_str),
    };
    Global::Strings::String v_specs[2] = { init_str, init_str };
    bool v_active[2] = {false, false};
    bool v_gate[2] = {false, false};
    int v_note[2] = {-1, -1};
    int v_str_idx[2] = {2, 2};
    double v_vel[2] = {0.7, 0.7};
    double v_len[2] = {0.32, 0.32};
    double v_vb[2] = {0.0, 0.0};
    double v_fb[2] = {0.0, 0.0};
    double v_env[2] = {0.0, 0.0};
    double v_dir[2] = {1.0, -1.0};
    int active_v = 0;
    int bow_dir = 1;

    for (int v = 0; v < 2; ++v) {
        voices[v]->SetGain(1.0f);
        voices[v]->SetPlayState(false);
    }

    struct Sched { size_t samp; int type; int d1; int d2; };
    std::vector<Sched> sched;
    for (const auto& e : events) sched.push_back({size_t(std::llround(e.time_s * sr)), e.type, e.d1, e.d2});

    std::vector<double> out(total, 0.0);
    double cur_bend = 0.0, cur_cc11 = 0.78, smooth_cc11 = 0.78;
    const double a_c = 1.0 - std::exp(-1.0 / (0.015 * sr));
    const double a_vb_up = 1.0 - std::exp(-1.0 / (0.012 * sr));
    const double a_vb_dn = 1.0 - std::exp(-1.0 / (0.010 * sr));
    const double a_env_up = 1.0 - std::exp(-1.0 / (0.002 * sr));
    const double a_env_dn = 1.0 - std::exp(-1.0 / (0.020 * sr));

    // Mild 20 Hz DC blocker
    double hp_x1 = 0.0, hp_y1 = 0.0;
    const double hp_r = 1.0 - 2.0 * M_PI * 20.0 / sr;

    auto t0 = std::chrono::steady_clock::now();
    size_t idx = 0;
    for (size_t n = 0; n < total; ++n) {
        while (idx < sched.size() && sched[idx].samp <= n) {
            const auto& e = sched[idx++];
            if (e.type == 2) {
                cur_bend = (double(e.d1) / 8192.0) * 2.0;
            } else if (e.type == 3) {
                cur_cc11 = double(e.d1) / 127.0;
            } else if (e.type == 4) {
                if (v_gate[active_v]) v_gate[active_v] = false;
                active_v ^= 1;
                bow_dir = -bow_dir;
                int sidx = select_string(e.d1);
                const auto& sp = kViolinStrings[sidx];
                double f_target = 440.0 * std::pow(2.0, (double(e.d1) + cur_bend - 69.0) / 12.0);
                float L = exact_length_for_freq(sp, f_target);
                v_specs[active_v] = Global::Strings::String(sidx + 1, sp.name, sp.radius, sp.density, sp.tension, sp.young_mod, L);
                voices[active_v]->SetString(&v_specs[active_v]);
                voices[active_v]->SetInputPos(sp.excit_frac);
                voices[active_v]->SetReadPos(sp.read_frac);
                voices[active_v]->SetGain(1.0f);
                // Match upstream ViolinModalStrings.m:152: Bilbao friction peaks at |eta|=1/sqrt(2a)=0.071 m/s,
                // so always initiate stick-slip grab near startVb=0.075 m/s before ramping up to maxVb<=0.21 m/s!
                double vel_n = std::clamp(double(e.d2) / 127.0, 0.15, 1.0);
                double len_ratio = std::sqrt(std::clamp(double(L) / 0.32, 0.35, 1.05));
                double init_vb = double(bow_dir) * 0.075;
                double init_fb = double(sp.base_fb) * len_ratio * (0.72 + 0.30 * vel_n);
                voices[active_v]->SetBowSpeed(float(init_vb));
                voices[active_v]->SetBowPressure(float(init_fb));
                voices[active_v]->SetPlayState(true);
                v_active[active_v] = true;
                v_gate[active_v] = true;
                v_note[active_v] = e.d1;
                v_str_idx[active_v] = sidx;
                v_vel[active_v] = vel_n;
                v_len[active_v] = double(L);
                v_vb[active_v] = init_vb;
                v_fb[active_v] = init_fb;
                v_env[active_v] = 0.0;
                v_dir[active_v] = double(bow_dir);
            } else if (e.type == 1) {
                for (int v = 0; v < 2; ++v) {
                    if (v_gate[v] && v_note[v] == e.d1) v_gate[v] = false;
                }
            }
        }
        smooth_cc11 += a_c * (cur_cc11 - smooth_cc11);

        double sample_sum = 0.0;
        for (int v = 0; v < 2; ++v) {
            if (!v_active[v]) continue;
            const auto& sp = kViolinStrings[v_str_idx[v]];
            // Scale normalized bow force gently as sqrt(L/0.32) so both open & high stopped notes stay inside [F_min, F_max]
            double len_ratio = std::sqrt(std::clamp(v_len[v] / 0.32, 0.35, 1.05));
            if (v_gate[v]) {
                double dyn = std::clamp(0.65 * v_vel[v] + 0.35 * smooth_cc11, 0.15, 1.0);
                // Smooth Schelleng-corridor bow velocity & pressure (ViolinModalStrings.m: vb in [0.07, 0.21] m/s)
                double target_vb = v_dir[v] * (0.065 + 0.145 * dyn);
                double target_fb = double(sp.base_fb) * len_ratio * (0.72 + 0.32 * dyn);
                v_vb[v] += a_vb_up * (target_vb - v_vb[v]);
                v_fb[v] += a_vb_up * (target_fb - v_fb[v]);
                v_env[v] += a_env_up * (1.0 - v_env[v]);
            } else {
                v_vb[v] += a_vb_dn * (0.0 - v_vb[v]);
                v_fb[v] += a_vb_dn * (double(sp.base_fb) * len_ratio * 0.25 - v_fb[v]);
                v_env[v] += a_env_dn * (0.0 - v_env[v]);
                if (v_env[v] < 1e-4) {
                    voices[v]->SetPlayState(false);
                    v_active[v] = false;
                    continue;
                }
            }
            voices[v]->SetBowSpeed(float(v_vb[v]));
            voices[v]->SetBowPressure(float(v_fb[v]));
            double acc = 0.0;
            for (int os = 0; os < os_fac; ++os) {
                voices[v]->ComputeState();
                float y = voices[v]->ReadOutput();
                if (std::isfinite(y)) acc += double(y);
            }
            sample_sum += v_env[v] * (acc / os_fac);
        }
        double yf = sample_sum - hp_x1 + hp_r * hp_y1;
        hp_x1 = sample_sum; hp_y1 = yf;
        out[n] = yf;
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    write_wav24(argv[2], out, sr);
    std::cout << std::fixed << std::setprecision(6)
              << "{\"engine\":\"efficient_bowed_violin\",\"sample_rate_native\":" << sr
              << ",\"oversampling\":" << os_fac
              << ",\"wall_s\":" << wall_s << ",\"audio_s\":" << dur_s
              << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
