// Academic SOTA #1 Thin MIDI Adapter for REAL UNMODIFIED UPSTREAM gperciva/artifastring (Violin)
// Upstream repo: https://github.com/gperciva/artifastring (Graham Percival, PhD 2013, GPL-3.0)
// Upstream commit SHA: 78ed7f58b37f6dfe8421f66232cd8cce74d61fe5
// Links directly against unmodified benchmarks/_upstream/bin/libartifastring.a + -lfftw3f
// Uses native ArtifastringInstrument(Violin, 0) with measured FFT-convolved violin body IR (BODY_VIOLIN_S_1),
// physical violin G3/D4/A4/E5 strings, midi2pos() finger placement, and smooth bow_accel() trajectories.
//
// Compile:
//   g++ -O3 -march=native -std=c++17 \
//       -I/home/lyk/code/amphion/benchmarks/_upstream/artifastring \
//       -I/home/lyk/code/amphion/benchmarks/_upstream/artifastring/artifastring \
//       artifastring_violin_adapter.cpp \
//       /home/lyk/code/amphion/benchmarks/_upstream/bin/libartifastring.a -lfftw3f -lm \
//       -o /home/lyk/code/amphion/benchmarks/_upstream/bin/artifastring_violin
// Run:
//   /home/lyk/code/amphion/benchmarks/_upstream/bin/artifastring_violin score.mid out_44k.wav 20.0

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "artifastring/artifastring_instrument.h"
#include "artifastring/midi_pos.h"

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

// Standard Violin open string MIDI pitches: G3=55 (0), D4=62 (1), A4=69 (2), E5=76 (3)
int select_violin_string(int midi) {
    if (midi >= 76) return 3; // E5 string
    if (midi >= 69) return 2; // A4 string
    if (midi >= 62) return 1; // D4 string
    return 0;                 // G3 string
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: artifastring_violin score.mid out_44k.wav duration_s\n"; return 1; }
    const int sr = ARTIFASTRING_INSTRUMENT_SAMPLE_RATE; // 44100 Hz native
    const double dur_s = std::stod(argv[3]);
    const size_t total = size_t(std::llround(dur_s * sr));
    auto events = parse_midi(argv[1]);

    ArtifastringInstrument violin(Violin, 0);
    violin.reset();

    // Query exact physical open-string frequencies from upstream constants (zero modification)
    double open_f0[4];
    for (int s = 0; s < 4; ++s) {
        String_Physical pc = violin.get_physical_constants(s);
        open_f0[s] = (1.0 / (2.0 * double(pc.L))) * std::sqrt(double(pc.T) / double(pc.pl));
    }

    // Schelleng-corridor violin bow forces anchored to upstream actions/bow-violin-strings.actions:
    // G3=1.00 N, D4=0.48 N, A4=0.42 N, E5=0.28 N (lightened slightly on high positions to prevent crunch)
    static const float base_force[4] = {1.00f, 0.48f, 0.42f, 0.28f};

    std::vector<double> out(total, 0.0);
    const int block = 64; // ~1.45 ms control resolution
    short sbuf[block];

    auto t0 = std::chrono::steady_clock::now();
    size_t ev_idx = 0;
    int cur_str = -1;
    int cur_midi = -1;
    double cur_bend = 0.0;
    double cur_cc11 = 0.78;
    double cur_vel = 0.70;
    bool gate = false;
    int bow_dir = 1;
    float smooth_cc11 = 0.78f;

    auto compute_finger_pos = [&](int s, double midi_f) -> float {
        double f_target = 440.0 * std::pow(2.0, (midi_f - 69.0) / 12.0);
        double rel_semi = 12.0 * std::log2(f_target / open_f0[s]);
        if (rel_semi <= 0.0) return 0.0f;
        float pos_raw = std::clamp(midi2pos(float(rel_semi)), 0.0f, 0.62f);
        // Subtle compensation for Artifastring's finite string stiffness & finger-width sharpening in high positions
        double rel_comp = std::max(0.0, rel_semi - 0.14 * double(pos_raw));
        return std::clamp(midi2pos(float(rel_comp)), 0.0f, 0.62f);
    };

    auto bow_pos_for_finger = [](float fpos) -> float {
        // Keep effective relative bowing point beta_eff ~ 0.115 of stopped vibrating length
        return std::clamp(0.115f * (1.0f - fpos), 0.065f, 0.125f);
    };

    for (size_t pos = 0; pos < total; pos += block) {
        int chunk = int(std::min<size_t>(block, total - pos));
        double t_now = double(pos) / sr;
        bool new_note = false;
        bool released = false;

        while (ev_idx < events.size() && events[ev_idx].time_s <= t_now) {
            const auto& e = events[ev_idx++];
            if (e.type == 2) {
                cur_bend = (double(e.d1) / 8192.0) * 2.0;
            } else if (e.type == 3) {
                cur_cc11 = double(e.d1) / 127.0;
            } else if (e.type == 4) {
                cur_midi = e.d1;
                cur_vel = std::clamp(double(e.d2) / 127.0, 0.15, 1.0);
                gate = true;
                new_note = true;
            } else if (e.type == 1 && e.d1 == cur_midi) {
                gate = false;
                released = true;
            }
        }

        smooth_cc11 += 0.25f * (float(cur_cc11) - smooth_cc11);

        if (gate && cur_midi >= 0) {
            int target_str = select_violin_string(cur_midi);
            float fpos = compute_finger_pos(target_str, double(cur_midi) + cur_bend);
            float bpos = bow_pos_for_finger(fpos);
            // Smooth expressive dynamics driven primarily by bow velocity (Helmholtz amplitude ~ v_b)
            float dyn = std::clamp(float(0.65 * cur_vel + 0.35 * smooth_cc11), 0.15f, 1.0f);
            float len_scale = std::clamp(1.0f - 0.50f * fpos, 0.58f, 1.0f);
            float force = base_force[target_str] * len_scale * (0.48f + 0.62f * dyn);
            float speed = 0.08f + 0.56f * dyn * dyn;

            if (new_note) {
                if (cur_str >= 0 && cur_str != target_str) {
                    violin.bow(cur_str, 0.11f, 0.0f, 0.0f);
                }
                bow_dir = -bow_dir; // Natural alternating up/down strokes
                cur_str = target_str;
                violin.finger(cur_str, fpos, 1.0f);
                // Smooth bow acceleration prevents rosin crunch on rapid Mozart 16th-note changes
                violin.bow(cur_str, bpos, force * 0.85f, float(bow_dir) * speed * 0.25f);
                violin.bow_accel(cur_str, bpos, force, float(bow_dir) * speed, 20.0f);
            } else if (cur_str >= 0) {
                violin.finger(cur_str, fpos, 1.0f);
                violin.bow(cur_str, bpos, force, float(bow_dir) * speed);
            }
        } else if (released && cur_str >= 0) {
            violin.bow(cur_str, 0.11f, 0.0f, 0.0f);
            cur_str = -1;
        }

        violin.wait_samples(sbuf, chunk);
        for (int j = 0; j < chunk; ++j) {
            out[pos + j] = double(sbuf[j]) / 32768.0;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    // 1st-order 20 Hz DC-blocking high-pass filter
    double hp_x1 = 0.0, hp_y1 = 0.0;
    const double hp_r = 1.0 - 2.0 * 3.141592653589793 * 20.0 / sr;
    for (double& s : out) {
        double y = s - hp_x1 + hp_r * hp_y1;
        hp_x1 = s; hp_y1 = y; s = y;
    }
    write_wav24(argv[2], out, sr);
    std::cout << std::fixed << std::setprecision(6)
              << "{\"engine\":\"artifastring_violin\",\"sample_rate_native\":" << sr
              << ",\"wall_s\":" << wall_s << ",\"audio_s\":" << dur_s
              << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
