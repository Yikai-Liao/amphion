// Open-Source Engineering SOTA #2 Thin MIDI Driver for UNMODIFIED upstream STK stk::Bowed (Violin)
// Upstream repo: https://github.com/thestk/stk (Perry R. Cook & Gary P. Scavone, 1995-2023; Esteban Maestre violin body biquads)
// Upstream commit SHA: 6aacd357d76250bb7da2b1ddf675651828784bbc
// Links directly against unmodified benchmarks/_upstream/bin/libstk_full.a at canonical 44100 Hz
// (matching Esteban Maestre's 6 cascaded violin body biquads designed for 44.1 kHz).
//
// Compile:
//   g++ -O3 -march=native -std=c++17 -D__LITTLE_ENDIAN__ \
//       -I/home/lyk/code/amphion/benchmarks/_upstream/stk/include \
//       stk_bowed_violin_render.cpp \
//       /home/lyk/code/amphion/benchmarks/_upstream/bin/libstk_full.a -lm \
//       -o /home/lyk/code/amphion/benchmarks/_upstream/bin/stk_bowed_violin
// Run:
//   /home/lyk/code/amphion/benchmarks/_upstream/bin/stk_bowed_violin score.mid out_44k.wav 20.0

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

#include "Bowed.h"
#include "Stk.h"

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

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: stk_bowed_violin score.mid out_44k.wav duration_s\n"; return 1; }
    // Canonical 44100 Hz matching Esteban Maestre's 6 cascaded violin body biquads in upstream Bowed.cpp
    const int sr = 44100;
    const double dur_s = std::stod(argv[3]);
    const size_t total = size_t(std::llround(dur_s * sr));
    auto events = parse_midi(argv[1]);

    stk::Stk::setSampleRate(sr);
    stk::Stk::setRawwavePath("/home/lyk/code/amphion/benchmarks/_upstream/stk/rawwaves/");
    // Two alternating bowed voices for smooth legato/staccato articulation without delay-clear clicks
    stk::Bowed voices[2] = { stk::Bowed(180.0), stk::Bowed(180.0) };
    for (int v = 0; v < 2; ++v) {
        voices[v].controlChange(2, 66.0);  // Canonical violin bow pressure
        voices[v].controlChange(4, 17.0);  // Bow position (~0.133 betaRatio)
        voices[v].controlChange(1, 0.0);   // Score pitchwheel supplies real vibrato
    }

    struct Sched { size_t samp; int type; int d1; int d2; };
    std::vector<Sched> sched;
    for (const auto& e : events) sched.push_back({size_t(std::llround(e.time_s * sr)), e.type, e.d1, e.d2});

    std::vector<double> out(total, 0.0);
    int active_voice = 0;
    int voice_note[2] = {-1, -1};
    bool voice_gate[2] = {false, false};
    double voice_vel[2] = {0.7, 0.7};
    double cur_bend = 0.0, cur_cc11 = 0.78, smooth_cc11 = 0.78;
    const double a_c = 1.0 - std::exp(-1.0 / (0.012 * sr));

    // Mild 1-pole 20 Hz DC blocker
    double hp_x1 = 0.0, hp_y1 = 0.0;
    const double hp_r = 1.0 - 2.0 * M_PI * 20.0 / sr;

    // Upstream Bowed.cpp:99 computes baseDelay = sr/f - 4.0, which leaves high violin notes
    // ~25 cents sharp at 44.1 kHz because actual filter+interp loop delay is ~3.05 samples.
    // Compensate cleanly via exact inverse mapping f_in = sr / (sr/f_target + 0.92).
    auto stk_tuned_freq = [sr](double f_target) -> double {
        return double(sr) / (double(sr) / f_target + 0.92);
    };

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
                // Stop previous active voice smoothly and switch to alternate voice
                if (voice_gate[active_voice]) {
                    voices[active_voice].stopBowing(0.0045);
                    voice_gate[active_voice] = false;
                }
                active_voice ^= 1;
                voice_note[active_voice] = e.d1;
                voice_vel[active_voice] = std::clamp(double(e.d2) / 127.0, 0.15, 1.0);
                voice_gate[active_voice] = true;
                double f = stk_tuned_freq(440.0 * std::pow(2.0, (double(e.d1) + cur_bend - 69.0) / 12.0));
                double amp = 0.22 + 0.74 * voice_vel[active_voice];
                voices[active_voice].clear();
                voices[active_voice].controlChange(2, 58.0 + 20.0 * voice_vel[active_voice]);
                voices[active_voice].setFrequency(f);
                voices[active_voice].startBowing(amp, 0.0040 + 0.0030 * voice_vel[active_voice]);
            } else if (e.type == 1) {
                for (int v = 0; v < 2; ++v) {
                    if (voice_gate[v] && voice_note[v] == e.d1) {
                        voices[v].stopBowing(0.0040);
                        voice_gate[v] = false;
                    }
                }
            }
        }
        smooth_cc11 += a_c * (cur_cc11 - smooth_cc11);
        for (int v = 0; v < 2; ++v) {
            if (voice_gate[v] && voice_note[v] >= 0) {
                double f = stk_tuned_freq(440.0 * std::pow(2.0, (double(voice_note[v]) + cur_bend - 69.0) / 12.0));
                voices[v].controlChange(101, f);
                double dyn = std::clamp(0.60 * voice_vel[v] + 0.40 * smooth_cc11, 0.15, 1.0);
                voices[v].controlChange(100, std::clamp(22.0 + 104.0 * dyn, 16.0, 127.0));
            }
        }
        double y = 0.5 * (double(voices[0].tick()) + double(voices[1].tick()));
        double yf = y - hp_x1 + hp_r * hp_y1;
        hp_x1 = y; hp_y1 = yf;
        out[n] = yf;
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    write_wav24(argv[2], out, sr);
    std::cout << std::fixed << std::setprecision(6)
              << "{\"engine\":\"stk_bowed_violin\",\"sample_rate_native\":" << sr
              << ",\"wall_s\":" << wall_s << ",\"audio_s\":" << dur_s
              << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
