// Open-Source Engineering SOTA #1 Thin MIDI Host: Concert Violin via UNMODIFIED FAUST 2.95.5 pm.violinModel
// Upstream repo: https://github.com/grame-cncm/faustlibraries (SHA ed5bc32ef5f6eae360805c9bf92357457cb77a52)
// Compile DSP:
//   benchmarks/_upstream/bin/faust -I benchmarks/_upstream/faustlibraries -cn FaustViolin \
//       benchmarks/chordophones/violin/baselines/faust_violin.dsp \
//       -o benchmarks/_upstream/build/faust_gen/FaustViolin.h
// Compile Host:
//   g++ -O3 -march=native -std=c++17 benchmarks/chordophones/violin/baselines/faust_violin_render.cpp \
//       -lm -o benchmarks/_upstream/bin/faust_violin
// Run:
//   benchmarks/_upstream/bin/faust_violin score.mid out.wav 20.0

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Meta { virtual void declare(const char*, const char*) {} virtual ~Meta() {} };
struct Soundfile {};
struct UI {
    std::map<std::string, float*> params;
    virtual ~UI() {}
    virtual void openTabBox(const char*) {}
    virtual void openHorizontalBox(const char*) {}
    virtual void openVerticalBox(const char*) {}
    virtual void closeBox() {}
    virtual void addButton(const char* l, float* z) { params[l] = z; }
    virtual void addCheckButton(const char* l, float* z) { params[l] = z; }
    virtual void addVerticalSlider(const char* l, float* z, float, float, float, float) { params[l] = z; }
    virtual void addHorizontalSlider(const char* l, float* z, float, float, float, float) { params[l] = z; }
    virtual void addNumEntry(const char* l, float* z, float, float, float, float) { params[l] = z; }
    virtual void addHorizontalBargraph(const char*, float*, float, float) {}
    virtual void addVerticalBargraph(const char*, float*, float, float) {}
    virtual void addSoundfile(const char*, const char*, Soundfile**) {}
    virtual void declare(float*, const char*, const char*) {}
    void set(const std::string& k, float v) { auto it = params.find(k); if (it != params.end()) *(it->second) = v; }
};
struct dsp {
    virtual ~dsp() {}
    virtual int getNumInputs() = 0;
    virtual int getNumOutputs() = 0;
    virtual void buildUserInterface(UI*) = 0;
    virtual int getSampleRate() = 0;
    virtual void init(int) = 0;
    virtual void instanceInit(int) = 0;
    virtual void instanceConstants(int) = 0;
    virtual void instanceResetUserInterface() = 0;
    virtual void instanceClear() = 0;
    virtual dsp* clone() = 0;
    virtual void metadata(Meta*) = 0;
    virtual void compute(int, float**, float**) = 0;
};

#include "/home/lyk/code/amphion/benchmarks/_upstream/build/faust_gen/FaustViolin.h"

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
    if (argc < 4) { std::cerr << "Usage: faust_violin score.mid out.wav duration_s\n"; return 1; }
    const int sr = 48000;
    const double dur_s = std::stod(argv[3]);
    const size_t total = size_t(std::llround(dur_s * sr));
    auto events = parse_midi(argv[1]);

    // Two alternating voices for click-free bow changes and rapid 16th-note articulations
    FaustViolin voices[2];
    UI uis[2];
    for (int v = 0; v < 2; ++v) {
        voices[v].init(sr);
        voices[v].buildUserInterface(&uis[v]);
        uis[v].set("freq", 440.0f);
        uis[v].set("bowPress", 0.48f);
        uis[v].set("bowVel", 0.0f);
        uis[v].set("bowPos", 0.87f); // 13% from bridge (ntbd = 0.87*L, btbd = 0.13*L)
    }

    std::vector<double> out(total, 0.0);
    const int blk = 32;
    float vbuf0[blk], vbuf1[blk];
    float* outs0[1] = {vbuf0};
    float* outs1[1] = {vbuf1};

    int active_voice = 0;
    int voice_note[2] = {-1, -1};
    bool voice_gate[2] = {false, false};
    double voice_vel[2] = {0.7, 0.7};
    double cur_bend = 0.0, cur_cc11 = 0.78, smooth_cc11 = 0.78;
    size_t ev_idx = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (size_t pos = 0; pos < total; pos += blk) {
        int n = int(std::min<size_t>(blk, total - pos));
        double t_now = double(pos) / sr;
        while (ev_idx < events.size() && events[ev_idx].time_s <= t_now) {
            const auto& e = events[ev_idx++];
            if (e.type == 2) {
                cur_bend = (double(e.d1) / 8192.0) * 2.0;
            } else if (e.type == 3) {
                cur_cc11 = double(e.d1) / 127.0;
            } else if (e.type == 4) {
                if (voice_gate[active_voice]) {
                    voice_gate[active_voice] = false;
                    uis[active_voice].set("bowVel", 0.0f);
                }
                active_voice ^= 1;
                voice_note[active_voice] = e.d1;
                voice_vel[active_voice] = std::clamp(double(e.d2) / 127.0, 0.15, 1.0);
                voice_gate[active_voice] = true;
                voices[active_voice].instanceClear();
                float f = float(440.0 * std::pow(2.0, (double(e.d1) + cur_bend - 69.0) / 12.0));
                uis[active_voice].set("freq", f);
                // Keep bowPos inside stable Helmholtz corridor (0.86..0.88 -> 12-14% from bridge)
                uis[active_voice].set("bowPos", 0.87f);
            } else if (e.type == 1) {
                for (int v = 0; v < 2; ++v) {
                    if (voice_gate[v] && voice_note[v] == e.d1) {
                        voice_gate[v] = false;
                        uis[v].set("bowVel", 0.0f);
                    }
                }
            }
        }
        smooth_cc11 += 0.15 * (cur_cc11 - smooth_cc11);
        for (int v = 0; v < 2; ++v) {
            if (voice_gate[v] && voice_note[v] >= 0) {
                float f = float(440.0 * std::pow(2.0, (double(voice_note[v]) + cur_bend - 69.0) / 12.0));
                float dyn = float(std::clamp(0.65 * voice_vel[v] + 0.35 * smooth_cc11, 0.15, 1.0));
                // Upstream physmodels.lib pm.violinModel bowTable non-slipping Helmholtz corridor:
                // bowVel in [0.05, 0.28] scales Helmholtz oscillation amplitude monotonically without slipping!
                float bvel = 0.05f + 0.23f * dyn;
                float bpress = 0.42f + 0.26f * dyn;
                uis[v].set("freq", f);
                uis[v].set("bowVel", bvel);
                uis[v].set("bowPress", bpress);
            } else {
                uis[v].set("bowVel", 0.0f);
            }
        }
        voices[0].compute(n, nullptr, outs0);
        voices[1].compute(n, nullptr, outs1);
        for (int j = 0; j < n; ++j) {
            out[pos + j] = 0.5 * (double(vbuf0[j]) + double(vbuf1[j]));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    // 1st-order 20 Hz DC blocker
    double x1 = 0.0, y1 = 0.0;
    const double r = 1.0 - 2.0 * M_PI * 20.0 / sr;
    for (double& s : out) {
        double y = s - x1 + r * y1;
        x1 = s; y1 = y; s = y;
    }
    write_wav24(argv[2], out, sr);
    std::cout << std::fixed << std::setprecision(6)
              << "{\"engine\":\"faust_violin\",\"sample_rate_native\":" << sr
              << ",\"wall_s\":" << wall_s << ",\"audio_s\":" << dur_s
              << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
