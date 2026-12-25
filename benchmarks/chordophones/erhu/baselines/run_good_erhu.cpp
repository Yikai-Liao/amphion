// Thin MIDI-to-Audio Driver for UNMODIFIED upstream Open-Source Physical-Modelling Erhu:
//   Upstream repo: https://github.com/belikeyvng/good-erhu
//   Upstream file: benchmarks/_upstream/good-erhu/Source/ErhuEngine.h (unmodified)
//   Engine class:  erhu::Engine (bowed digital waveguide + 8-mode skin/soundbox resonator)
//
// Compile:
//   g++ -O3 -march=native -std=c++17 -I/home/lyk/code/amphion/benchmarks/_upstream/good-erhu/Source \
//       run_good_erhu.cpp -o /home/lyk/code/amphion/benchmarks/_upstream/bin/run_good_erhu -lm
// Run:
//   /home/lyk/code/amphion/benchmarks/_upstream/bin/run_good_erhu score.mid out.wav 20.0

#include "ErhuEngine.h"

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

namespace {

struct MidiEvent {
    double time_s;
    int type; // 0=tempo, 1=note_off, 2=pitchwheel, 3=cc11, 4=note_on
    int d1;
    int d2;
};

uint32_t rbe32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
uint16_t rbe16(const uint8_t* p) { return (uint16_t(p[0]) << 8) | p[1]; }
uint32_t rvlq(const std::vector<uint8_t>& b, size_t& pos) {
    uint32_t v = 0;
    while (pos < b.size()) {
        uint8_t c = b[pos++];
        v = (v << 7) | (c & 0x7Fu);
        if (!(c & 0x80u)) break;
    }
    return v;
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
        uint32_t tl = rbe32(&b[pos + 4]);
        pos += 8;
        size_t end = std::min(b.size(), pos + size_t(tl));
        uint64_t tk = 0;
        uint8_t run = 0;
        while (pos < end) {
            tk += rvlq(b, pos);
            if (pos >= end) break;
            uint8_t st = b[pos];
            if (st & 0x80u) { pos++; if (st < 0xF0u) run = st; }
            else { st = run; }
            if (st == 0xFFu) {
                uint8_t meta = b[pos++];
                uint32_t len = rvlq(b, pos);
                if (meta == 0x51u && len == 3 && pos + 3 <= end)
                    raw.push_back({tk, 0, (b[pos] << 16) | (b[pos + 1] << 8) | b[pos + 2], 0});
                pos += len;
            } else if (st == 0xF0u || st == 0xF7u) {
                pos += rvlq(b, pos);
            } else {
                uint8_t cmd = st & 0xF0u;
                if (cmd == 0xC0u || cmd == 0xD0u) pos++;
                else {
                    uint8_t d1 = b[pos++], d2 = b[pos++];
                    if (cmd == 0x90u && d2 > 0) raw.push_back({tk, 4, d1, d2});
                    else if (cmd == 0x80u || (cmd == 0x90u && d2 == 0)) raw.push_back({tk, 1, d1, 0});
                    else if (cmd == 0xE0u) raw.push_back({tk, 2, ((int(d2) << 7) | int(d1)) - 8192, 0});
                    else if (cmd == 0xB0u && d1 == 11) raw.push_back({tk, 3, d2, 0});
                }
            }
        }
        pos = end;
    }
    std::stable_sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) {
        return a.tick != b.tick ? a.tick < b.tick : a.type < b.type;
    });
    double tempo = 500000.0, sec = 0.0;
    uint64_t prev_tk = 0;
    std::vector<MidiEvent> out;
    for (const auto& r : raw) {
        sec += double(r.tick - prev_tk) * (tempo / 1e6) / double(ppq);
        prev_tk = r.tick;
        if (r.type == 0 && r.d1 > 0) tempo = double(r.d1);
        else if (r.type != 0) out.push_back({sec, r.type, r.d1, r.d2});
    }
    return out;
}

void write_wav24(const std::string& path, const std::vector<double>& x, int sr) {
    uint32_t n = uint32_t(x.size()), db = n * 3, rs = 36 + db;
    std::ofstream f(path, std::ios::binary);
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    f.write("RIFF", 4); w32(rs); f.write("WAVE", 4);
    f.write("fmt ", 4); w32(16); w16(1); w16(1); w32(sr); w32(sr * 3); w16(3); w16(24);
    f.write("data", 4); w32(db);
    for (double v : x) {
        int32_t iv = int32_t(std::llround(std::clamp(v, -0.999999, 0.999999) * 8388607.0));
        uint8_t c[3] = {uint8_t(iv & 0xFF), uint8_t((iv >> 8) & 0xFF), uint8_t((iv >> 16) & 0xFF)};
        f.write(reinterpret_cast<const char*>(c), 3);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: run_good_erhu score.mid out.wav duration_s\n";
        return 1;
    }
    const int sr = 48000;
    const double dur_s = std::stod(argv[3]);
    const size_t total = size_t(std::llround(dur_s * sr));
    auto events = parse_midi(argv[1]);

    // Convert adjacent (<30ms gap) notes into 5ms overlapping legato events per upstream README:
    //   "Overlapping notes = legato (slide). Separate notes = new bow stroke."
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].type == 1) { // note_off
            for (size_t j = i + 1; j < events.size(); ++j) {
                if (events[j].time_s - events[i].time_s > 0.030) break;
                if (events[j].type == 4 && events[j].d1 != events[i].d1) {
                    events[i].time_s = events[j].time_s + 0.005;
                    break;
                }
            }
        }
    }
    std::stable_sort(events.begin(), events.end(), [](const MidiEvent& a, const MidiEvent& b) {
        return a.time_s != b.time_s ? a.time_s < b.time_s : a.type < b.type;
    });

    // Configure unmodified upstream erhu::Engine using canonical upstream "Dark Mellow" + "Clean Studio"
    // parameters (from Source/PluginProcessor.cpp) with score-driven pitchwheel vibrato (vibAuto = 0)
    erhu::Engine eng;
    eng.params.vibAuto = 0.0f;      // Vibrato supplied directly by score.mid pitchwheel!
    eng.params.bendRange = 2.0f;    // Matches score.mid RPN +-2 semitones
    eng.params.legato = true;
    eng.params.portamento = 0.030f; // Crisp transition so score.mid pitchwheel glide tracks accurately
    eng.params.human = 0.15f;       // Upstream "Clean Studio" preset (avoids random detuning)
    eng.params.brightness = 0.20f;  // Upstream "Dark Mellow" preset (best spectral balance vs master)
    eng.params.body = 1.30f;        // Upstream "Dark Mellow" preset
    eng.params.noise = 0.55f;       // Upstream "Clean Studio" bow noise
    eng.params.attack = 0.045f;
    eng.params.release = 0.085f;
    eng.prepare(double(sr));

    struct Sched { size_t samp; int type; int d1; int d2; };
    std::vector<Sched> sched;
    sched.reserve(events.size());
    for (const auto& e : events) sched.push_back({size_t(std::llround(e.time_s * sr)), e.type, e.d1, e.d2});

    std::vector<double> out(total, 0.0);
    auto t0 = std::chrono::steady_clock::now();
    size_t idx = 0;
    for (size_t n = 0; n < total; ++n) {
        while (idx < sched.size() && sched[idx].samp <= n) {
            const auto& e = sched[idx++];
            if (e.type == 2) eng.setPitchBend(double(e.d1) / 8192.0);
            else if (e.type == 3) eng.setExpression(double(e.d1) / 127.0);
            else if (e.type == 4) eng.noteOn(e.d1, e.d2);
            else if (e.type == 1) eng.noteOff(e.d1);
        }
        out[n] = double(eng.tick());
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    write_wav24(argv[2], out, sr);
    std::cout << std::fixed << std::setprecision(6)
              << "{\"engine\":\"good_erhu\",\"wall_s\":" << wall_s
              << ",\"audio_s\":" << dur_s << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
