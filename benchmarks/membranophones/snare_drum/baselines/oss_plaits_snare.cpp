// Thin MIDI/event adapter executing UNMODIFIED upstream pichenettes/eurorack
// (Mutable Instruments Plaits `plaits::AnalogSnareDrum` — 5-mode shell resonator +
// bandpass-filtered snare-wire excitation, MIT C++, Emilie Gillet).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "plaits/dsp/drums/analog_snare_drum.h"

namespace stmlib {
uint32_t Random::rng_state_ = 0x21;
}

struct NoteEvent { double onset_s; double dur_s; int midi; int vel; };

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
    if (argc < 4) return 1;
    const double dur_s = std::stod(argv[3]);
    constexpr int SR = 48000;
    std::vector<NoteEvent> events;
    {
        std::ifstream in(argv[1]); std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line); NoteEvent e{};
            if (iss >> e.onset_s >> e.dur_s >> e.midi >> e.vel) events.push_back(e);
        }
    }
    std::sort(events.begin(), events.end(), [](const NoteEvent& a, const NoteEvent& b){ return a.onset_s < b.onset_s; });

    // 4-voice polyphonic upstream plaits::AnalogSnareDrum so rapid 16th-note rolls decay naturally
    constexpr int N_VOICES = 4;
    plaits::AnalogSnareDrum voices[N_VOICES];
    float v_accent[N_VOICES] = {}, v_snappy[N_VOICES] = {}, v_decay[N_VOICES] = {};
    float v_gain[N_VOICES] = {};
    for (int v = 0; v < N_VOICES; ++v) {
        voices[v].Init();
        v_accent[v] = 0.5f; v_snappy[v] = 0.65f; v_decay[v] = 0.35f; v_gain[v] = 1.0f;
    }

    const size_t total = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> out(total, 0.0);
    constexpr size_t BLK = 16;
    float buf[BLK];
    size_t ei = 0;
    int nv = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < total; i += BLK) {
        size_t n = std::min(BLK, total - i);
        double t_end = static_cast<double>(i + n) / SR;
        bool trig[N_VOICES] = {};
        while (ei < events.size() && events[ei].onset_s < t_end) {
            double vn = std::clamp(events[ei].vel / 127.0, 0.04, 1.0);
            int v = nv; nv = (nv + 1) % N_VOICES;
            trig[v] = true;
            v_accent[v] = static_cast<float>(vn);
            v_snappy[v] = static_cast<float>(0.52 + 0.30 * vn); // crisp concert snare wire response
            v_decay[v] = static_cast<float>(0.24 + 0.18 * vn);
            v_gain[v] = static_cast<float>(std::pow(vn, 1.45));
            ++ei;
        }
        // Concert 14" snare fundamental ~205 Hz (normalized f0 = 205 / 48000)
        // Calibrated tone=0.40 (warm acoustic snare shell + crisp wire sizzle, avoiding overly metallic 0.82 glare)
        const float f0_norm = 205.0f / static_cast<float>(SR);
        for (int v = 0; v < N_VOICES; ++v) {
            voices[v].Render(false, trig[v], v_accent[v], f0_norm, 0.40f, v_decay[v], v_snappy[v], buf, n);
            for (size_t k = 0; k < n; ++k) {
                out[i + k] += static_cast<double>(buf[k]) * v_gain[v];
            }
        }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_wav_mono_16(argv[2], out, SR);
    std::cout << "PLAITS_ANALOG_SNARE wall_s=" << wall << " rtf=" << (wall/dur_s) << "\n";
    return 0;
}
