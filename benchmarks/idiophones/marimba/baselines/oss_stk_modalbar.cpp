// Open-Source Engineering SOTA Baseline for Concert Marimba:
// Perry R. Cook & Gary P. Scavone's STK ModalBar (github.com/thestk/stk, preset 0 = Marimba)
// Compiled directly against upstream STK C++ sources with official rawwaves/marmstk1.raw.
// 6-voice polyphonic free-ringing bar bank (matching real marimba bars without dampers),
// properly rate-adapted to 48 kHz so canonical STK modal T60 and mallet strike timing are preserved.

#include "ModalBar.h"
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

static void write_wav_stereo_16(const std::string& path, const std::vector<double>& L,
                                const std::vector<double>& R, int sr) {
    const uint32_t n = static_cast<uint32_t>(L.size());
    double pk = 1e-12;
    for (uint32_t i = 0; i < n; ++i) {
        pk = std::max(pk, std::max(std::abs(L[i]), std::abs(R[i])));
    }
    const double scale = std::pow(10.0, -1.0 / 20.0) / pk;

    std::ofstream f(path, std::ios::binary);
    uint32_t data_bytes = n * 4;
    uint32_t riff_size = 36 + data_bytes;
    uint16_t fmt = 1, ch = 2, bits = 16, align = 4;
    uint32_t sr_u = static_cast<uint32_t>(sr), byte_rate = sr_u * 4, sub1 = 16;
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
    if (argc < 5) {
        std::cerr << "Usage: oss_stk_modalbar <events.txt> <out.wav> <dur_s> <rawwaves_dir>\n";
        return 1;
    }
    const std::string ev_path = argv[1];
    const std::string out_path = argv[2];
    const double dur_s = std::stod(argv[3]);
    const std::string rawwaves = argv[4];

    constexpr int SR = 48000;
    stk::Stk::setSampleRate(static_cast<stk::StkFloat>(SR));
    stk::Stk::setRawwavePath(rawwaves);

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

    constexpr int N_VOICES = 8;
    std::vector<stk::ModalBar> voices(N_VOICES);
    // Rate-adapt canonical STK Marimba preset 0 radii from 44.1 kHz to 48 kHz
    // so T60 decay time is preserved identically (no unintended damping speedup at 48 kHz).
    const double rate_pow = 44100.0 / static_cast<double>(SR);
    const double base_ratios[4] = {1.0, 3.99, 10.65, -2443.0};
    const double base_radii[4]  = {0.9996, 0.9994, 0.9994, 0.999};
    for (int v = 0; v < N_VOICES; ++v) {
        voices[v].setPreset(0); // Marimba
        for (int m = 0; m < 4; ++m) {
            voices[v].setRatioAndRadius(m, base_ratios[m], std::pow(base_radii[m], rate_pow));
        }
        // Soft-medium concert yarn mallet hardness
        voices[v].setStickHardness(0.38);
        voices[v].setStrikePosition(0.45);
    }

    const size_t total_frames = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> outL(total_frames, 0.0), outR(total_frames, 0.0);
    std::vector<bool> voice_active(N_VOICES, false);
    std::vector<double> voice_pan(N_VOICES, 0.5);

    auto t0 = std::chrono::steady_clock::now();
    size_t ev_idx = 0;
    int next_voice = 0;
    double dc_xL = 0, dc_yL = 0, dc_xR = 0, dc_yR = 0;
    const double dc_R = 0.9960;

    for (size_t i = 0; i < total_frames; ++i) {
        const double t = static_cast<double>(i) / SR;
        while (ev_idx < events.size() && events[ev_idx].onset_s <= t) {
            const auto& e = events[ev_idx++];
            int v = next_voice;
            next_voice = (next_voice + 1) % N_VOICES;
            // Standard concert pitch A4 = 440 Hz
            double f0 = 440.0 * std::pow(2.0, (e.midi - 69.0) / 12.0);
            double amp = std::clamp(e.velocity / 127.0, 0.05, 1.0);
            // Soft velocity-to-hardness mapping (yarn mallet)
            voices[v].setStickHardness(0.28 + 0.20 * amp);
            voices[v].noteOn(f0, amp);
            voice_active[v] = true;
            // Subtle stereo bar placement across keyboard (C4 slightly left -> F4 slightly right)
            voice_pan[v] = std::clamp(0.42 + 0.16 * ((e.midi - 60.0) / 12.0), 0.25, 0.75);
        }

        double sL = 0.0, sR = 0.0;
        for (int v = 0; v < N_VOICES; ++v) {
            if (!voice_active[v]) continue;
            double s = static_cast<double>(voices[v].tick());
            double gR = std::sin(voice_pan[v] * 1.5707963267948966);
            double gL = std::cos(voice_pan[v] * 1.5707963267948966);
            sL += s * gL;
            sR += s * gR;
        }
        dc_yL = sL - dc_xL + dc_R * dc_yL; dc_xL = sL;
        dc_yR = sR - dc_xR + dc_R * dc_yR; dc_xR = sR;
        outL[i] = dc_yL;
        outR[i] = dc_yR;
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    write_wav_stereo_16(out_path, outL, outR, SR);
    std::cout << "OSS_STK_MODALBAR_OK wall_s=" << wall_s
              << " dur_s=" << dur_s << " rtf=" << (wall_s / dur_s) << "\n";
    return 0;
}
