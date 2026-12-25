// Thin MIDI/event adapter for PURE UNMODIFIED upstream thestk/stk stk::Mesh2D
// (Van Duyne, Smith & Scavone 2D digital waveguide membrane — ZERO hand-bolted custom snare bed).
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

struct NoteEvent { double onset_s; double dur_s; int midi; int vel; };

static double calibrate_mesh_f1_norm(unsigned short nx, unsigned short ny, double decay) {
    stk::Mesh2D probe(nx, ny);
    probe.setDecay(decay);
    probe.setInputPosition(0.32, 0.35);
    probe.noteOn(200.0, 1.0);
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
    if (argc < 4) return 1;
    const double dur_s = std::stod(argv[3]);
    constexpr int SR = 48000;
    stk::Stk::setSampleRate(SR);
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
    const double decay = 0.965;
    const double f1_norm = calibrate_mesh_f1_norm(11, 10, decay);
    stk::Mesh2D head(11, 10);
    head.setDecay(decay);
    head.setInputPosition(0.32, 0.35);
    const double step_inc = (210.0 / f1_norm) / SR;
    const size_t total = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> out(total, 0.0);
    double phase = 0.0, h[4] = {0,0,0,0}, pending = 0.0;
    size_t ei = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < total; ++i) {
        double t = static_cast<double>(i) / SR;
        while (ei < events.size() && events[ei].onset_s <= t) {
            double v = std::clamp(events[ei].vel / 127.0, 0.04, 1.0);
            head.setInputPosition(0.30 + 0.06 * (static_cast<int>(ei % 3) - 1), 0.34 + 0.05 * ((ei % 2) ? 1 : -1));
            pending += std::pow(v, 1.6);
            ++ei;
        }
        phase += step_inc;
        while (phase >= 1.0) {
            phase -= 1.0;
            h[0]=h[1]; h[1]=h[2]; h[2]=h[3];
            h[3] = static_cast<double>(head.inputTick(static_cast<stk::StkFloat>(pending)));
            pending = 0.0;
        }
        double f = phase;
        double c0 = h[1], c1 = 0.5*(h[2]-h[0]), c2 = h[0]-2.5*h[1]+2.0*h[2]-0.5*h[3], c3 = 0.5*(h[3]-h[0])+1.5*(h[1]-h[2]);
        out[i] = ((c3*f + c2)*f + c1)*f + c0;
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_wav_mono_16(argv[2], out, SR);
    std::cout << "PURE_STK_MESH2D_SNARE wall_s=" << wall << " rtf=" << (wall/dur_s) << "\n";
    return 0;
}
