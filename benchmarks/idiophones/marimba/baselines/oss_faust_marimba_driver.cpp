// Thin 16-voice polyphonic MIDI/event driver for unmodified upstream GRAME Faust pm.marimba
// (compiled by faust 2.95.5 from grame-cncm/faustlibraries/physmodels.lib).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// Minimal Faust UI & dsp base headers
struct Meta { virtual ~Meta() {} virtual void declare(const char*, const char*) {} };
struct Soundfile;
struct UI {
    virtual ~UI() {}
    virtual void openTabBox(const char*) {}
    virtual void openHorizontalBox(const char*) {}
    virtual void openVerticalBox(const char*) {}
    virtual void closeBox() {}
    virtual void addButton(const char*, float*) {}
    virtual void addCheckButton(const char*, float*) {}
    virtual void addVerticalSlider(const char*, float*, float, float, float, float) {}
    virtual void addHorizontalSlider(const char*, float*, float, float, float, float) {}
    virtual void addNumEntry(const char*, float*, float, float, float, float) {}
    virtual void addHorizontalBargraph(const char*, float*, float, float) {}
    virtual void addVerticalBargraph(const char*, float*, float, float) {}
    virtual void addSoundfile(const char*, const char*, Soundfile**) {}
    virtual void declare(float*, const char*, const char*) {}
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
#define FAUSTFLOAT float
#include "/tmp/FaustMarimbaVoice.h"

struct MapUI : public UI {
    std::map<std::string, float*> params;
    void addButton(const char* label, float* zone) override { params[label] = zone; }
    void addHorizontalSlider(const char* label, float* zone, float, float, float, float) override { params[label] = zone; }
    void addVerticalSlider(const char* label, float* zone, float, float, float, float) override { params[label] = zone; }
    void addNumEntry(const char* label, float* zone, float, float, float, float) override { params[label] = zone; }
};

struct NoteEvent { double onset_s; double dur_s; int midi; int vel; };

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
    if (argc < 4) { std::cerr << "Usage: oss_faust_marimba <events.txt> <out.wav> <dur_s>\n"; return 1; }
    const int SR = 48000;
    const double dur_s = std::stod(argv[3]);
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

    constexpr int N_VOICES = 16;
    std::vector<FaustMarimbaVoice> voices(N_VOICES);
    std::vector<MapUI> uis(N_VOICES);
    std::vector<int> gate_hold(N_VOICES, 0);
    std::vector<double> pan(N_VOICES, 0.5);
    for (int v = 0; v < N_VOICES; ++v) {
        voices[v].init(SR);
        voices[v].buildUserInterface(&uis[v]);
        *uis[v].params["pos"] = 1.0f;
        *uis[v].params["sharp"] = 0.25f;
        *uis[v].params["gate"] = 0.0f;
    }

    const size_t total = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> outL(total, 0.0), outR(total, 0.0);
    auto t0 = std::chrono::steady_clock::now();
    size_t ei = 0;
    int nv = 0;
    float buf[1];
    float* out_ptr[1] = {buf};
    for (size_t i = 0; i < total; ++i) {
        double t = static_cast<double>(i) / SR;
        while (ei < events.size() && events[ei].onset_s <= t) {
            const auto& e = events[ei++];
            int v = nv; nv = (nv + 1) % N_VOICES;
            voices[v].instanceClear();
            double f0 = 440.0 * std::pow(2.0, (e.midi - 69.0) / 12.0);
            double amp = std::clamp(e.vel / 127.0, 0.05, 1.0);
            *uis[v].params["freq"] = static_cast<float>(f0);
            *uis[v].params["gain"] = static_cast<float>(amp);
            *uis[v].params["sharp"] = static_cast<float>(0.18 + 0.16 * amp);
            *uis[v].params["gate"] = 1.0f;
            gate_hold[v] = 4; // clean trigger edge
            pan[v] = std::clamp(0.25 + 0.50 * ((e.midi - 40.0) / 28.0), 0.18, 0.82);
        }
        double sL = 0.0, sR = 0.0;
        for (int v = 0; v < N_VOICES; ++v) {
            voices[v].compute(1, nullptr, out_ptr);
            if (gate_hold[v] > 0) {
                if (--gate_hold[v] == 0) *uis[v].params["gate"] = 0.0f;
            }
            double s = static_cast<double>(buf[0]);
            sL += s * std::cos(pan[v] * 1.57079632679);
            sR += s * std::sin(pan[v] * 1.57079632679);
        }
        outL[i] = sL; outR[i] = sR;
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_wav_stereo_16(argv[2], outL, outR, SR);
    std::cout << "Faust pm.marimba rendered " << dur_s << "s in " << wall << "s (RTF=" << (wall/dur_s) << ")\n";
    return 0;
}
