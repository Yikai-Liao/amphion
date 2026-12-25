// Open-Source Engineering SOTA Thin MIDI Host: Classical Nylon Guitar via upstream FAUST 2.95.5 pm.nylonGuitar_ui_MIDI
// Upstream repo: https://github.com/grame-cncm/faustlibraries (SHA ed5bc32ef5f6eae360805c9bf92357457cb77a52)
// Compiler: FAUST 2.95.5 (benchmarks/_upstream/bin/faust -I benchmarks/_upstream/faustlibraries -cn FaustNylonGuitar faust_nylon_guitar.dsp)
// 6-voice physical string allocation (E2=40, A2=45, D3=50, G3=55, B3=59, E4=64) so bass & treble ring simultaneously.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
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

#include "/home/lyk/code/amphion/benchmarks/_upstream/build/faust_gen/FaustNylonGuitar.h"

namespace {
struct NoteEvent { double onset_s, offset_s; int midi, velocity; };
uint32_t rbe32(const uint8_t* p){ return (uint32_t(p[0])<<24)|(uint32_t(p[1])<<16)|(uint32_t(p[2])<<8)|p[3]; }
uint16_t rbe16(const uint8_t* p){ return (uint16_t(p[0])<<8)|p[1]; }
uint32_t rvlq(const std::vector<uint8_t>& b, size_t& pos){
    uint32_t v=0; while(pos<b.size()){ uint8_t c=b[pos++]; v=(v<<7)|(c&0x7F); if(!(c&0x80)) break; } return v;
}
std::vector<NoteEvent> parse_midi(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("open failed: " + path);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
    uint32_t hl = rbe32(&b[4]); uint16_t nt = rbe16(&b[10]), ppq = rbe16(&b[12]);
    struct Raw { uint64_t t; int ty, a, c; };
    std::vector<Raw> ev; size_t pos = 8 + hl;
    for (int i=0; i<nt && pos+8<=b.size(); ++i) {
        uint32_t tl = rbe32(&b[pos+4]); pos += 8; size_t end = std::min(b.size(), pos+tl);
        uint64_t tk=0; uint8_t run=0;
        while (pos < end) {
            tk += rvlq(b, pos); if (pos>=end) break;
            uint8_t st = b[pos]; if (st&0x80){ pos++; if(st<0xF0) run=st; } else st=run;
            if (st==0xFF){ uint8_t m=b[pos++], l=rvlq(b,pos); if(m==0x51&&l==3) ev.push_back({tk,0,(b[pos]<<16)|(b[pos+1]<<8)|b[pos+2],0}); pos+=l; }
            else if (st==0xF0||st==0xF7){ pos+=rvlq(b,pos); }
            else { uint8_t cmd=st&0xF0; if(cmd==0xC0||cmd==0xD0) pos++; else { uint8_t d1=b[pos++], d2=b[pos++];
                if(cmd==0x90&&d2>0) ev.push_back({tk,2,d1,d2}); else if(cmd==0x80||(cmd==0x90&&d2==0)) ev.push_back({tk,1,d1,0}); } }
        }
        pos = end;
    }
    std::stable_sort(ev.begin(), ev.end(), [](auto&x,auto&y){ return x.t!=y.t?x.t<y.t:x.ty<y.ty; });
    double tempo=500000.0, sec=0.0; uint64_t pt=0;
    std::vector<std::pair<double,int>> act[128]; std::vector<NoteEvent> out;
    for (auto& e : ev) {
        sec += double(e.t-pt)*(tempo/1e6)/double(ppq); pt=e.t;
        if (e.ty==0 && e.a>0) tempo=e.a;
        else if (e.ty==2) act[e.a&127].push_back({sec, e.c});
        else if (e.ty==1 && !act[e.a&127].empty()){
            auto [on,v]=act[e.a&127].front(); act[e.a&127].erase(act[e.a&127].begin());
            out.push_back({on, std::max(on+0.01, sec), e.a&127, v});
        }
    }
    std::sort(out.begin(), out.end(), [](auto&a,auto&b){ return a.onset_s<b.onset_s; });
    return out;
}
void write_wav24(const std::string& path, const std::vector<double>& x, int sr) {
    double pk = 1e-12; for (double v : x) pk = std::max(pk, std::abs(v));
    double sc = (pk > 0.95) ? (0.95 / pk) : 1.0;
    uint32_t n = x.size(), db = n*3, rs = 36+db;
    std::ofstream f(path, std::ios::binary);
    auto w32=[&](uint32_t v){ f.write((char*)&v,4); }; auto w16=[&](uint16_t v){ f.write((char*)&v,2); };
    f.write("RIFF",4); w32(rs); f.write("WAVE",4);
    f.write("fmt ",4); w32(16); w16(1); w16(1); w32(sr); w32(sr*3); w16(3); w16(24);
    f.write("data",4); w32(db);
    for (double v : x) {
        int32_t iv = (int32_t)std::llround(std::clamp(v*sc, -0.999999, 0.999999) * 8388607.0);
        uint8_t c[3]={uint8_t(iv&255), uint8_t((iv>>8)&255), uint8_t((iv>>16)&255)};
        f.write((char*)c, 3);
    }
}
int assign_string(int midi) {
    // Classical guitar open tuning: E2=40, A2=45, D3=50, G3=55, B3=59, E4=64
    // In Asturias Bars 1-8, open B3 (59) is the repeated treble pedal; bass melody sits on E2/A2/D3/G3
    if (midi >= 64) return 5;
    if (midi >= 59) return 4;
    if (midi >= 55) return 3;
    if (midi >= 50) return 2;
    if (midi >= 45) return 1;
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: faust_nylon_guitar score.mid out.wav duration_s\n"; return 1; }
    const int sr = 48000;
    const double dur_s = std::stod(argv[3]);
    const size_t total = (size_t)std::llround(dur_s * sr);
    auto notes = parse_midi(argv[1]);

    FaustNylonGuitar voices[6];
    UI uis[6];
    for (int s = 0; s < 6; ++s) {
        voices[s].init(sr);
        voices[s].buildUserInterface(&uis[s]);
        uis[s].set("outGain", 0.9f);
        uis[s].set("pluckPosition", 0.78f);
        uis[s].set("gate", 0.0f);
    }

    struct Ev { size_t samp; int str; bool gate; float freq; float gain; };
    std::vector<Ev> evs;
    for (const auto& nt : notes) {
        int s = assign_string(nt.midi);
        float f = float(440.0 * std::pow(2.0, (nt.midi - 69) / 12.0));
        float g = std::clamp(0.18f + 0.80f * float(nt.velocity) / 127.0f, 0.1f, 1.0f);
        size_t on = (size_t)std::llround(nt.onset_s * sr);
        // Ensure rising edge even for rapid repeated B3 notes: drop gate 2ms prior, pulse high 4ms
        if (on >= 96) evs.push_back({on - 96, s, false, f, g});
        evs.push_back({on, s, true, f, g});
        evs.push_back({on + 192, s, false, f, g});
    }
    std::stable_sort(evs.begin(), evs.end(), [](auto&a,auto&b){ return a.samp < b.samp; });

    std::vector<double> out(total, 0.0);
    const int blk = 32;
    float vbuf[blk];
    float* outs[1] = {vbuf};

    auto t0 = std::chrono::steady_clock::now();
    size_t idx = 0;
    for (size_t pos = 0; pos < total; pos += blk) {
        int n = (int)std::min<size_t>(blk, total - pos);
        while (idx < evs.size() && evs[idx].samp <= pos) {
            const auto& e = evs[idx++];
            if (e.gate) {
                uis[e.str].set("freq", e.freq);
                uis[e.str].set("gain", e.gain);
                uis[e.str].set("gate", 1.0f);
            } else {
                uis[e.str].set("gate", 0.0f);
            }
        }
        for (int s = 0; s < 6; ++s) {
            voices[s].compute(n, nullptr, outs);
            for (int j = 0; j < n; ++j) out[pos + j] += vbuf[j];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    // Gentle 20 Hz DC blocker
    double x1 = 0, y1 = 0, r = 1.0 - 2.0 * M_PI * 20.0 / sr;
    for (double& v : out) { double y = v - x1 + r * y1; x1 = v; y1 = y; v = y; }
    write_wav24(argv[2], out, sr);
    std::cout << "{\"engine\":\"faust_nylon_guitar\",\"wall_s\":" << wall_s
              << ",\"audio_s\":" << dur_s << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
