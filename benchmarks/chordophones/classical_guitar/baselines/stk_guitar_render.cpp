// Open-Source Engineering SOTA Baseline: Classical Guitar via upstream STK stk::Guitar (6-string waveguide + bridge coupling)
// Upstream source: https://github.com/thestk/stk (Gary P. Scavone, 2012; stk::Guitar + stk::Twang)
// License: STK MIT-style license (unmodified upstream libstk.a)
// Compile: g++ -O3 -march=native -std=c++17 -D__LITTLE_ENDIAN__ -I/home/lyk/code/amphion/benchmarks/_upstream/stk/include stk_guitar_render.cpp /home/lyk/code/amphion/benchmarks/_upstream/bin/libstk_full.a -o /home/lyk/code/amphion/benchmarks/_upstream/bin/stk_guitar -lm
// Run:     /home/lyk/code/amphion/benchmarks/_upstream/bin/stk_guitar score.mid out.wav <duration_s>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Stk.h"
#include "Guitar.h"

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

// Natural classical guitar 6-string assignment (E2=40, A2=45, D3=50, G3=55, B3=59, E4=64)
unsigned int assign_classical_string(int midi) {
    if (midi <= 44) return 0; // 6th string (E2)
    if (midi <= 49) return 1; // 5th string (A2)
    if (midi <= 54) return 2; // 4th string (D3)
    if (midi <= 58) return 3; // 3rd string (G3)
    if (midi == 59) return 4; // 2nd string (open B3 ostinato)
    return 5;                 // 1st string / high melody (C4+)
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: stk_guitar score.mid out.wav duration_s\n"; return 1; }
    const int sr = 48000;
    const double dur_s = std::stod(argv[3]);
    const size_t total = (size_t)std::llround(dur_s * sr);
    auto notes = parse_midi(argv[1]);

    stk::Stk::setSampleRate(sr);
    stk::Stk::setRawwavePath("/home/lyk/code/amphion/benchmarks/_upstream/stk/rawwaves/");
    // Upstream STK 6-string Guitar model (Twang waveguides + bridge coupling + pick filter)
    stk::Guitar guitar(6);
    guitar.controlChange(2, 48.0);   // Bridge coupling gain
    guitar.controlChange(1, 108.0);  // Coupling filter pole (warm wooden body coupling)
    guitar.controlChange(128, 118.0);// Pick filter pole (warm nylon finger pluck)
    guitar.setPluckPosition(0.24);   // Rosette pluck position (0.24 L)
    guitar.setLoopGain(0.9955);      // Natural nylon string decay

    struct SchedEv { size_t samp; bool is_on; unsigned int str_idx; double freq; double amp; };
    std::vector<SchedEv> sched;
    for (const auto& nt : notes) {
        unsigned int s = assign_classical_string(nt.midi);
        double freq = 440.0 * std::pow(2.0, (nt.midi - 69) / 12.0);
        // STK Guitar noteOn requires amp >= 0.2 to actually pluck
        double amp = 0.28 + 0.70 * (nt.velocity / 127.0);
        size_t s_on = (size_t)std::llround(nt.onset_s * sr);
        size_t s_off = (size_t)std::llround(nt.offset_s * sr);
        sched.push_back({s_on, true, s, freq, amp});
        sched.push_back({s_off, false, s, freq, 0.2});
    }
    std::stable_sort(sched.begin(), sched.end(), [](auto&a,auto&b){
        return a.samp != b.samp ? a.samp < b.samp : (!a.is_on && b.is_on);
    });

    std::vector<double> out(total, 0.0);
    double hp_x1 = 0.0, hp_y1 = 0.0;
    const double hp_r = 1.0 - 2.0 * M_PI * 25.0 / sr;

    auto t0 = std::chrono::steady_clock::now();
    size_t idx = 0;
    for (size_t n = 0; n < total; ++n) {
        while (idx < sched.size() && sched[idx].samp <= n) {
            const auto& e = sched[idx++];
            if (e.is_on) {
                guitar.setPluckPosition(0.20 + 0.08 * (1.0 - e.amp), (int)e.str_idx);
                guitar.noteOn(e.freq, e.amp, e.str_idx);
            } else {
                // Gentle finger release damping (preserve natural classical ring)
                guitar.setLoopGain(0.985, (int)e.str_idx);
            }
        }
        double y = guitar.tick();
        double yf = y - hp_x1 + hp_r * hp_y1;
        hp_x1 = y; hp_y1 = yf;
        out[n] = yf;
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    write_wav24(argv[2], out, sr);
    std::cout << "{\"engine\":\"stk_guitar\",\"wall_s\":" << wall_s
              << ",\"audio_s\":" << dur_s << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
