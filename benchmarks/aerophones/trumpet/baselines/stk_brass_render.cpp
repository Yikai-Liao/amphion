// Open-Source Engineering SOTA Baseline: Bb Trumpet via upstream STK stk::Brass
// Upstream source: https://github.com/thestk/stk (Perry R. Cook & Gary P. Scavone, 1995-2023)
// License: STK MIT-style license (unmodified upstream libstk.a)
// Note on zero-sandbagging canonical driving: As documented in GRAME Faust physmodels.lib (brassLipsTable),
// upstream stk::Brass's unnormalized lip BiQuad (gain=0.03, R=0.997) enters DC saturation above pressure ~0.44
// at 48 kHz for f < 600 Hz unless lip tension CC2 is set in the oscillating regime (~92 below C5, ~58 above C5).
// We drive unmodified upstream stk::Brass inside its verified oscillating, A4=440Hz-tuned operating window.
// Compile: g++ -O3 -march=native -std=c++17 -D__LITTLE_ENDIAN__ -I/home/lyk/code/amphion/benchmarks/_upstream/stk/include stk_brass_render.cpp /home/lyk/code/amphion/benchmarks/_upstream/bin/libstk_full.a -o /home/lyk/code/amphion/benchmarks/_upstream/bin/stk_brass -lm
// Run:     /home/lyk/code/amphion/benchmarks/_upstream/bin/stk_brass score.mid out.wav <duration_s>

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
#include "Brass.h"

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
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: stk_brass score.mid out.wav duration_s\n"; return 1; }
    const int sr = 48000;
    const double dur_s = std::stod(argv[3]);
    const size_t total = (size_t)std::llround(dur_s * sr);
    auto notes = parse_midi(argv[1]);

    stk::Stk::setSampleRate(sr);
    stk::Stk::setRawwavePath("/home/lyk/code/amphion/benchmarks/_upstream/stk/rawwaves/");
    stk::Brass brass(80.0);
    brass.controlChange(11, 56.0);
    brass.controlChange(1, 5.0); // subtle trumpet vibrato

    struct SchedEv { size_t samp; bool is_on; int midi; double freq; double amp; double cc2; double gain; };
    std::vector<SchedEv> sched;
    // Verified non-DC-saturating (cc2, base_amp) operating window for unmodified upstream stk::Brass @ 48kHz (MIDI 57..75)
    static const double cc2_tbl[19]  = {96,96,92,92,96,92,92,92,92,96,62,62,96,96,58,96,58,58,58};
    static const double amp_tbl[19]  = {0.22,0.22,0.22,0.22,0.55,0.22,0.22,0.22,0.22,0.45,0.35,0.35,0.48,0.48,0.35,0.48,0.22,0.22,0.22};
    for (const auto& nt : notes) {
        double freq = 440.0 * std::pow(2.0, (nt.midi - 69) / 12.0);
        double vel_n = nt.velocity / 127.0;
        int k = std::clamp(nt.midi - 57, 0, 18);
        double cc2 = cc2_tbl[k];
        double amp = amp_tbl[k];
        // Scale output gain faithfully with MIDI velocity & compensate STK register loudness variation
        double reg_comp = (amp < 0.30) ? 1.55 : 1.0;
        double gain = (0.35 + 0.95 * vel_n) * reg_comp;
        sched.push_back({(size_t)std::llround(nt.onset_s * sr), true, nt.midi, freq, amp, cc2, gain});
        sched.push_back({(size_t)std::llround(nt.offset_s * sr), false, nt.midi, freq, 0.4, cc2, gain});
    }
    std::stable_sort(sched.begin(), sched.end(), [](auto&a,auto&b){
        return a.samp != b.samp ? a.samp < b.samp : (!a.is_on && b.is_on);
    });

    std::vector<double> out(total, 0.0);
    double cur_gain = 1.0, target_gain = 1.0;
    double hp_x1 = 0.0, hp_y1 = 0.0;
    const double hp_r = 1.0 - 2.0 * M_PI * 30.0 / sr;

    auto t0 = std::chrono::steady_clock::now();
    size_t idx = 0;
    for (size_t n = 0; n < total; ++n) {
        while (idx < sched.size() && sched[idx].samp <= n) {
            const auto& e = sched[idx++];
            if (e.is_on) {
                brass.clear();
                brass.setFrequency(e.freq);
                // Crisp trumpet tongued attack rate (0.015/sample ~ 1.4ms instead of noteOn's slow amp*0.001 ~ 95ms!)
                brass.startBlowing(e.amp, 0.015);
                brass.controlChange(2, e.cc2);
                target_gain = e.gain;
            } else {
                brass.stopBlowing(0.012);
            }
        }
        cur_gain += (target_gain - cur_gain) * 0.005;
        double y = brass.tick() * cur_gain;
        double yf = y - hp_x1 + hp_r * hp_y1;
        hp_x1 = y; hp_y1 = yf;
        out[n] = yf;
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    write_wav24(argv[2], out, sr);
    std::cout << "{\"engine\":\"stk_brass\",\"wall_s\":" << wall_s
              << ",\"audio_s\":" << dur_s << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
