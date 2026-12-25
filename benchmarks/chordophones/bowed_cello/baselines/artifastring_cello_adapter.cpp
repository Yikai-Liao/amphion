// Academic SOTA Thin MIDI Adapter for REAL UNMODIFIED UPSTREAM gperciva/artifastring (Cello)
// Upstream repo: https://github.com/gperciva/artifastring (Graham Percival, PhD 2013, GPL-3.0)
// Upstream commit SHA: 78ed7f58b37f6dfe8421f66232cd8cce74d61fe5
// Links directly against unmodified benchmarks/_upstream/bin/libartifastring.a + -lfftw3f
// Uses native ArtifastringInstrument(Cello, 0) with measured FFT-convolved cello body IR (BODY_CELLO_S_1)
// and Artifastring's own midi2pos() finger placement + bow() physical force/velocity driver.
// Compile: g++ -O3 -march=native -std=c++17 -I/home/lyk/code/amphion/benchmarks/_upstream/artifastring \
//          -I/home/lyk/code/amphion/benchmarks/_upstream/artifastring/artifastring \
//          artifastring_cello_adapter.cpp /home/lyk/code/amphion/benchmarks/_upstream/bin/libartifastring.a -lfftw3f -lm -o /home/lyk/code/amphion/benchmarks/_upstream/bin/artifastring_cello
// Run:     /home/lyk/code/amphion/benchmarks/_upstream/bin/artifastring_cello score.mid out_44k.wav <duration_s>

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

#include "artifastring/artifastring_instrument.h"
#include "artifastring/midi_pos.h"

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

// Standard Cello open string MIDI pitches: C2=36 (str 0), G2=43 (str 1), D3=50 (str 2), A3=57 (str 3)
std::pair<int, float> cello_string_and_pos(int midi) {
    static const int open_m[4] = {36, 43, 50, 57};
    int s = 0;
    for (int i = 3; i >= 0; --i) {
        if (midi >= open_m[i]) { s = i; break; }
    }
    float rel = float(midi - open_m[s]);
    float pos = (rel <= 0.0f) ? 0.0f : midi2pos(rel);
    return {s, pos};
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: artifastring_cello score.mid out_44k.wav duration_s\n"; return 1; }
    // Artifastring native sample rate is 44100 Hz (ARTIFASTRING_SAMPLE_RATE); output resampled cleanly to 48kHz via soxr/ffmpeg
    const int sr = ARTIFASTRING_INSTRUMENT_SAMPLE_RATE;
    const double dur_s = std::stod(argv[3]);
    const size_t total = (size_t)std::llround(dur_s * sr);
    auto notes = parse_midi(argv[1]);

    ArtifastringInstrument cello(Cello, 0);
    cello.reset();

    // Schelleng-corridor cello bow forces (within upstream Artifastring cello bounds, avoiding raucous scratch):
    // Amplitude in Helmholtz motion scales primarily with bow velocity; bow force tracks moderately with velocity.
    static const float base_force[4] = {2.1f, 1.75f, 1.45f, 1.15f};

    std::vector<double> out(total, 0.0);
    const int block = 64; // ~1.45 ms control resolution (smooth vibrato & clean bow changes)
    short sbuf[block];

    auto t0 = std::chrono::steady_clock::now();
    int active_prev = -1;
    int cur_str = -1;
    int cur_midi = -1;
    float cur_base_pos = 0.0f;
    float cur_force = 0.0f;
    float cur_vel = 0.0f;
    int bow_dir = 1; // alternate down-bow / up-bow naturally on each note!
    double note_age = 0.0;

    for (size_t pos = 0; pos < total; pos += block) {
        int chunk = (int)std::min<size_t>(block, total - pos);
        double t_now = double(pos) / sr;

        // Check active note at t_now
        int active_i = -1;
        for (size_t i = 0; i < notes.size(); ++i) {
            if (t_now >= notes[i].onset_s && t_now < notes[i].offset_s) {
                active_i = (int)i;
                break;
            }
        }
        if (active_i >= 0) {
            const auto& nt = notes[active_i];
            if (active_prev != active_i) {
                auto [new_s, new_pos] = cello_string_and_pos(nt.midi);
                if (cur_str >= 0 && cur_str != new_s) {
                    cello.bow(cur_str, 0.12f, 0.0f, 0.0f);
                }
                bow_dir = -bow_dir; // alternating up/down bow stroke!
                cur_str = new_s;
                cur_midi = nt.midi;
                cur_base_pos = new_pos;
                active_prev = active_i;
                note_age = 0.0;
                float vn = std::clamp(float(nt.velocity) / 127.0f, 0.1f, 1.0f);
                // Bow velocity scales strongly with MIDI velocity (drives clean Helmholtz amplitude!)
                float speed = 0.14f + 0.56f * vn;
                cur_force = base_force[cur_str] * (0.65f + 0.55f * vn);
                cur_vel = float(bow_dir) * speed;
                cello.finger(cur_str, cur_base_pos, 1.0f);
                // Smooth bow acceleration (bow_accel) prevents abrupt rosin-crunch onset
                cello.bow(cur_str, 0.12f, cur_force, 0.0f);
                cello.bow_accel(cur_str, 0.12f, cur_force, cur_vel, 12.0f);
            } else {
                note_age += double(chunk) / sr;
                // Gentle phrase-tail taper in last 40ms of note for clean bow turn
                double rem = nt.offset_s - t_now;
                if (rem < 0.040 && rem > 0.0) {
                    float fade = float(rem / 0.040);
                    cello.bow(cur_str, 0.12f, cur_force * (0.3f + 0.7f * fade), cur_vel * fade);
                }
                // Subtle natural cello vibrato on stopped notes (5.2 Hz, ±10 cents ramping in after 0.22s)
                if (cur_base_pos > 0.001f && note_age > 0.22) {
                    static const int open_m[4] = {36, 43, 50, 57};
                    float vib_env = (float)std::min(1.0, (note_age - 0.22) / 0.25);
                    float semi_off = 0.09f * vib_env * std::sin(2.0f * 3.14159265f * 5.2f * (float)note_age);
                    float p_vib = midi2pos(float(cur_midi - open_m[cur_str]) + semi_off);
                    cello.finger(cur_str, std::max(0.0f, p_vib), 1.0f);
                }
            }
        } else {
            if (cur_str >= 0) {
                cello.bow(cur_str, 0.12f, 0.0f, 0.0f);
                cur_str = -1;
                cur_midi = -1;
                active_prev = -1;
            }
        }

        cello.wait_samples(sbuf, chunk);
        for (int j = 0; j < chunk; ++j) {
            out[pos + j] = double(sbuf[j]) / 32768.0;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    // 1st-order 20 Hz DC-blocking high-pass filter (removes subsonic bow-switch drift)
    double hp_x1 = 0.0, hp_y1 = 0.0;
    const double hp_r = 1.0 - 2.0 * 3.141592653589793 * 20.0 / sr;
    for (double& s : out) {
        double y = s - hp_x1 + hp_r * hp_y1;
        hp_x1 = s; hp_y1 = y; s = y;
    }
    write_wav24(argv[2], out, sr);
    std::cout << "{\"engine\":\"upstream_artifastring_cello\",\"sample_rate_native\":" << sr
              << ",\"wall_s\":" << wall_s << ",\"audio_s\":" << dur_s
              << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
