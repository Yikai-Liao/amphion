// Thin C++ CLI Runner for UNMODIFIED upstream Academic SOTA DAFx26 Chinese Yehu / Huqin Physical Model:
//   Upstream repo: https://github.com/yehudafx26/yehudafx26
//   Paper: Z. Zheng, C. C. Darabundit, and G. Scavone,
//          "Physical model of the Chinese yehu for sound synthesis,"
//          Proc. 29th Int. Conf. Digital Audio Effects (DAFx26), Cambridge, MA, Sept. 1-4, 2026.
//   Upstream file: benchmarks/_upstream/yehudafx26/cpp/src/yehu.h (100% unmodified!)
//
// Reads binary control file (written by run_yehudafx26.py directly from score.mid + upstream .mat files),
// runs unmodified yehu::yehu<double>::process(out, fbri, vb, fn, xf, ff), and writes raw float64 Fbri!
//
// Compile:
//   g++ -O3 -march=native -std=c++17 \
//       -I/home/lyk/code/amphion/benchmarks/_upstream/eigen \
//       -I/home/lyk/code/amphion/benchmarks/_upstream/yehudafx26/cpp/src \
//       run_yehudafx26.cpp -o /home/lyk/code/amphion/benchmarks/_upstream/bin/run_yehudafx26 -lm

#include "yehu.h"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: run_yehudafx26 controls.bin fbri_out.bin\n";
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open controls.bin");

    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; in.read(reinterpret_cast<char*>(&v), 8); return v; };
    auto rd_f64 = [&]() -> double { double v = 0; in.read(reinterpret_cast<char*>(&v), 8); return v; };

    double sr = rd_f64();
    uint64_t nf = rd_u64();
    uint64_t nm = rd_u64();

    double s1[8], s2[8], fp[5], bp[4], fr[6];
    in.read(reinterpret_cast<char*>(s1), sizeof(s1));
    in.read(reinterpret_cast<char*>(s2), sizeof(s2));
    in.read(reinterpret_cast<char*>(fp), sizeof(fp));
    in.read(reinterpret_cast<char*>(bp), sizeof(bp));
    in.read(reinterpret_cast<char*>(fr), sizeof(fr));

    std::vector<double> M(nm), K(nm), R(nm);
    in.read(reinterpret_cast<char*>(M.data()), nm * 8);
    in.read(reinterpret_cast<char*>(K.data()), nm * 8);
    in.read(reinterpret_cast<char*>(R.data()), nm * 8);

    std::vector<double> vb(nf), fn(nf), xf(nf), ff(nf);
    in.read(reinterpret_cast<char*>(vb.data()), nf * 8);
    in.read(reinterpret_cast<char*>(fn.data()), nf * 8);
    in.read(reinterpret_cast<char*>(xf.data()), nf * 8);
    in.read(reinterpret_cast<char*>(ff.data()), nf * 8);

    // Instantiate & run UNMODIFIED upstream yehu::yehu<double>
    yehu::yehu<double> model;
    model.setString1Params(s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]);
    model.setString2Params(s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7]);
    model.setFingerParams(fp[0], fp[1], fp[2], fp[3], fp[4]);
    model.setBowParams(bp[0], bp[1], bp[2], bp[3]);
    model.setFrictionParams(fr[0], fr[1], fr[2], fr[3], fr[4], fr[5]);
    model.setBodyParameters(M, K, R);
    model.prepareToPlay(sr);

    std::vector<double> out(nf, 0.0), fbri(nf, 0.0);
    auto t0 = std::chrono::steady_clock::now();
    model.process(out, fbri, vb, fn, xf, ff);
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    double dur_s = double(nf) / sr;

    std::ofstream fo(argv[2], std::ios::binary);
    fo.write(reinterpret_cast<const char*>(fbri.data()), nf * 8);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"engine\":\"yehudafx26\",\"wall_s\":" << wall_s
              << ",\"audio_s\":" << dur_s << ",\"rtf\":" << (wall_s / dur_s) << "}\n";
    return 0;
}
