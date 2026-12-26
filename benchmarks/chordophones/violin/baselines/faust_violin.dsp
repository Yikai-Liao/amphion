// Open-Source Engineering SOTA #1: Concert Violin via UNMODIFIED upstream FAUST pm.violinModel
// Upstream: https://github.com/grame-cncm/faustlibraries (SHA ed5bc32ef5f6eae360805c9bf92357457cb77a52)
// Compiler: GRAME FAUST 2.95.5
// Uses unmodified pm.violinModel(pm.f2l(freq), bowPress, bowVel, bowPos) directly so high concert
// violin notes up to E6 (1319 Hz) are NOT clamped by violin_ui_MIDI's 1000 Hz UI knob cap.
import("stdfaust.lib");

freq = hslider("freq", 440.0, 150.0, 2200.0, 0.01);
bowPress = hslider("bowPress", 0.50, 0.0, 1.0, 0.001) : si.smoo;
bowVel = hslider("bowVel", 0.0, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.0025));
bowPos = hslider("bowPos", 0.86, 0.50, 0.94, 0.001) : si.smoo;

process = pm.violinModel(pm.f2l(freq), bowPress, bowVel, bowPos);
