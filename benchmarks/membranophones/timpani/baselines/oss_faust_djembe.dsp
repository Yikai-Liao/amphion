import("stdfaust.lib");
// Official GRAME Faust Physical Modeling Library (grame-cncm/faustlibraries/physmodels.lib)
// Unmodified upstream pm.djembe modal membrane model, tuned to each kettle pitch.
freq  = hslider("freq", 110, 40, 600, 0.01);
pos   = hslider("pos", 0.35, 0.0, 1.0, 0.01);
sharp = hslider("sharp", 0.45, 0.05, 2.0, 0.01);
gain  = hslider("gain", 0.8, 0.0, 1.0, 0.001);
trig  = button("gate");
process = pm.djembe(freq, pos, sharp, gain, trig);
