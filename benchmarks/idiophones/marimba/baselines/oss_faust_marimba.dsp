import("stdfaust.lib");
// Official GRAME Faust Physical Modeling Library (grame-cncm/faustlibraries/physmodels.lib)
// Unmodified upstream pm.strikeModel + pm.marimbaBarModel (mesh2faust 3D CAD rosewood bar)
// + pm.marimbaResTube (quarter-wave resonator tube), with concert rosewood T60=0.65s and steep
// upper-mode decay (ratio=0.99, slope=8.0) so fundamental sings warmly while HF partials damp quickly.
freq  = hslider("freq", 220, 40, 2000, 0.01);
gain  = hslider("gain", 0.8, 0, 1, 0.001);
pos   = hslider("pos", 1, 0, 4, 1);
sharp = hslider("sharp", 0.25, 0.05, 1.0, 0.01);
trig  = button("gate");
process = pm.strikeModel(10, 3200, sharp, gain, trig)
        : pm.marimbaBarModel(freq, pos, 0.65, 0.99, 8.0)
        : pm.marimbaResTube(pm.f2l(freq));
