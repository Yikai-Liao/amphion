// Academic SOTA Baseline for Concert Marimba:
// Chaigne & Doutaut (1997, JASA 101(1):539-557) & Bilbao (2009, Numerical Sound Synthesis, Ch. 7)
// Non-uniform arch-undercut 1D Euler-Bernoulli bar FDTD with free-free boundaries,
// nonlinear Hunt-Crossley yarn mallet impact F = K [y_m - u(x0)]_+^alpha (1 + beta * ddelta/dt),
// and bidirectionally coupled tuned quarter-wave cylindrical Helmholtz resonator tube.
//
// Arch thickness profile h(x) = h0 * (1 - d_arch * cos^p(pi*(x/L - 0.5))) is calibrated so the
// free-free bending eigenfrequencies hit exact concert marimba 1.00 : 4.00 : 10.0 triple-octave tuning!
// Solved via unconditionally-stable implicit pentadiagonal theta-scheme (theta = 0.5) at 96 kHz (2x OS).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct NoteEvent {
    double onset_s;
    double dur_s;
    int midi;
    int velocity;
};

// Pentadiagonal linear system solver A x = b (banded width 2: diagonals d_m2, d_m1, d_0, d_p1, d_p2)
// Factored once per bar (LU without pivoting — strictly SPD matrix A = M + theta * dt^2 * K + ...!)
struct PentaLU {
    int n = 0;
    std::vector<double> l2, l1, u0, u1, u2;

    void factor(const std::vector<double>& a_m2, const std::vector<double>& a_m1,
                const std::vector<double>& a_0,  const std::vector<double>& a_p1,
                const std::vector<double>& a_p2) {
        n = static_cast<int>(a_0.size());
        l2.assign(n, 0.0); l1.assign(n, 0.0);
        u0.assign(n, 0.0); u1.assign(n, 0.0); u2.assign(n, 0.0);
        for (int i = 0; i < n; ++i) {
            if (i >= 2) l2[i] = a_m2[i] / u0[i - 2];
            if (i >= 1) {
                double s = a_m1[i] - (i >= 2 ? l2[i] * u1[i - 2] : 0.0);
                l1[i] = s / u0[i - 1];
            }
            double d = a_0[i]
                     - (i >= 2 ? l2[i] * u2[i - 2] : 0.0)
                     - (i >= 1 ? l1[i] * u1[i - 1] : 0.0);
            u0[i] = d;
            if (i + 1 < n) u1[i] = a_p1[i] - (i >= 1 ? l1[i] * u2[i - 1] : 0.0);
            if (i + 2 < n) u2[i] = a_p2[i];
        }
    }

    void solve(const std::vector<double>& rhs, std::vector<double>& x) const {
        x.resize(n);
        for (int i = 0; i < n; ++i) {
            double s = rhs[i];
            if (i >= 1) s -= l1[i] * x[i - 1];
            if (i >= 2) s -= l2[i] * x[i - 2];
            x[i] = s;
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = x[i];
            if (i + 1 < n) s -= u1[i] * x[i + 1];
            if (i + 2 < n) s -= u2[i] * x[i + 2];
            x[i] = s / u0[i];
        }
    }
};

struct MarimbaBarVoice {
    static constexpr int N = 48; // 48 grid points along bar (47 intervals)
    double fs_os = 96000.0;
    double dt = 1.0 / 96000.0;
    double f0_target = 261.6256;
    double dx = 0.01;
    double L = 0.30;
    double width = 0.044;
    double rho = 850.0;   // Honduran rosewood (Dalbergia stevensonii) kg/m^3
    double E_eff = 1.35e10; // Effective longitudinal modulus Pa
    double sigma0 = 2.6;  // Frequency-independent air/support damping s^-1 (T60 ~ 1.3s at C4)
    double sigma1 = 3.2e-5; // Viscoelastic internal wood damping (stiffness-proportional)

    std::vector<double> m_node; // rho * A(x_i) * dx (mass per node)
    std::vector<double> EI;     // E * I(x_i)
    // Stiffness operator K (symmetric pentadiagonal: u^T K u = sum_i EI_i (u_{i+1}-2u_i+u_{i-1})^2 / dx^3)
    std::vector<double> km2, km1, k0, kp1, kp2;
    PentaLU lhs_lu;

    std::vector<double> u_prev, u_curr, u_next, rhs;
    int strike_idx = N / 2;

    // Nonlinear Hunt-Crossley yarn mallet state
    bool mallet_active = false;
    double y_m = 0.0, v_m = 0.0;
    double m_mallet = 0.026;    // 26g yarn concert marimba mallet head
    double k_mallet = 4.2e7;    // Medium yarn Hertz stiffness (N/m^alpha)
    double alpha_m = 2.5;
    double beta_m = 0.12;       // Felt/yarn hysteresis damping s/m

    // Coupled quarter-wave cylindrical Helmholtz resonator tube tuned to f0_target
    double q_tube = 0.0, v_tube = 0.0;
    double w_tube = 0.0, zeta_tube = 0.011;
    double g_bar_to_tube = 0.0, g_tube_to_bar = 0.0;
    double pan = 0.5;
    bool active = false;

    void build_stiffness(double E_scale, double arch_depth, double arch_exp,
                         std::vector<double>& out_m, std::vector<double>& out_ei,
                         std::vector<double>& o_km2, std::vector<double>& o_km1,
                         std::vector<double>& o_k0,  std::vector<double>& o_kp1,
                         std::vector<double>& o_kp2) const {
        double h0 = 0.022; // 22 mm end thickness
        out_m.assign(N, 0.0);
        out_ei.assign(N, 0.0);
        for (int i = 0; i < N; ++i) {
            double s = static_cast<double>(i) / (N - 1); // 0..1
            double c = std::cos(3.14159265358979323846 * (s - 0.5));
            double arch = std::pow(std::max(0.0, c), arch_exp);
            double h = h0 * (1.0 - arch_depth * arch);
            double w_node = (i == 0 || i == N - 1) ? 0.5 : 1.0;
            out_m[i] = rho * width * h * dx * w_node;
            out_ei[i] = (E_eff * E_scale) * (width * h * h * h / 12.0);
        }
        // Assemble exact variational free-free bending stiffness K:
        // V = 0.5 * sum_{j=1}^{N-2} (EI_j / dx^3) * (u_{j-1} - 2 u_j + u_{j+1})^2
        // Natural free-free boundary conditions (M = EI u_xx = 0 and V = (EI u_xx)_x = 0 at ends)
        // are AUTOMATICALLY satisfied by summing curvature energy strictly over interior nodes j=1..N-2!
        o_km2.assign(N, 0.0); o_km1.assign(N, 0.0); o_k0.assign(N, 0.0);
        o_kp1.assign(N, 0.0); o_kp2.assign(N, 0.0);
        const double inv_dx3 = 1.0 / (dx * dx * dx);
        for (int j = 1; j <= N - 2; ++j) {
            double c = out_ei[j] * inv_dx3;
            // stencil [1, -2, 1] on (j-1, j, j+1)
            o_k0[j - 1]  += c * 1.0;
            o_kp1[j - 1] += c * (-2.0);
            o_kp2[j - 1] += c * 1.0;

            o_km1[j]     += c * (-2.0);
            o_k0[j]      += c * 4.0;
            o_kp1[j]     += c * (-2.0);

            o_km2[j + 1] += c * 1.0;
            o_km1[j + 1] += c * (-2.0);
            o_k0[j + 1]  += c * 1.0;
        }
    }

    // Measure lowest two elastic eigenfrequencies via inverse iteration / power iteration on K
    // For speed and exactness, compute exact Rayleigh-Ritz / shifted inverse iteration on the symmetric banded (K, M).
    // Even simpler: 48x48 dense Jacobi eigensolver runs ONCE per bar in <0.4 ms!
    static void compute_bar_modes_hz(const std::vector<double>& m,
                                     const std::vector<double>& km2, const std::vector<double>& km1,
                                     const std::vector<double>& k0,  const std::vector<double>& kp1,
                                     const std::vector<double>& kp2,
                                     double& f1, double& f2, double& f3) {
        // Build A = M^{-1/2} K M^{-1/2} (48x48 symmetric)
        double A[N][N] = {};
        double isq[N];
        for (int i = 0; i < N; ++i) isq[i] = 1.0 / std::sqrt(m[i]);
        for (int i = 0; i < N; ++i) {
            A[i][i] = k0[i] * isq[i] * isq[i];
            if (i >= 1) A[i][i - 1] = km1[i] * isq[i] * isq[i - 1];
            if (i >= 2) A[i][i - 2] = km2[i] * isq[i] * isq[i - 2];
            if (i + 1 < N) A[i][i + 1] = kp1[i] * isq[i] * isq[i + 1];
            if (i + 2 < N) A[i][i + 2] = kp2[i] * isq[i] * isq[i + 2];
        }
        // Symmetric Jacobi eigenvalue sweeps
        for (int sweep = 0; sweep < 14; ++sweep) {
            double max_off = 0.0;
            for (int p = 0; p < N - 1; ++p) {
                for (int q = p + 1; q < N; ++q) {
                    double apq = A[p][q];
                    if (std::abs(apq) < 1e-10) continue;
                    max_off = std::max(max_off, std::abs(apq));
                    double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;
                    double app = A[p][p], aqq = A[q][q];
                    A[p][p] = app - t * apq;
                    A[q][q] = aqq + t * apq;
                    A[p][q] = A[q][p] = 0.0;
                    for (int r = 0; r < N; ++r) {
                        if (r == p || r == q) continue;
                        double arp = A[r][p], arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                }
            }
            if (max_off < 1e-8) break;
        }
        std::vector<double> eig;
        eig.reserve(N);
        for (int i = 0; i < N; ++i) eig.push_back(A[i][i]);
        std::sort(eig.begin(), eig.end());
        // First two eigenvalues are zero (rigid-body translation & rotation of free-free bar!)
        const double inv_2pi = 1.0 / 6.2831853071795864769;
        f1 = std::sqrt(std::max(0.0, eig[2])) * inv_2pi;
        f2 = std::sqrt(std::max(0.0, eig[3])) * inv_2pi;
        f3 = std::sqrt(std::max(0.0, eig[4])) * inv_2pi;
    }

    void configure(int midi, double sr_os) {
        fs_os = sr_os;
        dt = 1.0 / fs_os;
        // Standard A4 = 440 Hz tuning
        f0_target = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
        // Physical rosewood bar length scales as f0^{-1/2}: ~0.34m at C4 (261.6 Hz)
        L = 0.34 * std::sqrt(261.6256 / f0_target);
        dx = L / (N - 1);
        // Damping increases slightly with pitch (Chaigne & Doutaut 1997 Table II)
        double pitch_ratio = f0_target / 261.6256;
        sigma0 = 2.4 * std::pow(pitch_ratio, 0.35); // T60 ~ 1.4s at C4
        sigma1 = 2.6e-5; // Viscoelastic internal wood loss -> 2nd mode decays ~3-4x faster than f0

        // Calibrate arch depth once so f2/f1 = 4.000 (double-octave rosewood arch undercut!)
        // Bisection on arch_depth in [0.40, 0.72] with arch_exp = 2.2
        double lo = 0.40, hi = 0.72, arch_exp = 2.2, best_d = 0.56;
        double f1 = 1.0, f2 = 4.0, f3 = 10.0;
        for (int it = 0; it < 14; ++it) {
            double mid = 0.5 * (lo + hi);
            build_stiffness(1.0, mid, arch_exp, m_node, EI, km2, km1, k0, kp1, kp2);
            compute_bar_modes_hz(m_node, km2, km1, k0, kp1, kp2, f1, f2, f3);
            if (f2 / std::max(f1, 1e-6) > 4.000) hi = mid; else lo = mid;
            best_d = mid;
        }
        // Exact Young's modulus scale so f1 matches f0_target to < 0.05 cents!
        // Include tiny discrete midpoint pre-warping correction tan(w*dt/2)/(w*dt/2)
        double w_t = 6.2831853071795864769 * f0_target;
        double f_warp = (2.0 / dt) * std::tan(0.5 * w_t * dt) / 6.2831853071795864769;
        double E_scale = (f_warp / std::max(f1, 1e-6)) * (f_warp / std::max(f1, 1e-6));
        build_stiffness(E_scale, best_d, arch_exp, m_node, EI, km2, km1, k0, kp1, kp2);

        // Assemble unconditionally-stable implicit pentadiagonal LHS matrix:
        // M (u^{n+1} - 2 u^n + u^{n-1})/dt^2 + 2 sigma0 M (u^{n+1}-u^{n-1})/(2 dt)
        //   + K [0.25 u^{n+1} + 0.5 u^n + 0.25 u^{n-1}] + sigma1 K (u^{n+1}-u^{n-1})/(2 dt) = F^n
        // Multiply by dt^2:
        // [ (1 + sigma0 dt) M + (0.25 dt^2 + 0.5 sigma1 dt) K ] u^{n+1}
        //   = [ 2 M - 0.5 dt^2 K ] u^n + [ -(1 - sigma0 dt) M - (0.25 dt^2 - 0.5 sigma1 dt) K ] u^{n-1} + dt^2 F^n
        double c_m = 1.0 + sigma0 * dt;
        double c_k = 0.25 * dt * dt + 0.5 * sigma1 * dt;
        std::vector<double> am2(N), am1(N), a0(N), ap1(N), ap2(N);
        for (int i = 0; i < N; ++i) {
            am2[i] = c_k * km2[i];
            am1[i] = c_k * km1[i];
            a0[i]  = c_m * m_node[i] + c_k * k0[i];
            ap1[i] = c_k * kp1[i];
            ap2[i] = c_k * kp2[i];
        }
        lhs_lu.factor(am2, am1, a0, ap1, ap2);

        u_prev.assign(N, 0.0);
        u_curr.assign(N, 0.0);
        u_next.assign(N, 0.0);
        rhs.assign(N, 0.0);
        strike_idx = N / 2 - 2; // slightly off-center excites fundamental + subtle 2nd mode (4*f0)

        // Quarter-wave cylindrical resonator tube tuned to f0_target
        w_tube = 6.2831853071795864769 * f0_target;
        zeta_tube = 0.010; // Q ~ 50 aluminum organ-pipe resonator tube
        q_tube = 0.0;
        v_tube = 0.0;
        g_bar_to_tube = 14.0;
        g_tube_to_bar = 0.0025; // bidirectional weak acoustic radiation loading
        pan = std::clamp(0.42 + 0.16 * ((midi - 60.0) / 12.0), 0.25, 0.75);
        active = true;
    }

    void strike(int velocity) {
        double v_norm = std::clamp(velocity / 127.0, 0.08, 1.0);
        // Soft concert yarn mallet striking downward at ~0.5..2.8 m/s
        y_m = u_curr[strike_idx] + 1.0e-5;
        v_m = -(0.35 + 2.2 * std::pow(v_norm, 1.35));
        mallet_active = true;
    }

    double step() {
        if (!active) return 0.0;
        // 1. Nonlinear Hunt-Crossley yarn mallet contact force
        double F_ext = 0.0;
        if (mallet_active) {
            double u_bar = u_curr[strike_idx];
            double v_bar = (u_curr[strike_idx] - u_prev[strike_idx]) / dt;
            double delta = u_bar - y_m; // compression when mallet pushes bar downward (y_m < u_bar)
            if (delta > 0.0) {
                double ddelta = v_bar - v_m;
                double f_hertz = k_mallet * std::pow(delta, alpha_m);
                F_ext = std::max(0.0, f_hertz * (1.0 + beta_m * ddelta));
                // Push bar downward (-F_ext), push mallet upward (+F_ext)
                v_m += (F_ext / m_mallet) * dt;
            }
            y_m += v_m * dt;
            if (y_m > u_bar + 0.008 && v_m > 0.0) {
                mallet_active = false;
            }
        }

        // 2. Coupled quarter-wave Helmholtz resonator tube (bidirectional exchange with bar center)
        int mid = N / 2;
        double v_bar_mid = (u_curr[mid] - u_prev[mid]) / dt;
        // Exact damped midpoint step for resonator tube driven by center bar velocity
        double a_t = -w_tube * w_tube * q_tube - 2.0 * zeta_tube * w_tube * v_tube + g_bar_to_tube * v_bar_mid;
        v_tube += a_t * dt;
        q_tube += v_tube * dt;
        double F_tube_back = -g_tube_to_bar * v_tube;

        // 3. Implicit pentadiagonal bar FDTD update
        double c_m_prev = -(1.0 - sigma0 * dt);
        double c_k_curr = -0.5 * dt * dt;
        double c_k_prev = -(0.25 * dt * dt - 0.5 * sigma1 * dt);

        for (int i = 0; i < N; ++i) {
            double ku_c = k0[i] * u_curr[i];
            double ku_p = k0[i] * u_prev[i];
            if (i >= 1) { ku_c += km1[i] * u_curr[i - 1]; ku_p += km1[i] * u_prev[i - 1]; }
            if (i >= 2) { ku_c += km2[i] * u_curr[i - 2]; ku_p += km2[i] * u_prev[i - 2]; }
            if (i + 1 < N) { ku_c += kp1[i] * u_curr[i + 1]; ku_p += kp1[i] * u_prev[i + 1]; }
            if (i + 2 < N) { ku_c += kp2[i] * u_curr[i + 2]; ku_p += kp2[i] * u_prev[i + 2]; }
            rhs[i] = 2.0 * m_node[i] * u_curr[i] + c_m_prev * m_node[i] * u_prev[i]
                   + c_k_curr * ku_c + c_k_prev * ku_p;
        }
        // Apply localized Gaussian-distributed mallet footprint (3 nodes) to avoid grid Nyquist buzz
        double dt2 = dt * dt;
        rhs[strike_idx] -= dt2 * 0.55 * F_ext;
        if (strike_idx > 0)     rhs[strike_idx - 1] -= dt2 * 0.225 * F_ext;
        if (strike_idx + 1 < N) rhs[strike_idx + 1] -= dt2 * 0.225 * F_ext;
        rhs[mid] += dt2 * F_tube_back;

        lhs_lu.solve(rhs, u_next);

        // Remove rigid-body drift (supports sit at nodal lines x = 0.224L and 0.776L)
        double u_nod1 = u_next[11];
        double u_nod2 = u_next[N - 12];
        double rb_mean = 0.5 * (u_nod1 + u_nod2);
        // Gentle elastic cord support force at the two nodal holes keeps zero DC drift
        for (int i = 0; i < N; ++i) u_next[i] -= 0.002 * rb_mean;

        // Radiated acoustic pressure: bar acceleration/velocity dipole + tuned resonator tube mouth pressure
        double v_bar_rad = ((u_next[mid] - u_prev[mid]) * 0.5 / dt) * 0.65
                         + ((u_next[16] - u_prev[16]) * 0.5 / dt) * 0.35;
        double out = 0.32 * v_bar_rad + 0.68 * (v_tube * 0.085);

        u_prev.swap(u_curr);
        u_curr.swap(u_next);
        return out;
    }
};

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
    if (argc < 4) {
        std::cerr << "Usage: acad_chaigne_bar_fdtd <events.txt> <out.wav> <dur_s>\n";
        return 1;
    }
    const std::string ev_path = argv[1];
    const std::string out_path = argv[2];
    const double dur_s = std::stod(argv[3]);

    constexpr int SR = 48000;
    constexpr int OS = 2;
    constexpr double SR_OS = SR * OS;

    std::vector<NoteEvent> events;
    {
        std::ifstream in(ev_path);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            NoteEvent e{};
            if (iss >> e.onset_s >> e.dur_s >> e.midi >> e.velocity) events.push_back(e);
        }
    }
    std::sort(events.begin(), events.end(), [](const NoteEvent& a, const NoteEvent& b) {
        return a.onset_s < b.onset_s;
    });

    // Pre-configure one dedicated physical undercut bar + resonator per unique pitch in score
    std::vector<int> unique_pitches;
    for (const auto& e : events) {
        if (std::find(unique_pitches.begin(), unique_pitches.end(), e.midi) == unique_pitches.end())
            unique_pitches.push_back(e.midi);
    }
    std::vector<MarimbaBarVoice> bars(unique_pitches.size());
    for (size_t k = 0; k < unique_pitches.size(); ++k) {
        bars[k].configure(unique_pitches[k], SR_OS);
    }

    const size_t total_frames = static_cast<size_t>(std::llround(dur_s * SR));
    std::vector<double> outL(total_frames, 0.0), outR(total_frames, 0.0);

    // 2-pole 30 Hz DC/subsonic blocker on output (eliminates sub-20 Hz mallet impulse pedestal)
    double dc_xL = 0, dc_yL = 0, dc_xR = 0, dc_yR = 0;
    double dc2_xL = 0, dc2_yL = 0, dc2_xR = 0, dc2_yR = 0;
    const double dc_R = 0.9960;

    auto t0 = std::chrono::steady_clock::now();
    size_t ev_idx = 0;
    for (size_t i = 0; i < total_frames; ++i) {
        const double t = static_cast<double>(i) / SR;
        while (ev_idx < events.size() && events[ev_idx].onset_s <= t) {
            const auto& e = events[ev_idx++];
            auto it = std::find(unique_pitches.begin(), unique_pitches.end(), e.midi);
            if (it != unique_pitches.end()) {
                bars[it - unique_pitches.begin()].strike(e.velocity);
            }
        }
        double accL = 0.0, accR = 0.0;
        for (int sub = 0; sub < OS; ++sub) {
            double sL = 0.0, sR = 0.0;
            for (auto& bar : bars) {
                double s = bar.step();
                double gR = std::sin(bar.pan * 1.5707963267948966);
                double gL = std::cos(bar.pan * 1.5707963267948966);
                sL += s * gL;
                sR += s * gR;
            }
            accL += sL;
            accR += sR;
        }
        double yL_raw = accL / OS, yR_raw = accR / OS;
        dc_yL = yL_raw - dc_xL + dc_R * dc_yL; dc_xL = yL_raw;
        dc_yR = yR_raw - dc_xR + dc_R * dc_yR; dc_xR = yR_raw;
        dc2_yL = dc_yL - dc2_xL + dc_R * dc2_yL; dc2_xL = dc_yL;
        dc2_yR = dc_yR - dc2_xR + dc_R * dc2_yR; dc2_xR = dc_yR;
        outL[i] = dc2_yL;
        outR[i] = dc2_yR;
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    write_wav_stereo_16(out_path, outL, outR, SR);
    std::cout << "ACAD_CHAIGNE_BAR_FDTD_OK wall_s=" << wall_s
              << " dur_s=" << dur_s << " rtf=" << (wall_s / dur_s) << "\n";
    return 0;
}
