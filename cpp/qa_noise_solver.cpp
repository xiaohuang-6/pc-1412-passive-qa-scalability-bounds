// Zero-dependency ISO C++17 open-system quantum annealing scalability solver
// for Physics Commons PC-1412 (partial result; disjoint from Issue #1915).
//
// Models:
//   1. Periodic 1D Transverse-Field Ising Model (TFIM): ED gaps vs Jordan-Wigner,
//      exact frequency-grouped Davies/Lindblad AME, T1/T2 decay, QJMC cross-check,
//      and exact 2^N Ising analog-noise Slepian benchmark (+ random +-1 graphs).
//   2. Ferromagnetic p-spin model (p = 2, 3, 4): permutation-symmetric spin-N/2
//      gap scaling, exact Davies AME, T2 feasibility-window collapse, and full
//      2^N symmetry-breaking disorder check.
//   3. Glued-trees graph (CFG02, n = 2, 3, 4): exact full-graph vs column-symmetric
//      spectra, full-graph Lindblad dephasing + analog link disorder leakage, and
//      n = 4 full-graph QJMC.
//   4. Passive QAC & stabilizer-penalty codes ([[3,1,3]] repetition, [[4,1]]
//      PAL-QAC, [[5,1,3]] perfect stabilizer code): exact AME + T1/T2 + analog
//      noise dynamic-range tradeoff E_p^*, Marvian-Lidar 2-local Z_1 splitting
//      test, and 2-logical-qubit [[4,1]] PAL-QAC (d=256) QJMC vs unencoded.
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -Werror cpp/qa_noise_solver.cpp -o qa_noise_solver
// Output: deterministic JSON written to stdout (or argv[1]).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double PI = 3.1415926535897932384626433832795;

// Deterministic xoshiro256** PRNG (exact reproducible bit-stream across platforms)
struct RNG {
    uint64_t s[4];
    explicit RNG(uint64_t seed) {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 4; ++i) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
            z += 0x9e3779b97f4a7c15ULL;
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next_u64() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }
    double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double normal() {
        double u1 = std::max(uniform(), 1e-300);
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

struct RMat {
    int n;
    std::vector<double> d;
    RMat(int n_, double v = 0.0) : n(n_), d(static_cast<size_t>(n_) * n_, v) {}
    double& operator()(int r, int c) { return d[static_cast<size_t>(r) * n + c]; }
    double operator()(int r, int c) const { return d[static_cast<size_t>(r) * n + c]; }
};

struct CMat {
    int n;
    std::vector<cd> d;
    CMat(int n_, cd v = cd(0.0, 0.0)) : n(n_), d(static_cast<size_t>(n_) * n_, v) {}
    cd& operator()(int r, int c) { return d[static_cast<size_t>(r) * n + c]; }
    cd operator()(int r, int c) const { return d[static_cast<size_t>(r) * n + c]; }
};

// Exact deterministic Jacobi symmetric eigensolver (returns eigenvalues ascending, columns of V = eigenvectors)
double jacobi_eigh(const RMat& A_in, std::vector<double>& evals, RMat& V) {
    const int n = A_in.n;
    RMat A = A_in;
    V = RMat(n, 0.0);
    for (int i = 0; i < n; ++i) V(i, i) = 1.0;

    for (int sweep = 0; sweep < 120; ++sweep) {
        double off_max = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = std::abs(A(p, q));
                if (apq > off_max) off_max = apq;
            }
        }
        if (off_max < 1e-14 * std::max(1.0, [&] {
                double mx = 0.0;
                for (int i = 0; i < n; ++i) mx = std::max(mx, std::abs(A(i, i)));
                return mx;
            }())) {
            break;
        }
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A(p, q);
                if (std::abs(apq) < 1e-16) continue;
                double app = A(p, p), aqq = A(q, q);
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A(p, p) = app - t * apq;
                A(q, q) = aqq + t * apq;
                A(p, q) = A(q, p) = 0.0;
                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A(k, p), akq = A(k, q);
                    A(k, p) = A(p, k) = c * akp - s * akq;
                    A(k, q) = A(q, k) = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = V(k, p), vkq = V(k, q);
                    V(k, p) = c * vkp - s * vkq;
                    V(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return A(a, a) < A(b, b);
    });
    evals.resize(n);
    RMat Vs(n, 0.0);
    for (int j = 0; j < n; ++j) {
        evals[j] = A(idx[j], idx[j]);
        double sgn = 1.0;
        double mx = 0.0;
        for (int i = 0; i < n; ++i) {
            if (std::abs(V(i, idx[j])) > mx + 1e-12) {
                mx = std::abs(V(i, idx[j]));
                sgn = (V(i, idx[j]) >= 0.0) ? 1.0 : -1.0;
            }
        }
        for (int i = 0; i < n; ++i) Vs(i, j) = sgn * V(i, idx[j]);
    }
    V = Vs;

    double max_res = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int k = 0; k < n; ++k) acc += A_in(i, k) * V(k, j);
            max_res = std::max(max_res, std::abs(acc - evals[j] * V(i, j)));
        }
    }
    return max_res;
}

// Sparse complex jump operator L = sum (r, c, val) |r><c|
struct SparseJump {
    std::vector<std::tuple<int, int, cd>> entries;
    double rate;
};

struct DMDiagnostics {
    double trace_err = 0.0;
    double herm_err = 0.0;
    double min_eig = 0.0;
};

double mat_trace_real(const CMat& rho) {
    double t = 0.0;
    for (int i = 0; i < rho.n; ++i) t += rho(i, i).real();
    return t;
}

double mat_herm_err(const CMat& rho) {
    double e = 0.0;
    for (int i = 0; i < rho.n; ++i) {
        for (int j = 0; j < rho.n; ++j) {
            e = std::max(e, std::abs(rho(i, j) - std::conj(rho(j, i))));
        }
    }
    return e;
}

// Trace distance 0.5 * ||A - B||_1 for Hermitian A, B (using real part if symmetric real, or Jacobi on A-B real/imag doubled)
double trace_norm_herm(const CMat& D) {
    const int n = D.n;
    // Check if D is essentially real symmetric
    double im_max = 0.0;
    for (int i = 0; i < n * n; ++i) im_max = std::max(im_max, std::abs(D.d[i].imag()));
    if (im_max < 1e-13) {
        RMat R(n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) R(i, j) = 0.5 * (D(i, j).real() + D(j, i).real());
        std::vector<double> ev;
        RMat V(n);
        jacobi_eigh(R, ev, V);
        double s = 0.0;
        for (double x : ev) s += std::abs(x);
        return s;
    }
    // Real block embedding [Re D, -Im D; Im D, Re D] has each eigenvalue twice
    RMat B(2 * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double re = 0.5 * (D(i, j).real() + D(j, i).real());
            double im = 0.5 * (D(i, j).imag() - D(j, i).imag());
            B(i, j) = re;
            B(i + n, j + n) = re;
            B(i, j + n) = -im;
            B(i + n, j) = im;
        }
    }
    std::vector<double> ev;
    RMat V(2 * n);
    jacobi_eigh(B, ev, V);
    double s = 0.0;
    for (double x : ev) s += std::abs(x);
    return 0.5 * s;
}

double min_eig_herm(const CMat& rho) {
    const int n = rho.n;
    double im_max = 0.0;
    for (int i = 0; i < n * n; ++i) im_max = std::max(im_max, std::abs(rho.d[i].imag()));
    if (im_max < 1e-13) {
        RMat R(n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) R(i, j) = 0.5 * (rho(i, j).real() + rho(j, i).real());
        std::vector<double> ev;
        RMat V(n);
        jacobi_eigh(R, ev, V);
        return ev.front();
    }
    RMat B(2 * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double re = 0.5 * (rho(i, j).real() + rho(j, i).real());
            double im = 0.5 * (rho(i, j).imag() - rho(j, i).imag());
            B(i, j) = re;
            B(i + n, j + n) = re;
            B(i, j + n) = -im;
            B(i + n, j) = im;
        }
    }
    std::vector<double> ev;
    RMat V(2 * n);
    jacobi_eigh(B, ev, V);
    return ev.front();
}

// Exact Ohmic KMS bath spectral function: gamma(omega) = 2 pi eta omega / (1 - exp(-beta omega)) * exp(-|omega|/wc)
// Satisfies gamma(-omega) = exp(-beta omega) gamma(+omega) identically.
double ohmic_kms_rate(double omega, double T, double eta, double wc) {
    double pref = 2.0 * PI * eta * std::exp(-std::abs(omega) / wc);
    if (T <= 1e-12) {
        return (omega > 0.0) ? pref * omega : 0.0;
    }
    double x = omega / T;
    if (std::abs(x) < 1e-7) {
        // omega / (1 - e^{-omega/T}) = T * (1 + x/2 + x^2/12 - x^4/720)
        return pref * T * (1.0 + 0.5 * x + x * x / 12.0);
    }
    if (x > 700.0) return pref * omega;
    if (x < -700.0) return 0.0;
    return pref * omega / (-std::expm1(-x));
}

// Add Davies frequency-grouped jumps for real symmetric coupling matrices {A_alpha} in eigenbasis V, evals
void build_davies_jumps_in_eig(const std::vector<RMat>& ops, const std::vector<double>& evals,
                               const RMat& V, double T, double eta, double wc,
                               std::vector<SparseJump>& jumps,
                               double freq_tol = 1e-8, double mat_tol = 1e-11) {
    const int n = static_cast<int>(evals.size());
    jumps.clear();
    // Collect all frequency buckets (deterministic sorted vector)
    struct Entry {
        int a, b;
        double val;
    };
    RMat tmp(n), Ae(n);
    for (const auto& A : ops) {
        // Ae = V^T A V
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) acc += A(i, k) * V(k, j);
                tmp(i, j) = acc;
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) acc += V(k, i) * tmp(k, j);
                Ae(i, j) = acc;
            }
        }
        std::vector<std::pair<double, Entry>> items;
        items.reserve(static_cast<size_t>(n) * n / 4);
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                double v = Ae(a, b);
                if (std::abs(v) > mat_tol) {
                    items.push_back({evals[b] - evals[a], Entry{a, b, v}});
                }
            }
        }
        std::sort(items.begin(), items.end(), [](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first < y.first;
            if (x.second.a != y.second.a) return x.second.a < y.second.a;
            return x.second.b < y.second.b;
        });
        size_t i = 0;
        while (i < items.size()) {
            size_t j = i + 1;
            double wsum = items[i].first;
            while (j < items.size() && std::abs(items[j].first - items[i].first) <= freq_tol) {
                wsum += items[j].first;
                ++j;
            }
            double omega = wsum / static_cast<double>(j - i);
            double rate = ohmic_kms_rate(omega, T, eta, wc);
            if (rate > 1e-18) {
                SparseJump sj;
                sj.rate = rate;
                sj.entries.reserve(j - i);
                for (size_t k = i; k < j; ++k) {
                    sj.entries.emplace_back(items[k].second.a, items[k].second.b, cd(items[k].second.val, 0.0));
                }
                jumps.push_back(std::move(sj));
            }
            i = j;
        }
    }
}

// Compute L*rho*L^dag - 0.5*(L^dag*L*rho + rho*L^dag*L) accumulated into drho
void add_dissipator(const SparseJump& sj, const CMat& rho, CMat& drho) {
    const int n = rho.n;
    const double r = sj.rate;
    const auto& E = sj.entries;
    if (E.size() == 1) {
        int a, b;
        cd v;
        std::tie(a, b, v) = E[0];
        double w = r * std::norm(v);
        drho(a, a) += w * rho(b, b);
        for (int k = 0; k < n; ++k) {
            drho(b, k) -= 0.5 * w * rho(b, k);
            drho(k, b) -= 0.5 * w * rho(k, b);
        }
        return;
    }
    // General sparse jump L
    // L * rho (only rows touched by L)
    // For efficiency accumulate Lrho(a, k) = sum_{b} v_{ab} rho(b, k)
    std::vector<int> rows;
    rows.reserve(E.size());
    for (const auto& e : E) rows.push_back(std::get<0>(e));
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    std::map<int, int> rmap;
    for (size_t i = 0; i < rows.size(); ++i) rmap[rows[i]] = static_cast<int>(i);

    std::vector<cd> Lrho(rows.size() * n, cd(0.0, 0.0));
    for (const auto& e : E) {
        int a, b;
        cd v;
        std::tie(a, b, v) = e;
        int ra = rmap[a];
        for (int k = 0; k < n; ++k) Lrho[static_cast<size_t>(ra) * n + k] += v * rho(b, k);
    }
    // Jump term: r * sum_{e1=(a,b1,v1), e2=(c,b2,v2)} ... wait: (L rho L^dag)_{a,c} = sum_b2 Lrho(a, b2) conj(v_{c, b2})
    for (const auto& e2 : E) {
        int c, b2;
        cd v2;
        std::tie(c, b2, v2) = e2;
        cd rc = r * std::conj(v2);
        for (size_t ia = 0; ia < rows.size(); ++ia) {
            int a = rows[ia];
            drho(a, c) += rc * Lrho[ia * n + b2];
        }
    }
    // Anticommutator: -0.5 * r * (M rho + rho M) where M = L^dag L
    // Compute M = sum_{(a,b1,v1),(a,b2,v2)} conj(v1)*v2 |b1><b2|
    std::map<int, std::vector<std::pair<int, cd>>> by_row;
    for (const auto& e : E) by_row[std::get<0>(e)].emplace_back(std::get<1>(e), std::get<2>(e));
    std::vector<std::tuple<int, int, cd>> M_entries;
    std::map<std::pair<int, int>, cd> M_map;
    for (const auto& kv : by_row) {
        const auto& vec = kv.second;
        for (const auto& p1 : vec) {
            for (const auto& p2 : vec) {
                M_map[{p1.first, p2.first}] += std::conj(p1.second) * p2.second;
            }
        }
    }
    for (const auto& kv : M_map) {
        if (std::abs(kv.second) > 1e-16) {
            int b1 = kv.first.first, b2 = kv.first.second;
            cd w = -0.5 * r * kv.second;
            for (int k = 0; k < n; ++k) {
                drho(b1, k) += w * rho(b2, k);
                drho(k, b2) += w * rho(k, b1);
            }
        }
    }
}

// Transform CMat from computational to eigenbasis: B = V^T A V (or reverse V A V^T if inverse=true)
void basis_transform(const CMat& A, const RMat& V, CMat& B, bool inverse) {
    const int n = A.n;
    CMat T(n);
    if (!inverse) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                cd acc(0.0, 0.0);
                for (int k = 0; k < n; ++k) acc += A(i, k) * V(k, j);
                T(i, j) = acc;
            }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                cd acc(0.0, 0.0);
                for (int k = 0; k < n; ++k) acc += V(k, i) * T(k, j);
                B(i, j) = acc;
            }
    } else {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                cd acc(0.0, 0.0);
                for (int k = 0; k < n; ++k) acc += A(i, k) * V(j, k);
                T(i, j) = acc;
            }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                cd acc(0.0, 0.0);
                for (int k = 0; k < n; ++k) acc += V(i, k) * T(k, j);
                B(i, j) = acc;
            }
    }
}

void rk4_step_eig(CMat& rho_eig, const std::vector<double>& evals,
                  const std::vector<SparseJump>& davies,
                  const std::vector<SparseJump>& extra_eig, double dt) {
    const int n = rho_eig.n;
    auto rhs = [&](const CMat& r, CMat& dr) {
        std::fill(dr.d.begin(), dr.d.end(), cd(0.0, 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                dr(i, j) = cd(0.0, -(evals[i] - evals[j])) * r(i, j);
            }
        }
        for (const auto& sj : davies) add_dissipator(sj, r, dr);
        for (const auto& sj : extra_eig) add_dissipator(sj, r, dr);
    };
    CMat k1(n), k2(n), k3(n), k4(n), tmp(n);
    rhs(rho_eig, k1);
    for (int i = 0; i < n * n; ++i) tmp.d[i] = rho_eig.d[i] + 0.5 * dt * k1.d[i];
    rhs(tmp, k2);
    for (int i = 0; i < n * n; ++i) tmp.d[i] = rho_eig.d[i] + 0.5 * dt * k2.d[i];
    rhs(tmp, k3);
    for (int i = 0; i < n * n; ++i) tmp.d[i] = rho_eig.d[i] + dt * k3.d[i];
    rhs(tmp, k4);
    for (int i = 0; i < n * n; ++i) {
        rho_eig.d[i] += (dt / 6.0) * (k1.d[i] + 2.0 * k2.d[i] + 2.0 * k3.d[i] + k4.d[i]);
    }
}

void rk4_step_comp(CMat& rho, const RMat& H, const std::vector<SparseJump>& jumps, double dt) {
    const int n = rho.n;
    auto rhs = [&](const CMat& r, CMat& dr) {
        std::fill(dr.d.begin(), dr.d.end(), cd(0.0, 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double acc_r = 0.0, acc_i = 0.0;
                for (int k = 0; k < n; ++k) {
                    acc_r += H(i, k) * r(k, j).real() - r(i, k).real() * H(k, j);
                    acc_i += H(i, k) * r(k, j).imag() - r(i, k).imag() * H(k, j);
                }
                dr(i, j) = cd(acc_i, -acc_r); // -i [H, r]
            }
        }
        for (const auto& sj : jumps) add_dissipator(sj, r, dr);
    };
    CMat k1(n), k2(n), k3(n), k4(n), tmp(n);
    rhs(rho, k1);
    for (int i = 0; i < n * n; ++i) tmp.d[i] = rho.d[i] + 0.5 * dt * k1.d[i];
    rhs(tmp, k2);
    for (int i = 0; i < n * n; ++i) tmp.d[i] = rho.d[i] + 0.5 * dt * k2.d[i];
    rhs(tmp, k3);
    for (int i = 0; i < n * n; ++i) tmp.d[i] = rho.d[i] + dt * k3.d[i];
    rhs(tmp, k4);
    for (int i = 0; i < n * n; ++i) {
        rho.d[i] += (dt / 6.0) * (k1.d[i] + 2.0 * k2.d[i] + 2.0 * k3.d[i] + k4.d[i]);
    }
}

SparseJump dense_to_sparse_eig(const RMat& A, const RMat& V, double rate, double tol = 1e-12) {
    const int n = A.n;
    RMat tmp(n), Ae(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int k = 0; k < n; ++k) acc += A(i, k) * V(k, j);
            tmp(i, j) = acc;
        }
    SparseJump sj;
    sj.rate = rate;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int k = 0; k < n; ++k) acc += V(k, i) * tmp(k, j);
            if (std::abs(acc) > tol) sj.entries.emplace_back(i, j, cd(acc, 0.0));
        }
    return sj;
}

// Compute Gibbs density matrix exp(-H/T) / Z in computational basis
CMat gibbs_state(const RMat& H, double T) {
    const int n = H.n;
    std::vector<double> ev;
    RMat V(n);
    jacobi_eigh(H, ev, V);
    double e0 = ev[0];
    std::vector<double> p(n);
    double Z = 0.0;
    for (int i = 0; i < n; ++i) {
        double arg = (T <= 1e-12) ? ((ev[i] - e0 < 1e-12) ? 0.0 : -1000.0) : -(ev[i] - e0) / T;
        p[i] = (arg < -700.0) ? 0.0 : std::exp(arg);
        Z += p[i];
    }
    for (int i = 0; i < n; ++i) p[i] /= Z;
    CMat rho(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int k = 0; k < n; ++k) acc += V(i, k) * p[k] * V(j, k);
            rho(i, j) = cd(acc, 0.0);
        }
    return rho;
}

// Build single-qubit Pauli Z, X, sigma^- on N-qubit system (LSB = qubit 0)
RMat build_pauli_z(int N, int q) {
    int d = 1 << N;
    RMat M(d, 0.0);
    for (int s = 0; s < d; ++s) M(s, s) = ((s >> q) & 1) ? -1.0 : 1.0;
    return M;
}
RMat build_pauli_x(int N, int q) {
    int d = 1 << N;
    RMat M(d, 0.0);
    for (int s = 0; s < d; ++s) M(s ^ (1 << q), s) = 1.0;
    return M;
}

double estimate_rk4_rate_bound(const std::vector<double>& evals,
                               const std::vector<SparseJump>& j1,
                               const std::vector<SparseJump>& j2) {
    double span = evals.back() - evals.front();
    int n = static_cast<int>(evals.size());
    std::vector<double> diag_loss(n, 0.0);
    auto accum = [&](const std::vector<SparseJump>& js) {
        for (const auto& sj : js) {
            for (const auto& e : sj.entries) {
                int b = std::get<1>(e);
                diag_loss[b] += sj.rate * std::norm(std::get<2>(e));
            }
        }
    };
    accum(j1);
    accum(j2);
    double max_loss = 0.0;
    for (double x : diag_loss) max_loss = std::max(max_loss, x);
    return std::max(1.0, span + 2.0 * max_loss);
}

// General time-dependent AME evolution with midpoint piecewise-constant eigenbasis
// Initial state = exact ground state of H(0)
template <typename HFn>
CMat evolve_ame(int d, HFn H_of_s, const std::vector<RMat>& bath_ops,
                const std::vector<std::pair<RMat, double>>& extra_ops,
                double tf, double T, double eta, double wc, int n_slices, int substeps,
                DMDiagnostics& diag_out, bool use_davies = true) {
    CMat rho(d);
    {
        RMat H0 = H_of_s(0.0);
        std::vector<double> ev0;
        RMat V0(d);
        jacobi_eigh(H0, ev0, V0);
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                rho(i, j) = cd(V0(i, 0) * V0(j, 0), 0.0);
    }
    double ds = 1.0 / static_cast<double>(n_slices);
    double dt_slice = tf * ds;
    std::vector<SparseJump> davies, extra_eig;
    std::vector<double> evals;
    RMat V(d);
    CMat rho_eig(d);
    for (int m = 0; m < n_slices; ++m) {
        double sm = (m + 0.5) * ds;
        RMat Hm = H_of_s(sm);
        jacobi_eigh(Hm, evals, V);
        davies.clear();
        if (use_davies && eta > 0.0) {
            build_davies_jumps_in_eig(bath_ops, evals, V, T, eta, wc, davies);
        }
        extra_eig.clear();
        for (const auto& op : extra_ops) {
            if (op.second > 0.0) extra_eig.push_back(dense_to_sparse_eig(op.first, V, op.second));
        }
        double rbound = estimate_rk4_rate_bound(evals, davies, extra_eig);
        int nsub = std::max(substeps, static_cast<int>(std::ceil(dt_slice * rbound / 0.3)));
        double dt = dt_slice / static_cast<double>(nsub);
        basis_transform(rho, V, rho_eig, false);
        for (int sub = 0; sub < nsub; ++sub) {
            rk4_step_eig(rho_eig, evals, davies, extra_eig, dt);
        }
        basis_transform(rho_eig, V, rho, true);
    }
    diag_out.trace_err = std::abs(mat_trace_real(rho) - 1.0);
    diag_out.herm_err = mat_herm_err(rho);
    diag_out.min_eig = min_eig_herm(rho);
    return rho;
}

// =========================================================================
// Helper: Exact TFIM Hamiltonian (periodic chain, H = -(1-s) sum X - s (sum ZZ + disorder))
// =========================================================================
RMat tfim_H(int N, double s, double J = 1.0, const std::vector<double>& dh = {},
            const std::vector<double>& dJ = {}) {
    int d = 1 << N;
    RMat H(d, 0.0);
    double A = 1.0 - s;
    double B = s;
    for (int st = 0; st < d; ++st) {
        double ez = 0.0;
        for (int i = 0; i < N; ++i) {
            double si = ((st >> i) & 1) ? -1.0 : 1.0;
            double sj = ((st >> ((i + 1) % N)) & 1) ? -1.0 : 1.0;
            double Ji = J + (dJ.empty() ? 0.0 : dJ[i]);
            ez -= Ji * si * sj;
            if (!dh.empty()) ez += dh[i] * si;
            H(st ^ (1 << i), st) -= A;
        }
        H(st, st) += B * ez;
    }
    return H;
}

// Exact p-spin permutation-symmetric spin-N/2 sector Hamiltonian (d = N+1)
// H(s) = -(1-s) * 2 S_x - s * N * (2 S_z / N)^p, where S = N/2
RMat pspin_sym_H(int N, int p, double s) {
    int d = N + 1;
    RMat H(d, 0.0);
    double S = 0.5 * N;
    double A = 1.0 - s;
    double B = s;
    for (int k = 0; k <= N; ++k) {
        double m = S - static_cast<double>(k); // S_z eigenvalue
        double z_norm = (2.0 * m) / static_cast<double>(N);
        H(k, k) = -B * static_cast<double>(N) * std::pow(z_norm, p);
        if (k < N) {
            // <k+1| S_- |k> = sqrt((S+m)(S-m+1)) = sqrt((N-k)(k+1))
            double tx = -A * std::sqrt(static_cast<double>((N - k) * (k + 1)));
            H(k, k + 1) = tx;
            H(k + 1, k) = tx;
        }
    }
    return H;
}

// Full 2^N p-spin Hamiltonian with optional analog disorder (for symmetry-breaking check)
RMat pspin_full_H(int N, int p, double s, const std::vector<double>& dh,
                  const std::vector<double>& dJ_pair) {
    int d = 1 << N;
    RMat H(d, 0.0);
    double A = 1.0 - s, B = s;
    for (int st = 0; st < d; ++st) {
        double mz = 0.0;
        for (int i = 0; i < N; ++i) {
            double si = ((st >> i) & 1) ? -1.0 : 1.0;
            mz += si;
            H(st ^ (1 << i), st) -= A;
        }
        double ep = -static_cast<double>(N) * std::pow(mz / static_cast<double>(N), p);
        if (!dh.empty()) {
            for (int i = 0; i < N; ++i) {
                double si = ((st >> i) & 1) ? -1.0 : 1.0;
                ep += dh[i] * si;
            }
        }
        if (!dJ_pair.empty()) {
            int idx = 0;
            for (int i = 0; i < N; ++i) {
                double si = ((st >> i) & 1) ? -1.0 : 1.0;
                for (int j = i + 1; j < N; ++j) {
                    double sj = ((st >> j) & 1) ? -1.0 : 1.0;
                    ep += dJ_pair[idx++] * si * sj;
                }
            }
        }
        H(st, st) += B * ep;
    }
    return H;
}

// Glued-trees graph G_n (CFG02 quant-ph/0103020):
//   Two binary trees of depth n sharing the middle column j=n of 2^n vertices.
//   Total vertices V = 3 * 2^n - 2; columns j = 0..2n with sizes 2^j (j<=n), 2^(2n-j) (j>n).
struct GluedTree {
    int n;
    int V;
    std::vector<int> col_of;
    std::vector<std::pair<int, int>> edges;
    int left_root = 0;
    int right_root = 0;
};

GluedTree build_glued_tree(int n) {
    GluedTree G;
    G.n = n;
    int left_nodes = (1 << (n + 1)) - 1;
    int right_internal = (1 << n) - 1;
    G.V = left_nodes + right_internal;
    G.col_of.resize(G.V);
    // Left binary tree: root 0, node u at depth d has children 2u+1, 2u+2
    for (int u = 0; u < left_nodes; ++u) {
        int d = 0;
        int t = u + 1;
        while (t >>= 1) ++d;
        G.col_of[u] = d;
        if (d < n) {
            G.edges.emplace_back(u, 2 * u + 1);
            G.edges.emplace_back(u, 2 * u + 2);
        }
    }
    // Right binary tree rooted at right_root = V - 1; assign indices backwards by level
    // Reverse mapping: right tree local index r in [0, (1<<(n+1))-2], leaves r in [(1<<n)-1, (1<<(n+1))-2]
    // glue to left leaves via a fixed regular 2-to-2 cycle permutation (Wait: in CFG02 two trees share the middle column:
    // each middle-column vertex has 1 parent in left tree and 1 parent in right tree! Total degree 2 at middle, 3 interior, 2 roots.)
    int right_offset = left_nodes; // maps r in [0, (1<<n)-2] to right_offset + r
    G.right_root = right_offset;
    for (int r = 0; r < right_internal; ++r) {
        int d = 0;
        int t = r + 1;
        while (t >>= 1) ++d;
        int u = right_offset + r;
        G.col_of[u] = 2 * n - d;
        for (int b = 0; b < 2; ++b) {
            int ch = 2 * r + 1 + b;
            if (ch < right_internal) {
                G.edges.emplace_back(u, right_offset + ch);
            } else {
                // Leaf of right tree identified with a vertex of middle column [ (1<<n)-1, (1<<(n+1))-2 ]
                int leaf_r = ch - right_internal;
                // Fixed nontrivial permutation (reverse+shift) so graph is genuinely welded
                int mid_count = 1 << n;
                int left_leaf = (mid_count - 1) + ((leaf_r * 3 + 1) % mid_count);
                G.edges.emplace_back(u, left_leaf);
            }
        }
    }
    return G;
}

RMat glued_tree_H(const GluedTree& G, double s, const std::vector<double>& dJ = {}) {
    RMat H(G.V, 0.0);
    double w_walk = 4.0 * s * (1.0 - s) / std::sqrt(2.0);
    H(G.left_root, G.left_root) -= (1.0 - s);
    H(G.right_root, G.right_root) -= s;
    for (size_t e = 0; e < G.edges.size(); ++e) {
        int u = G.edges[e].first, v = G.edges[e].second;
        double Juv = w_walk * (1.0 + (dJ.empty() ? 0.0 : dJ[e]));
        H(u, v) -= Juv;
        H(v, u) -= Juv;
    }
    return H;
}

// Column-symmetric (2n+1)-dim tridiagonal matrix (CFG02 Eq. (9))
RMat glued_tree_col_H(int n, double s) {
    int d = 2 * n + 1;
    RMat H(d, 0.0);
    H(0, 0) = -(1.0 - s);
    H(d - 1, d - 1) = -s;
    double w_walk = 4.0 * s * (1.0 - s); // sqrt(2) * w_walk_orig / sqrt(2) = 4s(1-s)
    for (int j = 0; j < d - 1; ++j) {
        H(j, j + 1) = -w_walk;
        H(j + 1, j) = -w_walk;
    }
    return H;
}

// Find minimum spectral gap along s in [0, 1] with coarse scan + golden-section refinement
template <typename HFn>
std::pair<double, double> find_min_gap(HFn H_of_s, int n_grid = 201) {
    auto gap_at = [&](double s) {
        RMat H = H_of_s(s);
        std::vector<double> ev;
        RMat V(H.n);
        jacobi_eigh(H, ev, V);
        return ev[1] - ev[0];
    };
    double best_s = 0.5, best_g = 1e30;
    for (int i = 0; i < n_grid; ++i) {
        double s = static_cast<double>(i) / (n_grid - 1);
        double g = gap_at(s);
        if (g < best_g) {
            best_g = g;
            best_s = s;
        }
    }
    double a = std::max(0.0, best_s - 2.0 / (n_grid - 1));
    double b = std::min(1.0, best_s + 2.0 / (n_grid - 1));
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    double c = b - gr * (b - a), d = a + gr * (b - a);
    double fc = gap_at(c), fd = gap_at(d);
    for (int it = 0; it < 40; ++it) {
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = gap_at(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = gap_at(d);
        }
    }
    double sm = 0.5 * (a + b);
    double gm = gap_at(sm);
    return {sm, gm};
}

// =========================================================================
// Stabilizer / QAC builders
// =========================================================================
// Build Pauli string operator (Z=3, X=1, Y=2 -> real only for even Y count)
RMat pauli_string_real(int N, const std::string& pstr) {
    int d = 1 << N;
    RMat M(d, 0.0);
    for (int s = 0; s < d; ++s) {
        int ns = s;
        double ph = 1.0;
        for (int q = 0; q < N; ++q) {
            char c = pstr[q];
            if (c == 'Z') {
                if ((s >> q) & 1) ph = -ph;
            } else if (c == 'X') {
                ns ^= (1 << q);
            }
        }
        M(ns, s) += ph;
    }
    return M;
}

// 1-logical-qubit [[5,1,3]] code stabilizers: XZZXI, IXZZX, XIXZZ, ZXIXZ; logical Zbar = ZZZZZ, Xbar = XXXXX
std::vector<RMat> build_513_stabilizers() {
    std::vector<std::string> gens = {"XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"};
    std::vector<RMat> ops;
    for (const auto& g : gens) ops.push_back(pauli_string_real(5, g));
    return ops;
}

// Compute logical |0_L> projector of [[5,1,3]] code (common +1 eigenspace of 4 gens and Zbar=+1)
std::vector<double> build_513_logical_vec(int z_val) {
    int d = 32;
    RMat P(d, 0.0);
    auto gens = build_513_stabilizers();
    RMat Zbar = pauli_string_real(5, "ZZZZZ");
    for (int i = 0; i < d; ++i) P(i, i) = 1.0;
    auto mul = [&](const RMat& A, const RMat& B) {
        RMat C(d, 0.0);
        for (int i = 0; i < d; ++i)
            for (int k = 0; k < d; ++k) {
                double a = A(i, k);
                if (a == 0.0) continue;
                for (int j = 0; j < d; ++j) C(i, j) += a * B(k, j);
            }
        return C;
    };
    for (const auto& G : gens) {
        RMat Proj(d, 0.0);
        for (int i = 0; i < d; ++i) Proj(i, i) = 0.5;
        for (int i = 0; i < d * d; ++i) Proj.d[i] += 0.5 * G.d[i];
        P = mul(Proj, P);
    }
    RMat Pz(d, 0.0);
    for (int i = 0; i < d; ++i) Pz(i, i) = 0.5;
    double sgn = (z_val == 0) ? 0.5 : -0.5;
    for (int i = 0; i < d * d; ++i) Pz.d[i] += sgn * Zbar.d[i];
    P = mul(Pz, P);
    std::vector<double> ev;
    RMat V(d);
    jacobi_eigh(P, ev, V);
    std::vector<double> vec(d);
    for (int i = 0; i < d; ++i) vec[i] = V(i, d - 1);
    return vec;
}

double vec_expect_rho(const std::vector<double>& v, const CMat& rho) {
    int n = rho.n;
    double acc = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            acc += v[i] * rho(i, j).real() * v[j];
    return acc;
}

// =========================================================================
// Quantum-jump Monte Carlo (QJMC) on state vector (xoshiro256**)
// =========================================================================
// Generic RK4 QJMC for arbitrary sparse H(s) action + list of simple Pauli/projector jumps
template <typename HVecFn>
std::vector<double> run_qjmc_generic(int d, const std::vector<cd>& psi0, HVecFn apply_H,
                                     const std::vector<std::function<void(const std::vector<cd>&, std::vector<cd>&, double&)>>& jump_apply,
                                     double tf, int n_steps, int n_traj, uint64_t seed) {
    RNG rng(seed);
    double dt = tf / static_cast<double>(n_steps);
    std::vector<double> avg_pop(d, 0.0);
    std::vector<cd> psi(d), k1(d), k2(d), k3(d), k4(d), tmp(d), jtmp(d);
    std::vector<double> jprobs(jump_apply.size(), 0.0);
    for (int tr = 0; tr < n_traj; ++tr) {
        psi = psi0;
        for (int st = 0; st < n_steps; ++st) {
            double s = (st + 0.5) / static_cast<double>(n_steps);
            // Compute jump weights dp_k = dt * rate_k * ||L_k psi||^2
            double dp_tot = 0.0;
            for (size_t k = 0; k < jump_apply.size(); ++k) {
                double n2 = 0.0;
                jump_apply[k](psi, jtmp, n2);
                jprobs[k] = dt * n2;
                dp_tot += jprobs[k];
            }
            if (rng.uniform() < dp_tot && dp_tot > 0.0) {
                double u = rng.uniform() * dp_tot;
                double acc = 0.0;
                size_t chosen = jump_apply.size() - 1;
                for (size_t k = 0; k < jump_apply.size(); ++k) {
                    acc += jprobs[k];
                    if (u <= acc) {
                        chosen = k;
                        break;
                    }
                }
                double n2 = 0.0;
                jump_apply[chosen](psi, jtmp, n2);
                double invn = (n2 > 1e-30) ? 1.0 / std::sqrt(n2) : 1.0;
                for (int i = 0; i < d; ++i) psi[i] = jtmp[i] * invn;
            } else {
                // No-jump evolution with effective anti-Hermitian term -0.5 * sum_k L_k^dag L_k
                // For Pauli/projector/sigma^- jumps with L_k^dag L_k diagonal, approximate cleanly by
                // RK4 under H(s) and renormalizing after multiplying diagonal decay factor!
                auto rhs = [&](const std::vector<cd>& v, std::vector<cd>& dv) {
                    apply_H(s, v, dv);
                    for (int i = 0; i < d; ++i) dv[i] *= cd(0.0, -1.0);
                };
                rhs(psi, k1);
                for (int i = 0; i < d; ++i) tmp[i] = psi[i] + 0.5 * dt * k1[i];
                rhs(tmp, k2);
                for (int i = 0; i < d; ++i) tmp[i] = psi[i] + 0.5 * dt * k2[i];
                rhs(tmp, k3);
                for (int i = 0; i < d; ++i) tmp[i] = psi[i] + dt * k3[i];
                rhs(tmp, k4);
                double n2 = 0.0;
                for (int i = 0; i < d; ++i) {
                    psi[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                    n2 += std::norm(psi[i]);
                }
                double invn = 1.0 / std::sqrt(std::max(n2, 1e-30));
                for (int i = 0; i < d; ++i) psi[i] *= invn;
            }
        }
        for (int i = 0; i < d; ++i) avg_pop[i] += std::norm(psi[i]);
    }
    for (int i = 0; i < d; ++i) avg_pop[i] /= static_cast<double>(n_traj);
    return avg_pop;
}

// =========================================================================
// JSON helpers
// =========================================================================
std::string fmt(double x) {
    if (!std::isfinite(x)) throw std::runtime_error("Non-finite float in output!");
    std::ostringstream oss;
    oss << std::setprecision(12) << x;
    return oss.str();
}

// Exact Ising energy for classical spin configuration st (bit=0 -> +1, bit=1 -> -1)
double ising_energy(int N, int st, const std::vector<double>& h,
                    const std::vector<std::tuple<int, int, double>>& edges) {
    double e = 0.0;
    for (int i = 0; i < N; ++i) {
        double si = ((st >> i) & 1) ? -1.0 : 1.0;
        e += h[i] * si;
    }
    for (const auto& ed : edges) {
        int u, v;
        double J;
        std::tie(u, v, J) = ed;
        double su = ((st >> u) & 1) ? -1.0 : 1.0;
        double sv = ((st >> v) & 1) ? -1.0 : 1.0;
        e += J * su * sv;
    }
    return e;
}

// Exact Gaussian pair-survival probability p(z) = 0.5 * erfc(z / sqrt(2))
double tail_prob(double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); }

} // namespace

int main(int argc, char** argv) {
    try {
        std::ostringstream out;
        out << std::setprecision(12);
        out << "{\n";
        out << "  \"schema\": \"pc1412-cpp-results/1\",\n";

        double global_max_jacobi_res = 0.0;
        double global_max_trace_err = 0.0;
        double global_max_herm_err = 0.0;
        double global_min_dm_eig = 0.0;

        // =================================================================
        // 0. Static AME KMS detailed-balance fixed-point certification
        // =================================================================
        out << "  \"kms_fixed_point_checks\": [\n";
        {
            struct KmsCase {
                std::string name;
                double T;
                double tf;
            };
            std::vector<KmsCase> cases = {
                {"tfim_N3_s05", 0.5, 18.0},
                {"pspin3_N6_s05", 0.4, 50.0},
                {"qac41_Ep1_s06", 0.6, 20.0},
            };
            for (size_t ci = 0; ci < cases.size(); ++ci) {
                const auto& cs = cases[ci];
                RMat H(1);
                std::vector<RMat> bops;
                if (ci == 0) {
                    H = tfim_H(3, 0.5, 1.0);
                    for (int q = 0; q < 3; ++q) bops.push_back(build_pauli_z(3, q));
                } else if (ci == 1) {
                    H = pspin_sym_H(6, 3, 0.5);
                    RMat Sz(7, 0.0);
                    for (int k = 0; k <= 6; ++k) Sz(k, k) = (3.0 - k) / std::sqrt(3.0);
                    bops.push_back(Sz);
                    RMat Sx(7, 0.0);
                    for (int k = 0; k < 6; ++k) {
                        double v = 0.5 * std::sqrt(static_cast<double>((6 - k) * (k + 1))) / std::sqrt(3.0);
                        Sx(k, k + 1) = Sx(k + 1, k) = v;
                    }
                    bops.push_back(Sx);
                } else {
                    int d = 16;
                    H = RMat(d, 0.0);
                    double Ep = 1.0, alpha = 4.0, hL = -0.3;
                    for (int st = 0; st < d; ++st) {
                        double z3 = ((st >> 3) & 1) ? -1.0 : 1.0;
                        double ez = 0.0;
                        for (int q = 0; q < 3; ++q) {
                            double zq = ((st >> q) & 1) ? -1.0 : 1.0;
                            ez += -Ep * zq * z3 + alpha * hL * zq;
                            H(st ^ (1 << q), st) -= 0.4;
                        }
                        H(st ^ (1 << 3), st) -= 0.4;
                        H(st, st) += 0.6 * ez;
                    }
                    for (int q = 0; q < 4; ++q) {
                        bops.push_back(build_pauli_z(4, q));
                        bops.push_back(build_pauli_x(4, q));
                    }
                }
                int d = H.n;
                std::vector<double> ev;
                RMat V(d);
                double jres = jacobi_eigh(H, ev, V);
                global_max_jacobi_res = std::max(global_max_jacobi_res, jres);
                std::vector<SparseJump> davies;
                build_davies_jumps_in_eig(bops, ev, V, cs.T, 0.08, 20.0, davies);
                // Start from maximally mixed or excited pure state |d-1>
                CMat rho(d), rho_eig(d);
                rho(d - 1, d - 1) = cd(1.0, 0.0);
                basis_transform(rho, V, rho_eig, false);
                std::vector<SparseJump> empty;
                double rbound = estimate_rk4_rate_bound(ev, davies, empty);
                int steps = std::max(300, static_cast<int>(std::ceil(cs.tf * rbound / 0.8)));
                double dt = cs.tf / static_cast<double>(steps);
                for (int st = 0; st < steps; ++st) rk4_step_eig(rho_eig, ev, davies, empty, dt);
                basis_transform(rho_eig, V, rho, true);
                CMat rg = gibbs_state(H, cs.T);
                CMat diff(d);
                for (int i = 0; i < d * d; ++i) diff.d[i] = rho.d[i] - rg.d[i];
                double td = 0.5 * trace_norm_herm(diff);
                double tr_e = std::abs(mat_trace_real(rho) - 1.0);
                double hm_e = mat_herm_err(rho);
                double me = min_eig_herm(rho);
                global_max_trace_err = std::max(global_max_trace_err, tr_e);
                global_max_herm_err = std::max(global_max_herm_err, hm_e);
                global_min_dm_eig = std::min(global_min_dm_eig, me);
                out << "    {\"case\": \"" << cs.name << "\", \"T\": " << fmt(cs.T)
                    << ", \"trace_dist_to_gibbs\": " << fmt(td)
                    << ", \"trace_err\": " << fmt(tr_e)
                    << ", \"herm_err\": " << fmt(hm_e)
                    << ", \"min_eig\": " << fmt(me)
                    << ", \"jacobi_res\": " << fmt(jres) << "}"
                    << (ci + 1 < cases.size() ? "," : "") << "\n";
            }
        }
        out << "  ],\n";

        // =================================================================
        // 1. Periodic 1D TFIM: exact ED gaps vs Jordan-Wigner + AME + QJMC
        // =================================================================
        out << "  \"tfim_gaps\": [\n";
        {
            std::vector<int> Ns = {4, 6, 8, 10};
            for (size_t ni = 0; ni < Ns.size(); ++ni) {
                int N = Ns[ni];
                int d = 1 << N;
                // Compute full gap at s=0.5 (h=J=1) using Jacobi for N<=6, Lanczos/shift-invert power for N=8,10
                if (N <= 6) {
                    RMat H = tfim_H(N, 0.5, 1.0);
                    // Scale by 2 so H = -sum ZZ - sum X (h=J=1)
                    for (double& x : H.d) x *= 2.0;
                    std::vector<double> ev;
                    RMat V(d);
                    double jres = jacobi_eigh(H, ev, V);
                    global_max_jacobi_res = std::max(global_max_jacobi_res, jres);
                    // Parity operator prod X_i flips all bits
                    int mask = d - 1;
                    std::vector<double> ev_even;
                    for (int j = 0; j < d; ++j) {
                        double pexp = 0.0;
                        for (int st = 0; st < d; ++st) pexp += V(st, j) * V(st ^ mask, j);
                        if (pexp > 0.5) ev_even.push_back(ev[j]);
                    }
                    double g_full = ev[1] - ev[0];
                    double g_even = ev_even[1] - ev_even[0];
                    double jw_full = 2.0 * std::tan(PI / (4.0 * N));
                    double jw_even = 8.0 * std::sin(PI / (2.0 * N));
                    out << "    {\"N\": " << N << ", \"d\": " << d
                        << ", \"gap_full\": " << fmt(g_full)
                        << ", \"jw_full\": " << fmt(jw_full)
                        << ", \"err_full\": " << fmt(std::abs(g_full - jw_full))
                        << ", \"gap_even\": " << fmt(g_even)
                        << ", \"jw_even\": " << fmt(jw_even)
                        << ", \"err_even\": " << fmt(std::abs(g_even - jw_even)) << "}"
                        << (ni + 1 < Ns.size() ? "," : "") << "\n";
                } else {
                    // Matrix-free Lanczos in full space (35 steps) to get lowest eigenvalues for N=8,10
                    auto matvec = [&](const std::vector<double>& v, std::vector<double>& y) {
                        std::fill(y.begin(), y.end(), 0.0);
                        for (int st = 0; st < d; ++st) {
                            double ez = 0.0;
                            for (int i = 0; i < N; ++i) {
                                double si = ((st >> i) & 1) ? -1.0 : 1.0;
                                double sj = ((st >> ((i + 1) % N)) & 1) ? -1.0 : 1.0;
                                ez -= si * sj;
                                y[st ^ (1 << i)] -= v[st];
                            }
                            y[st] += ez * v[st];
                        }
                    };
                    auto lanczos_low2 = [&](int parity) {
                        RNG rng(141200 + N * 10 + (parity > 0 ? 1 : 2));
                        int m = 60;
                        int mask = d - 1;
                        std::vector<double> q(d), qprev(d, 0.0), w(d);
                        double n2 = 0.0;
                        for (int i = 0; i < d; ++i) {
                            double x = rng.normal();
                            q[i] = x;
                        }
                        for (int i = 0; i < d; ++i) {
                            if (i < (i ^ mask)) {
                                double a = 0.5 * (q[i] + parity * q[i ^ mask]);
                                q[i] = a;
                                q[i ^ mask] = parity * a;
                            }
                        }
                        for (double x : q) n2 += x * x;
                        double invn = 1.0 / std::sqrt(n2);
                        for (double& x : q) x *= invn;
                        std::vector<std::vector<double>> Qbasis;
                        Qbasis.reserve(m);
                        std::vector<double> alpha(m), beta(m);
                        for (int k = 0; k < m; ++k) {
                            Qbasis.push_back(q);
                            matvec(q, w);
                            // Project parity
                            for (int i = 0; i < d; ++i) {
                                if (i < (i ^ mask)) {
                                    double a = 0.5 * (w[i] + parity * w[i ^ mask]);
                                    w[i] = a;
                                    w[i ^ mask] = parity * a;
                                }
                            }
                            double al = 0.0;
                            for (int i = 0; i < d; ++i) al += q[i] * w[i];
                            alpha[k] = al;
                            for (int i = 0; i < d; ++i) {
                                w[i] -= al * q[i] + (k > 0 ? beta[k - 1] * qprev[i] : 0.0);
                            }
                            // Full Gram-Schmidt reorthogonalization (eliminates Lanczos ghosts)
                            for (int j = 0; j <= k; ++j) {
                                double dot = 0.0;
                                for (int i = 0; i < d; ++i) dot += Qbasis[j][i] * w[i];
                                for (int i = 0; i < d; ++i) w[i] -= dot * Qbasis[j][i];
                            }
                            double b2 = 0.0;
                            for (int i = 0; i < d; ++i) b2 += w[i] * w[i];
                            beta[k] = std::sqrt(b2);
                            if (beta[k] < 1e-13) {
                                m = k + 1;
                                break;
                            }
                            qprev = q;
                            for (int i = 0; i < d; ++i) q[i] = w[i] / beta[k];
                        }
                        RMat Tmat(m, 0.0);
                        for (int k = 0; k < m; ++k) {
                            Tmat(k, k) = alpha[k];
                            if (k + 1 < m) Tmat(k, k + 1) = Tmat(k + 1, k) = beta[k];
                        }
                        std::vector<double> ev;
                        RMat V(m);
                        jacobi_eigh(Tmat, ev, V);
                        return std::pair<double, double>{ev[0], ev[1]};
                    };
                    auto ee = lanczos_low2(+1);
                    auto eo = lanczos_low2(-1);
                    double g_full = eo.first - ee.first;
                    double g_even = ee.second - ee.first;
                    double jw_full = 2.0 * std::tan(PI / (4.0 * N));
                    double jw_even = 8.0 * std::sin(PI / (2.0 * N));
                    out << "    {\"N\": " << N << ", \"d\": " << d
                        << ", \"gap_full\": " << fmt(g_full)
                        << ", \"jw_full\": " << fmt(jw_full)
                        << ", \"err_full\": " << fmt(std::abs(g_full - jw_full))
                        << ", \"gap_even\": " << fmt(g_even)
                        << ", \"jw_even\": " << fmt(jw_even)
                        << ", \"err_even\": " << fmt(std::abs(g_even - jw_even)) << "}"
                        << (ni + 1 < Ns.size() ? "," : "") << "\n";
                }
            }
        }
        out << "  ],\n";

        // 1b. TFIM AME temperature & anneal-time sweep (N=3,4,5) + QJMC cross-check at N=4
        out << "  \"tfim_ame\": [\n";
        {
            std::vector<std::tuple<int, double, double, int>> runs;
            for (int N : {3, 4}) {
                for (double T : {0.05, 0.2, 0.5, 1.0, 2.0}) runs.emplace_back(N, T, 12.0, 60);
            }
            for (double T : {0.1, 0.4, 1.0}) runs.emplace_back(5, T, 12.0, 48);
            double dt_err_check = 0.0;
            for (size_t ri = 0; ri < runs.size(); ++ri) {
                int N;
                double T, tf;
                int ns;
                std::tie(N, T, tf, ns) = runs[ri];
                int d = 1 << N;
                std::vector<RMat> bops;
                for (int q = 0; q < N; ++q) bops.push_back(build_pauli_z(N, q));
                DMDiagnostics dg;
                auto Hfn = [&](double s) { return tfim_H(N, s, 1.0); };
                CMat rho = evolve_ame(d, Hfn, bops, {}, tf, T, 0.02, 20.0, ns, 4, dg, true);
                global_max_trace_err = std::max(global_max_trace_err, dg.trace_err);
                global_max_herm_err = std::max(global_max_herm_err, dg.herm_err);
                global_min_dm_eig = std::min(global_min_dm_eig, dg.min_eig);
                // Ground states of -sum Z_i Z_{i+1} are |0...0> and |1...1>
                double p_gs = rho(0, 0).real() + rho(d - 1, d - 1).real();
                CMat rg = gibbs_state(Hfn(1.0), T);
                double p_gibbs = rg(0, 0).real() + rg(d - 1, d - 1).real();
                if (N == 3 && std::abs(T - 0.5) < 1e-9) {
                    DMDiagnostics dg2;
                    CMat rho2 = evolve_ame(d, Hfn, bops, {}, tf, T, 0.02, 20.0, ns * 2, 4, dg2, true);
                    double p2 = rho2(0, 0).real() + rho2(d - 1, d - 1).real();
                    dt_err_check = std::abs(p2 - p_gs);
                }
                out << "    {\"N\": " << N << ", \"T\": " << fmt(T) << ", \"tf\": " << fmt(tf)
                    << ", \"p_gs\": " << fmt(p_gs) << ", \"p_gibbs\": " << fmt(p_gibbs)
                    << ", \"trace_err\": " << fmt(dg.trace_err) << ", \"min_eig\": " << fmt(dg.min_eig) << "}"
                    << (ri + 1 < runs.size() ? "," : "") << "\n";
            }
            out << "  ],\n";
            out << "  \"tfim_ame_dt_err\": " << fmt(dt_err_check) << ",\n";
        }

        // 1c. TFIM N=4 Lindblad T1/T2 QJMC cross-check vs exact density matrix
        {
            int N = 4, d = 16;
            double tf = 8.0, g_deph = 0.04, g_flip = 0.02;
            auto Hfn = [&](double s) { return tfim_H(N, s, 1.0); };
            std::vector<std::pair<RMat, double>> xops;
            for (int q = 0; q < N; ++q) {
                xops.emplace_back(build_pauli_z(N, q), 0.5 * g_deph);
                xops.emplace_back(build_pauli_x(N, q), g_flip);
            }
            DMDiagnostics dg;
            CMat rho = evolve_ame(d, Hfn, {}, xops, tf, 0.5, 0.0, 20.0, 80, 4, dg, false);
            double p_dm = rho(0, 0).real() + rho(d - 1, d - 1).real();
            // QJMC with 2000 trajectories
            std::vector<cd> psi0(d, cd(1.0 / std::sqrt(static_cast<double>(d)), 0.0));
            std::vector<std::function<void(const std::vector<cd>&, std::vector<cd>&, double&)>> jfs;
            for (int q = 0; q < N; ++q) {
                double rz = 0.5 * g_deph, rx = g_flip;
                jfs.push_back([q, d, rz](const std::vector<cd>& in, std::vector<cd>& outv, double& n2) {
                    n2 = 0.0;
                    double srz = std::sqrt(rz);
                    for (int s = 0; s < d; ++s) {
                        double sgn = ((s >> q) & 1) ? -1.0 : 1.0;
                        outv[s] = srz * sgn * in[s];
                        n2 += std::norm(outv[s]);
                    }
                });
                jfs.push_back([q, d, rx](const std::vector<cd>& in, std::vector<cd>& outv, double& n2) {
                    n2 = 0.0;
                    double srx = std::sqrt(rx);
                    for (int s = 0; s < d; ++s) {
                        outv[s ^ (1 << q)] = srx * in[s];
                    }
                    for (int s = 0; s < d; ++s) n2 += std::norm(outv[s]);
                });
            }
            auto apply_H = [&](double s, const std::vector<cd>& v, std::vector<cd>& dv) {
                double A = 1.0 - s, B = s;
                std::fill(dv.begin(), dv.end(), cd(0.0, 0.0));
                for (int st = 0; st < d; ++st) {
                    double ez = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double si = ((st >> i) & 1) ? -1.0 : 1.0;
                        double sj = ((st >> ((i + 1) % N)) & 1) ? -1.0 : 1.0;
                        ez -= si * sj;
                        dv[st ^ (1 << i)] -= A * v[st];
                    }
                    dv[st] += B * ez * v[st];
                }
            };
            auto pops = run_qjmc_generic(d, psi0, apply_H, jfs, tf, 160, 2000, 141201ULL);
            double p_qjmc = pops[0] + pops[d - 1];
            // Also record T1/T2 pure-dephasing exact decay check on single qubit |+>
            double t_check = 2.0, T1 = 3.0, Tphi = 4.0;
            double T2_th = 1.0 / (0.5 / T1 + 1.0 / Tphi);
            double g1 = 1.0 / T1, gphi = 1.0 / Tphi;
            CMat rq(2);
            rq(0, 0) = rq(0, 1) = rq(1, 0) = rq(1, 1) = cd(0.5, 0.0);
            RMat H0(2, 0.0);
            std::vector<SparseJump> j1;
            SparseJump sj1, sjz;
            sj1.rate = g1;
            sj1.entries.emplace_back(0, 1, cd(1.0, 0.0));
            sjz.rate = 0.5 * gphi;
            sjz.entries.emplace_back(0, 0, cd(1.0, 0.0));
            sjz.entries.emplace_back(1, 1, cd(-1.0, 0.0));
            j1.push_back(sj1);
            j1.push_back(sjz);
            for (int k = 0; k < 200; ++k) rk4_step_comp(rq, H0, j1, t_check / 200.0);
            double rho01_num = std::abs(rq(0, 1));
            double rho01_ex = 0.5 * std::exp(-t_check / T2_th);
            out << "  \"qjmc_vs_dm_tfim4\": {\"p_dm\": " << fmt(p_dm)
                << ", \"p_qjmc\": " << fmt(p_qjmc)
                << ", \"abs_diff\": " << fmt(std::abs(p_dm - p_qjmc))
                << ", \"n_traj\": 2000},\n";
            out << "  \"t1_t2_single_qubit_check\": {\"t\": " << fmt(t_check)
                << ", \"T1\": " << fmt(T1) << ", \"Tphi\": " << fmt(Tphi)
                << ", \"T2_theory\": " << fmt(T2_th)
                << ", \"rho01_num\": " << fmt(rho01_num)
                << ", \"rho01_exact\": " << fmt(rho01_ex)
                << ", \"abs_err\": " << fmt(std::abs(rho01_num - rho01_ex)) << "},\n";
        }

        // 1d. Exact 2^N Ising analog-noise Slepian benchmark (FM chains + random +-1 graphs)
        out << "  \"analog_slepian_checks\": [\n";
        {
            struct Inst {
                std::string name;
                int N;
                std::vector<double> h;
                std::vector<std::tuple<int, int, double>> edges;
            };
            std::vector<Inst> insts;
            for (int N : {6, 8, 10}) {
                Inst I;
                I.name = "fm_chain_N" + std::to_string(N);
                I.N = N;
                I.h.assign(N, 0.0);
                // Break Z2 symmetry with weak h_0 = -0.5 so unique GS = all +1
                I.h[0] = -0.5;
                for (int i = 0; i < N; ++i) I.edges.emplace_back(i, (i + 1) % N, -1.0);
                insts.push_back(I);
            }
            // Random +-1 spin graphs (periodic 2D-like 3-regular / 4-regular small graphs)
            RNG grng(141277ULL);
            for (int N : {8, 10}) {
                Inst I;
                I.name = "rand_pm1_N" + std::to_string(N);
                I.N = N;
                I.h.resize(N);
                for (int i = 0; i < N; ++i) I.h[i] = (grng.uniform() < 0.5 ? -0.5 : 0.5);
                for (int i = 0; i < N; ++i) {
                    I.edges.emplace_back(i, (i + 1) % N, (grng.uniform() < 0.5 ? -1.0 : 1.0));
                    if (i < N / 2) I.edges.emplace_back(i, i + N / 2, (grng.uniform() < 0.5 ? -1.0 : 1.0));
                }
                insts.push_back(I);
            }
            std::vector<double> sigmas = {0.1, 0.25, 0.45};
            std::vector<std::string> rows;
            for (const auto& I : insts) {
                int d = 1 << I.N;
                std::vector<double> E0(d);
                double emin = 1e30;
                int gs = 0;
                for (int st = 0; st < d; ++st) {
                    E0[st] = ising_energy(I.N, st, I.h, I.edges);
                    if (E0[st] < emin - 1e-12) {
                        emin = E0[st];
                        gs = st;
                    }
                }
                // Precompute W+D for every excited state
                std::vector<std::pair<double, int>> es_list;
                es_list.reserve(d);
                for (int st = 0; st < d; ++st) {
                    if (st == gs) continue;
                    double de = E0[st] - emin;
                    int D = 0, W = 0;
                    for (int i = 0; i < I.N; ++i) {
                        if (((st ^ gs) >> i) & 1) ++D;
                    }
                    for (const auto& ed : I.edges) {
                        int u, v;
                        double J;
                        std::tie(u, v, J) = ed;
                        int su = ((st >> u) & 1) ^ ((st >> v) & 1);
                        int gu = ((gs >> u) & 1) ^ ((gs >> v) & 1);
                        if (su != gu) ++W;
                    }
                    es_list.emplace_back(de, W + D);
                }
                int n_mc = 4000;
                for (double sig : sigmas) {
                    // AMH19 Eq. (6) independent product lower bound
                    double log_p_ind = 0.0;
                    for (const auto& ep : es_list) {
                        double z = ep.first / (2.0 * sig * std::sqrt(static_cast<double>(ep.second)));
                        double pz = tail_prob(z);
                        log_p_ind += std::log(std::max(1.0 - pz, 1e-300));
                    }
                    double p_ind = std::exp(log_p_ind);
                    // Exact correlated Gaussian MC over all 2^N states
                    RNG mrng(141299ULL + I.N * 100 + static_cast<uint64_t>(sig * 1000));
                    int survived = 0;
                    std::vector<double> dh(I.N);
                    std::vector<double> dJ(I.edges.size());
                    for (int mc = 0; mc < n_mc; ++mc) {
                        for (int i = 0; i < I.N; ++i) dh[i] = sig * mrng.normal();
                        for (size_t e = 0; e < I.edges.size(); ++e) dJ[e] = sig * mrng.normal();
                        double eg = E0[gs];
                        for (int i = 0; i < I.N; ++i) eg += dh[i] * (((gs >> i) & 1) ? -1.0 : 1.0);
                        for (size_t e = 0; e < I.edges.size(); ++e) {
                            int u, v;
                            double J;
                            std::tie(u, v, J) = I.edges[e];
                            double sgn = ((((gs >> u) ^ (gs >> v)) & 1) ? -1.0 : 1.0);
                            eg += dJ[e] * sgn;
                        }
                        bool ok = true;
                        for (int st = 0; st < d; ++st) {
                            if (st == gs) continue;
                            double es = E0[st];
                            for (int i = 0; i < I.N; ++i) es += dh[i] * (((st >> i) & 1) ? -1.0 : 1.0);
                            for (size_t e = 0; e < I.edges.size(); ++e) {
                                int u, v;
                                double J;
                                std::tie(u, v, J) = I.edges[e];
                                double sgn = ((((st >> u) ^ (st >> v)) & 1) ? -1.0 : 1.0);
                                es += dJ[e] * sgn;
                            }
                            if (es < eg) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) ++survived;
                    }
                    double p_exact = static_cast<double>(survived) / n_mc;
                    double se = std::sqrt(p_exact * (1.0 - p_exact) / n_mc);
                    std::ostringstream rs;
                    rs << "    {\"instance\": \"" << I.name << "\", \"N\": " << I.N
                       << ", \"sigma\": " << fmt(sig)
                       << ", \"p_exact_mc\": " << fmt(p_exact)
                       << ", \"mc_se\": " << fmt(se)
                       << ", \"p_ind_bound\": " << fmt(p_ind)
                       << ", \"gap_delta\": " << fmt(p_exact - p_ind)
                       << ", \"n_mc\": " << n_mc << "}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        // =================================================================
        // 2. Ferromagnetic p-spin model (p=2,3,4): gap scaling + AME + disorder
        // =================================================================
        out << "  \"pspin_gaps\": [\n";
        {
            std::vector<std::string> rows;
            for (int p : {2, 3, 4}) {
                std::vector<int> Ns = (p == 2) ? std::vector<int>{6, 10, 14, 20, 28, 36}
                                               : std::vector<int>{6, 8, 10, 12, 16, 20, 24};
                for (int N : Ns) {
                    // For even p, project onto Z2-even subspace (k paired with N-k) to track
                    // the true quantum-critical excited-state gap rather than the s->1 cat splitting.
                    auto Hfn = [&](double s) -> RMat {
                        RMat H = pspin_sym_H(N, p, s);
                        if (p % 2 != 0) return H;
                        int half = N / 2;
                        int de = half + 1;
                        RMat He(de, 0.0);
                        for (int a = 0; a < de; ++a) {
                            He(a, a) = H(a, a);
                            if (a < half) {
                                double fac = (a + 1 == half && N % 2 == 0) ? std::sqrt(2.0) : 1.0;
                                He(a, a + 1) = He(a + 1, a) = fac * H(a, a + 1);
                            }
                        }
                        if (N % 2 == 0) He(half, half) = H(half, half);
                        return He;
                    };
                    auto sg = find_min_gap(Hfn, 181);
                    std::ostringstream rs;
                    rs << "    {\"p\": " << p << ", \"N\": " << N
                       << ", \"s_star\": " << fmt(sg.first)
                       << ", \"gap_min\": " << fmt(sg.second) << "}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        out << "  \"pspin_ame\": [\n";
        {
            std::vector<std::string> rows;
            for (int p : {2, 3}) {
                for (int N : {6, 10, 14}) {
                    int d = N + 1;
                    RMat Sz(d, 0.0), Sx(d, 0.0);
                    double norm = std::sqrt(0.5 * N);
                    for (int k = 0; k <= N; ++k) Sz(k, k) = (0.5 * N - k) / norm;
                    for (int k = 0; k < N; ++k) {
                        double v = 0.5 * std::sqrt(static_cast<double>((N - k) * (k + 1))) / norm;
                        Sx(k, k + 1) = Sx(k + 1, k) = v;
                    }
                    std::vector<RMat> bops = {Sz};
                    auto Hfn = [&](double s) { return pspin_sym_H(N, p, s); };
                    for (double T : {0.05, 0.2, 0.6}) {
                        double tf = 16.0;
                        DMDiagnostics dg;
                        CMat rho = evolve_ame(d, Hfn, bops, {}, tf, T, 0.02, 20.0, 60, 4, dg, true);
                        global_max_trace_err = std::max(global_max_trace_err, dg.trace_err);
                        global_max_herm_err = std::max(global_max_herm_err, dg.herm_err);
                        global_min_dm_eig = std::min(global_min_dm_eig, dg.min_eig);
                        // For even p, GS is degenerate |k=0> and |k=N>; for odd p, GS is |k=0>
                        double p_gs = (p % 2 == 0) ? (rho(0, 0).real() + rho(N, N).real()) : rho(0, 0).real();
                        CMat rg = gibbs_state(Hfn(1.0), T);
                        double p_gibbs = (p % 2 == 0) ? (rg(0, 0).real() + rg(N, N).real()) : rg(0, 0).real();
                        std::ostringstream rs;
                        rs << "    {\"p\": " << p << ", \"N\": " << N << ", \"T\": " << fmt(T)
                           << ", \"tf\": " << fmt(tf) << ", \"p_gs\": " << fmt(p_gs)
                           << ", \"p_gibbs\": " << fmt(p_gibbs) << "}";
                        rows.push_back(rs.str());
                    }
                }
            }
            // Anneal-time sweep on p=3, N=10 showing coherent vs T2 window collapse
            {
                int N = 10, p = 3, d = 11;
                auto Hfn = [&](double s) { return pspin_sym_H(N, p, s); };
                RMat Sz(d, 0.0);
                double norm = std::sqrt(0.5 * N);
                for (int k = 0; k <= N; ++k) Sz(k, k) = (0.5 * N - k) / norm;
                for (double tf : {2.0, 6.0, 16.0, 40.0, 90.0}) {
                    DMDiagnostics dg1, dg2;
                    CMat r_unit = evolve_ame(d, Hfn, {}, {}, tf, 0.1, 0.0, 20.0, 80, 4, dg1, false);
                    CMat r_deph = evolve_ame(d, Hfn, {}, {{Sz, 0.03}}, tf, 0.1, 0.0, 20.0, 80, 4, dg2, false);
                    std::ostringstream rs;
                    rs << "    {\"p\": 3, \"N\": 10, \"T\": 0, \"tf\": " << fmt(tf)
                       << ", \"p_gs_unitary\": " << fmt(r_unit(0, 0).real())
                       << ", \"p_gs_dephasing\": " << fmt(r_deph(0, 0).real())
                       << ", \"mode\": \"window_sweep\"}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        // 2c. Full 2^N symmetry-breaking disorder check on p=3 spin model (N=4,6)
        out << "  \"pspin_sym_breaking\": [\n";
        {
            RNG srng(141233ULL);
            std::vector<std::string> rows;
            for (int N : {4, 6}) {
                int d = 1 << N;
                int npairs = N * (N - 1) / 2;
                // Build normalized Dicke projector P_sym onto spin-N/2 sector
                RMat Psym(d, 0.0);
                std::vector<std::vector<double>> dicke(N + 1, std::vector<double>(d, 0.0));
                std::vector<int> cnt(N + 1, 0);
                for (int st = 0; st < d; ++st) ++cnt[__builtin_popcount(st)];
                for (int st = 0; st < d; ++st) {
                    int hw = __builtin_popcount(st);
                    dicke[hw][st] = 1.0 / std::sqrt(static_cast<double>(cnt[hw]));
                }
                for (int hw = 0; hw <= N; ++hw)
                    for (int i = 0; i < d; ++i)
                        for (int j = 0; j < d; ++j)
                            Psym(i, j) += dicke[hw][i] * dicke[hw][j];

                for (double sig : {0.0, 0.05, 0.15, 0.30}) {
                    std::vector<double> dh(N), dJ(npairs);
                    for (int i = 0; i < N; ++i) dh[i] = sig * srng.normal();
                    for (int i = 0; i < npairs; ++i) dJ[i] = sig * srng.normal();
                    RMat H = pspin_full_H(N, 3, 0.5, dh, dJ);
                    std::vector<double> ev;
                    RMat V(d);
                    jacobi_eigh(H, ev, V);
                    double sym_wt = 0.0;
                    for (int i = 0; i < d; ++i) {
                        double acc = 0.0;
                        for (int j = 0; j < d; ++j) acc += Psym(i, j) * V(j, 0);
                        sym_wt += V(i, 0) * acc;
                    }
                    std::ostringstream rs;
                    rs << "    {\"N\": " << N << ", \"sigma\": " << fmt(sig)
                       << ", \"gap_s05\": " << fmt(ev[1] - ev[0])
                       << ", \"gs_sym_weight\": " << fmt(sym_wt) << "}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        // =================================================================
        // 3. Glued-trees graph (CFG02): full vs column-symmetric + dephasing + leakage
        // =================================================================
        out << "  \"glued_trees_spectra\": [\n";
        {
            std::vector<std::string> rows;
            for (int n : {2, 3, 4}) {
                GluedTree G = build_glued_tree(n);
                RMat Hf = glued_tree_H(G, 0.5);
                RMat Hc = glued_tree_col_H(n, 0.5);
                std::vector<double> ef, ec;
                RMat Vf(G.V), Vc(Hc.n);
                double jf = jacobi_eigh(Hf, ef, Vf);
                double jc = jacobi_eigh(Hc, ec, Vc);
                global_max_jacobi_res = std::max(global_max_jacobi_res, std::max(jf, jc));
                double e0_err = std::abs(ef[0] - ec[0]);
                // Find minimum gap of column-symmetric chain
                auto sg = find_min_gap([&](double s) { return glued_tree_col_H(n, s); }, 201);
                std::ostringstream rs;
                rs << "    {\"n\": " << n << ", \"V_full\": " << G.V
                   << ", \"V_formula\": " << (3 * (1 << n) - 2)
                   << ", \"cols\": " << (2 * n + 1)
                   << ", \"e0_s05_diff\": " << fmt(e0_err)
                   << ", \"col_gap_min\": " << fmt(sg.second)
                   << ", \"s_star\": " << fmt(sg.first) << "}";
                rows.push_back(rs.str());
            }
            // Larger column-symmetric scaling n=6,8,10,12,14
            for (int n : {6, 8, 10, 12, 14}) {
                auto sg = find_min_gap([&](double s) { return glued_tree_col_H(n, s); }, 201);
                std::ostringstream rs;
                rs << "    {\"n\": " << n << ", \"V_full\": " << (3 * (1 << n) - 2)
                   << ", \"cols\": " << (2 * n + 1)
                   << ", \"col_gap_min\": " << fmt(sg.second)
                   << ", \"s_star\": " << fmt(sg.first) << "}";
                rows.push_back(rs.str());
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        out << "  \"glued_trees_dynamics\": [\n";
        {
            std::vector<std::string> rows;
            RNG lrng(141255ULL);
            for (int n : {2, 3}) {
                GluedTree G = build_glued_tree(n);
                int V = G.V;
                // Column-symmetric projector
                std::vector<std::vector<double>> cvec(2 * n + 1, std::vector<double>(V, 0.0));
                std::vector<int> csz(2 * n + 1, 0);
                for (int u = 0; u < V; ++u) ++csz[G.col_of[u]];
                for (int u = 0; u < V; ++u) cvec[G.col_of[u]][u] = 1.0 / std::sqrt(static_cast<double>(csz[G.col_of[u]]));
                auto sym_weight = [&](const CMat& rho) {
                    double acc = 0.0;
                    for (int c = 0; c <= 2 * n; ++c) acc += vec_expect_rho(cvec[c], rho);
                    return acc;
                };
                std::vector<std::pair<double, double>> settings = {
                    {0.0, 0.0}, {0.1, 0.0}, {0.4, 0.0}, {0.0, 0.15}, {0.1, 0.15}
                };
                for (const auto& stg : settings) {
                    double gphi = stg.first, sigJ = stg.second;
                    std::vector<double> dJ(G.edges.size(), 0.0);
                    if (sigJ > 0.0) {
                        for (size_t e = 0; e < G.edges.size(); ++e) dJ[e] = sigJ * lrng.normal();
                    }
                    double tf = 18.0;
                    int steps = 180;
                    double dt = tf / steps;
                    CMat rho(V);
                    rho(G.left_root, G.left_root) = cd(1.0, 0.0);
                    // Vertex dephasing is exact diagonal damping: drho(u,v) = -gphi * rho(u,v) for u!=v
                    std::vector<SparseJump> empty;
                    for (int k = 0; k < steps; ++k) {
                        double sm = (k + 0.5) / steps;
                        RMat Hm = glued_tree_H(G, sm, dJ);
                        auto rhs = [&](const CMat& r, CMat& dr) {
                            for (int i = 0; i < V; ++i)
                                for (int j = 0; j < V; ++j) {
                                    double ar = 0.0, ai = 0.0;
                                    for (int m = 0; m < V; ++m) {
                                        ar += Hm(i, m) * r(m, j).real() - r(i, m).real() * Hm(m, j);
                                        ai += Hm(i, m) * r(m, j).imag() - r(i, m).imag() * Hm(m, j);
                                    }
                                    dr(i, j) = cd(ai, -ar);
                                    if (i != j && gphi > 0.0) dr(i, j) -= gphi * r(i, j);
                                }
                        };
                        CMat k1(V), k2(V), k3(V), k4(V), tmp(V);
                        rhs(rho, k1);
                        for (int i = 0; i < V * V; ++i) tmp.d[i] = rho.d[i] + 0.5 * dt * k1.d[i];
                        rhs(tmp, k2);
                        for (int i = 0; i < V * V; ++i) tmp.d[i] = rho.d[i] + 0.5 * dt * k2.d[i];
                        rhs(tmp, k3);
                        for (int i = 0; i < V * V; ++i) tmp.d[i] = rho.d[i] + dt * k3.d[i];
                        rhs(tmp, k4);
                        for (int i = 0; i < V * V; ++i)
                            rho.d[i] += (dt / 6.0) * (k1.d[i] + 2.0 * k2.d[i] + 2.0 * k3.d[i] + k4.d[i]);
                    }
                    double tr_e = std::abs(mat_trace_real(rho) - 1.0);
                    double hm_e = mat_herm_err(rho);
                    global_max_trace_err = std::max(global_max_trace_err, tr_e);
                    global_max_herm_err = std::max(global_max_herm_err, hm_e);
                    double p_right = rho(G.right_root, G.right_root).real();
                    double w_sym = sym_weight(rho);
                    std::ostringstream rs;
                    rs << "    {\"n\": " << n << ", \"V\": " << V
                       << ", \"gamma_phi\": " << fmt(gphi) << ", \"sigma_J\": " << fmt(sigJ)
                       << ", \"tf\": " << fmt(tf) << ", \"p_right\": " << fmt(p_right)
                       << ", \"sym_subspace_weight\": " << fmt(w_sym) << "}";
                    rows.push_back(rs.str());
                }
            }
            // n=4 (V=46) full-graph QJMC with dephasing & disorder
            {
                GluedTree G = build_glued_tree(4);
                int V = G.V;
                RNG qr(141266ULL);
                std::vector<double> dJ(G.edges.size(), 0.0);
                for (size_t e = 0; e < G.edges.size(); ++e) dJ[e] = 0.15 * qr.normal();
                for (int mode = 0; mode < 2; ++mode) {
                    double gphi = (mode == 0) ? 0.0 : 0.2;
                    std::vector<double> dJu = (mode == 0) ? std::vector<double>() : dJ;
                    std::vector<cd> psi0(V, cd(0.0, 0.0));
                    psi0[G.left_root] = cd(1.0, 0.0);
                    auto apply_H = [&](double s, const std::vector<cd>& v, std::vector<cd>& dv) {
                        std::fill(dv.begin(), dv.end(), cd(0.0, 0.0));
                        dv[G.left_root] -= (1.0 - s) * v[G.left_root];
                        dv[G.right_root] -= s * v[G.right_root];
                        double ww = 4.0 * s * (1.0 - s) / std::sqrt(2.0);
                        for (size_t e = 0; e < G.edges.size(); ++e) {
                            int u = G.edges[e].first, w = G.edges[e].second;
                            double Juv = ww * (1.0 + (dJu.empty() ? 0.0 : dJu[e]));
                            dv[u] -= Juv * v[w];
                            dv[w] -= Juv * v[u];
                        }
                    };
                    std::vector<std::function<void(const std::vector<cd>&, std::vector<cd>&, double&)>> jfs;
                    if (gphi > 0.0) {
                        for (int u = 0; u < V; ++u) {
                            jfs.push_back([u, V, gphi](const std::vector<cd>& in, std::vector<cd>& outv, double& n2) {
                                std::fill(outv.begin(), outv.end(), cd(0.0, 0.0));
                                outv[u] = std::sqrt(gphi) * in[u];
                                n2 = std::norm(outv[u]);
                            });
                        }
                    }
                    auto pops = run_qjmc_generic(V, psi0, apply_H, jfs, 22.0, 220, (mode == 0 ? 1 : 600), 141288ULL + mode);
                    std::ostringstream rs;
                    rs << "    {\"n\": 4, \"V\": " << V
                       << ", \"gamma_phi\": " << fmt(gphi)
                       << ", \"sigma_J\": " << fmt(mode == 0 ? 0.0 : 0.15)
                       << ", \"tf\": 22, \"p_right\": " << fmt(pops[G.right_root])
                       << ", \"mode\": \"" << (mode == 0 ? "unitary" : "qjmc_600") << "\"}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        // =================================================================
        // 4. QAC & stabilizer-penalty codes: optimal E_p* + Marvian-Lidar + 2-logical QJMC
        // =================================================================
        out << "  \"qac_penalty_sweep\": [\n";
        {
            // Fixed hardware dynamic range J_max = 4.0, logical coupling alpha_L = J_max / max(E_p, 0.25)
            // Wait: use exact alpha_L = J_max / E_p for E_p >= 0.25 (so penalty <= J_max = 4.0, h_L scales down!)
            double Jmax = 4.0, T = 0.55, h0 = -0.35, sigJ = 0.06, tf = 16.0;
            std::vector<double> Eps = {0.25, 0.5, 1.0, 2.0, 4.0};
            std::vector<std::string> rows;
            RNG arng(141244ULL);

            // (a) [[3,1,3]] repetition code (d=8): H_P = -E_p (Z0 Z1 + Z1 Z2), H_L = alpha_L * h0 * (Z0+Z1+Z2)
            for (double Ep : Eps) {
                int N = 3, d = 8;
                double alpha = Jmax / (1.0 + Ep);
                double p_gs_avg = 0.0, p_code_avg = 0.0, p_maj_avg = 0.0;
                int n_dis = 5;
                std::vector<RMat> bops;
                for (int q = 0; q < N; ++q) {
                    bops.push_back(build_pauli_z(N, q));
                    bops.push_back(build_pauli_x(N, q));
                }
                for (int dr = 0; dr < n_dis; ++dr) {
                    std::vector<double> dh(N);
                    for (int q = 0; q < N; ++q) dh[q] = sigJ * Jmax * arng.normal();
                    auto Hfn = [&](double s) {
                        RMat H(d, 0.0);
                        double A = 1.0 - s, B = s;
                        for (int st = 0; st < d; ++st) {
                            double z[3];
                            for (int q = 0; q < 3; ++q) z[q] = ((st >> q) & 1) ? -1.0 : 1.0;
                            double ez = -Ep * (z[0] * z[1] + z[1] * z[2]) + (alpha * h0) * (z[0] + z[1] + z[2])
                                      + dh[0] * z[0] + dh[1] * z[1] + dh[2] * z[2];
                            H(st, st) = B * ez;
                            for (int q = 0; q < 3; ++q) H(st ^ (1 << q), st) -= A;
                        }
                        return H;
                    };
                    DMDiagnostics dg;
                    CMat rho = evolve_ame(d, Hfn, bops, {}, tf, T, 0.03, 25.0, 50, 4, dg, true);
                    global_max_trace_err = std::max(global_max_trace_err, dg.trace_err);
                    global_max_herm_err = std::max(global_max_herm_err, dg.herm_err);
                    global_min_dm_eig = std::min(global_min_dm_eig, dg.min_eig);
                    p_gs_avg += rho(0, 0).real();
                    p_code_avg += rho(0, 0).real() + rho(7, 7).real();
                    for (int st = 0; st < 8; ++st) {
                        if (__builtin_popcount(st) <= 1) p_maj_avg += rho(st, st).real();
                    }
                }
                std::ostringstream rs;
                rs << "    {\"code\": \"rep_313\", \"Ep\": " << fmt(Ep)
                   << ", \"alpha_L\": " << fmt(alpha)
                   << ", \"p_raw_gs\": " << fmt(p_gs_avg / n_dis)
                   << ", \"p_code\": " << fmt(p_code_avg / n_dis)
                   << ", \"p_decoded_gs\": " << fmt(p_maj_avg / n_dis) << "}";
                rows.push_back(rs.str());
            }

            // (b) [[4,1]] PAL-QAC (d=16, 3 data + 1 ancilla): H_P = -E_p sum_{i=0}^2 Z_i Z_3
            // Compare pure thermal Gibbs (exact AME fixed point limit!) and dynamic AME
            for (double Ep : Eps) {
                int N = 4, d = 16;
                double alpha = Jmax / (1.0 + Ep);
                double p_gs_avg = 0.0, p_code_avg = 0.0, p_maj_avg = 0.0;
                double p_gibbs_maj = 0.0, p_gibbs_code = 0.0;
                int n_dis = 4;
                std::vector<RMat> bops;
                for (int q = 0; q < N; ++q) {
                    bops.push_back(build_pauli_z(N, q));
                    bops.push_back(build_pauli_x(N, q));
                }
                for (int dr = 0; dr < n_dis; ++dr) {
                    std::vector<double> dh(N);
                    for (int q = 0; q < N; ++q) dh[q] = sigJ * Jmax * arng.normal();
                    auto Hfn = [&](double s) {
                        RMat H(d, 0.0);
                        double A = 1.0 - s, B = s;
                        for (int st = 0; st < d; ++st) {
                            double z[4];
                            for (int q = 0; q < 4; ++q) z[q] = ((st >> q) & 1) ? -1.0 : 1.0;
                            double ez = -Ep * (z[0] * z[3] + z[1] * z[3] + z[2] * z[3])
                                      + alpha * h0 * (z[0] + z[1] + z[2]);
                            for (int q = 0; q < 4; ++q) ez += dh[q] * z[q];
                            H(st, st) = B * ez;
                            for (int q = 0; q < 4; ++q) H(st ^ (1 << q), st) -= A;
                        }
                        return H;
                    };
                    DMDiagnostics dg;
                    CMat rho = evolve_ame(d, Hfn, bops, {}, tf, T, 0.03, 25.0, 40, 4, dg, true);
                    global_max_trace_err = std::max(global_max_trace_err, dg.trace_err);
                    global_max_herm_err = std::max(global_max_herm_err, dg.herm_err);
                    global_min_dm_eig = std::min(global_min_dm_eig, dg.min_eig);
                    p_gs_avg += rho(0, 0).real();
                    p_code_avg += rho(0, 0).real() + rho(15, 15).real();
                    for (int st = 0; st < 16; ++st) {
                        if (__builtin_popcount(st & 7) <= 1) p_maj_avg += rho(st, st).real();
                    }
                    CMat rg = gibbs_state(Hfn(1.0), T);
                    p_gibbs_code += rg(0, 0).real() + rg(15, 15).real();
                    for (int st = 0; st < 16; ++st) {
                        if (__builtin_popcount(st & 7) <= 1) p_gibbs_maj += rg(st, st).real();
                    }
                }
                std::ostringstream rs;
                rs << "    {\"code\": \"pal_qac_41\", \"Ep\": " << fmt(Ep)
                   << ", \"alpha_L\": " << fmt(alpha)
                   << ", \"p_raw_gs\": " << fmt(p_gs_avg / n_dis)
                   << ", \"p_code\": " << fmt(p_code_avg / n_dis)
                   << ", \"p_decoded_gs\": " << fmt(p_maj_avg / n_dis)
                   << ", \"p_gibbs_code\": " << fmt(p_gibbs_code / n_dis)
                   << ", \"p_gibbs_decoded\": " << fmt(p_gibbs_maj / n_dis) << "}";
                rows.push_back(rs.str());
            }

            // (c) [[5,1,3]] perfect stabilizer code (d=32): static Gibbs + dynamic Lindblad T1/T2 + analog Z noise
            // Exact logical states |0_L>, |1_L>; H_P = -E_p sum_{k=1}^4 S_k; H_L = alpha_L * h0 * Zbar
            {
                auto stabs = build_513_stabilizers();
                RMat Zbar = pauli_string_real(5, "ZZZZZ");
                RMat Xbar = pauli_string_real(5, "XXXXX");
                RMat HP_unit(32, 0.0);
                for (const auto& S : stabs)
                    for (int i = 0; i < 32 * 32; ++i) HP_unit.d[i] -= S.d[i];
                auto v0L = build_513_logical_vec(0);
                auto v1L = build_513_logical_vec(1);
                // Code-space projector from 4 stabilizers:
                RMat Pcode(32, 0.0);
                for (int i = 0; i < 32; ++i) Pcode(i, i) = 1.0;
                auto mul32 = [](const RMat& A, const RMat& B) {
                    RMat C(32, 0.0);
                    for (int i = 0; i < 32; ++i)
                        for (int k = 0; k < 32; ++k) {
                            double a = A(i, k);
                            if (a == 0.0) continue;
                            for (int j = 0; j < 32; ++j) C(i, j) += a * B(k, j);
                        }
                    return C;
                };
                for (const auto& S : stabs) {
                    RMat Pr(32, 0.0);
                    for (int i = 0; i < 32; ++i) Pr(i, i) = 0.5;
                    for (int i = 0; i < 32 * 32; ++i) Pr.d[i] += 0.5 * S.d[i];
                    Pcode = mul32(Pr, Pcode);
                }
                for (double Ep : {0.25, 0.5, 1.0, 2.0, 4.0}) {
                    double alpha = Jmax / (1.0 + Ep);
                    // Build final Hamiltonian with fixed analog disorder draw
                    std::vector<double> dh(5);
                    for (int q = 0; q < 5; ++q) dh[q] = sigJ * Jmax * arng.normal();
                    RMat H_err(32, 0.0);
                    for (int q = 0; q < 5; ++q) {
                        RMat Zq = build_pauli_z(5, q);
                        for (int i = 0; i < 32 * 32; ++i) H_err.d[i] += dh[q] * Zq.d[i];
                    }
                    RMat Hf(32, 0.0);
                    for (int i = 0; i < 32 * 32; ++i)
                        Hf.d[i] = Ep * HP_unit.d[i] + alpha * h0 * Zbar.d[i] + H_err.d[i];
                    CMat rg = gibbs_state(Hf, T);
                    // p_code = Tr(Pcode * rg), p_0L = <0_L| rg |0_L>
                    double p_code = 0.0;
                    for (int i = 0; i < 32; ++i)
                        for (int j = 0; j < 32; ++j)
                            p_code += Pcode(i, j) * rg(j, i).real();
                    double p_0L = vec_expect_rho(v0L, rg);
                    double p_1L = vec_expect_rho(v1L, rg);
                    std::ostringstream rs;
                    rs << "    {\"code\": \"stab_513_gibbs\", \"Ep\": " << fmt(Ep)
                       << ", \"alpha_L\": " << fmt(alpha)
                       << ", \"p_code\": " << fmt(p_code)
                       << ", \"p_0L\": " << fmt(p_0L)
                       << ", \"p_1L\": " << fmt(p_1L) << "}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        // 4d. Marvian-Lidar 2-local commuting logical splitting check
        out << "  \"marvian_lidar_checks\": [\n";
        {
            std::vector<std::string> rows;
            double eps_p = 0.05;
            for (double Ep : {1.0, 10.0, 100.0}) {
                // [[3,1,3]] repetition: -Ep (Z0 Z1 + Z1 Z2) + eps_p * Z0 (vs eps_p * X0)
                RMat Hz(8, 0.0), Hx(8, 0.0);
                for (int st = 0; st < 8; ++st) {
                    double z0 = ((st >> 0) & 1) ? -1.0 : 1.0;
                    double z1 = ((st >> 1) & 1) ? -1.0 : 1.0;
                    double z2 = ((st >> 2) & 1) ? -1.0 : 1.0;
                    double ep = -Ep * (z0 * z1 + z1 * z2);
                    Hz(st, st) = ep + eps_p * z0;
                    Hx(st, st) = ep;
                    Hx(st ^ 1, st) += eps_p;
                }
                std::vector<double> ez, ex;
                RMat Vz(8), Vx(8);
                jacobi_eigh(Hz, ez, Vz);
                jacobi_eigh(Hx, ex, Vx);
                std::ostringstream rs;
                rs << "    {\"code\": \"rep_313\", \"Ep\": " << fmt(Ep)
                   << ", \"eps\": " << fmt(eps_p)
                   << ", \"Z0_splitting\": " << fmt(ez[1] - ez[0])
                   << ", \"X0_splitting\": " << fmt(ex[1] - ex[0]) << "}";
                rows.push_back(rs.str());
            }
            for (double Ep : {1.0, 10.0, 100.0}) {
                // [[4,1]] PAL-QAC: -Ep (Z0 Z3 + Z1 Z3 + Z2 Z3) + eps_p * Z0 (vs eps_p * X0)
                RMat Hz(16, 0.0), Hx(16, 0.0);
                for (int st = 0; st < 16; ++st) {
                    double z0 = ((st >> 0) & 1) ? -1.0 : 1.0;
                    double z1 = ((st >> 1) & 1) ? -1.0 : 1.0;
                    double z2 = ((st >> 2) & 1) ? -1.0 : 1.0;
                    double z3 = ((st >> 3) & 1) ? -1.0 : 1.0;
                    double ep = -Ep * (z0 * z3 + z1 * z3 + z2 * z3);
                    Hz(st, st) = ep + eps_p * z0;
                    Hx(st, st) = ep;
                    Hx(st ^ 1, st) += eps_p;
                }
                std::vector<double> ez, ex;
                RMat Vz(16), Vx(16);
                jacobi_eigh(Hz, ez, Vz);
                jacobi_eigh(Hx, ex, Vx);
                std::ostringstream rs;
                rs << "    {\"code\": \"pal_qac_41\", \"Ep\": " << fmt(Ep)
                   << ", \"eps\": " << fmt(eps_p)
                   << ", \"Z0_splitting\": " << fmt(ez[1] - ez[0])
                   << ", \"X0_splitting\": " << fmt(ex[1] - ex[0]) << "}";
                rows.push_back(rs.str());
            }
            // Contrast with [[5,1,3]] distance-3 code (4-local stabilizers): single-site Z0 AND X0 split by O(eps^3/Ep^2)
            {
                auto stabs = build_513_stabilizers();
                RMat HP(32, 0.0), Z0 = build_pauli_z(5, 0), X0 = build_pauli_x(5, 0);
                for (const auto& S : stabs)
                    for (int i = 0; i < 32 * 32; ++i) HP.d[i] -= S.d[i];
                for (double Ep : {2.0, 10.0}) {
                    RMat Hz(32, 0.0), Hx(32, 0.0);
                    for (int i = 0; i < 32 * 32; ++i) {
                        Hz.d[i] = Ep * HP.d[i] + eps_p * Z0.d[i];
                        Hx.d[i] = Ep * HP.d[i] + eps_p * X0.d[i];
                    }
                    std::vector<double> ez, ex;
                    RMat Vz(32), Vx(32);
                    jacobi_eigh(Hz, ez, Vz);
                    jacobi_eigh(Hx, ex, Vx);
                    std::ostringstream rs;
                    rs << "    {\"code\": \"stab_513\", \"Ep\": " << fmt(Ep)
                       << ", \"eps\": " << fmt(eps_p)
                       << ", \"Z0_splitting\": " << fmt(ez[1] - ez[0])
                       << ", \"X0_splitting\": " << fmt(ex[1] - ex[0]) << "}";
                    rows.push_back(rs.str());
                }
            }
            for (size_t i = 0; i < rows.size(); ++i)
                out << rows[i] << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ],\n";

        // 4e. 2-logical-qubit [[4,1]] PAL-QAC (8 physical qubits, d=256) vs unencoded 2-qubit (d=4)
        // Strictly comparable local Glauber-thermal bit-flip Lindblad noise model:
        //   L_q(s) = sum_st sqrt(r_{q,st}(s)) |st ^ (1<<q)><st|,
        //   r_{q,st}(s) = g0 / (1 + exp(s * (E_diag[st^(1<<q)] - E_diag[st]) / T)) for s > 0.05,
        // with full state-dependent non-Hermitian effective Hamiltonian
        //   H_eff(s) = H(s) - (i/2) sum_q L_q^dag(s) L_q(s)
        // and adaptive RK4 substepping controlling both RK4 stability and jump probability.
        {
            auto glauber_rate = [](double dE, double T, double g0) {
                double arg = std::max(-50.0, std::min(50.0, dE / T));
                return g0 / (1.0 + std::exp(arg));
            };

            struct GlauberQJMCRet {
                std::vector<double> avg_pop;
                double mean_final_norm2 = 0.0;
                double mean_jumps = 0.0;
                double max_dp_tot = 0.0;
                double max_rk4_param = 0.0;
            };

            auto run_glauber_qjmc = [&](int N, const std::vector<double>& E_diag, double tf, double T, double g0,
                                        int n_slices, int n_traj, uint64_t seed, bool do_renorm) -> GlauberQJMCRet {
                int d = 1 << N;
                double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
                std::vector<std::vector<cd>> psis(n_traj, std::vector<cd>(d, cd(inv_sqrt_d, 0.0)));
                std::vector<cd> k1(d), k2(d), k3(d), k4(d), tmp(d), jtmp(d);
                std::vector<std::vector<double>> rq(N, std::vector<double>(d, 0.0));
                std::vector<std::vector<double>> sqrt_rq(N, std::vector<double>(d, 0.0));
                std::vector<double> R_tot(d, 0.0);
                std::vector<double> dp_q(N, 0.0);
                RNG rng(seed);
                double dt_slice = tf / static_cast<double>(n_slices);
                double max_dp_tot = 0.0, max_rk4_param = 0.0;
                long long total_jumps = 0;

                double E_abs_max = 0.0;
                for (int st = 0; st < d; ++st) E_abs_max = std::max(E_abs_max, std::abs(E_diag[st]));

                for (int sl = 0; sl < n_slices; ++sl) {
                    double sm = (sl + 0.5) / static_cast<double>(n_slices);
                    double A = 1.0 - sm, B = sm;
                    double R_max = 0.0;
                    bool noise_on = (g0 > 0.0 && sm > 0.05);
                    if (noise_on) {
                        std::fill(R_tot.begin(), R_tot.end(), 0.0);
                        for (int q = 0; q < N; ++q) {
                            for (int st = 0; st < d; ++st) {
                                double dE = B * (E_diag[st ^ (1 << q)] - E_diag[st]);
                                double r = glauber_rate(dE, T, g0);
                                rq[q][st] = r;
                                sqrt_rq[q][st] = std::sqrt(r);
                                R_tot[st] += r;
                            }
                        }
                        for (int st = 0; st < d; ++st) R_max = std::max(R_max, R_tot[st]);
                    } else {
                        std::fill(R_tot.begin(), R_tot.end(), 0.0);
                    }
                    double E_bound = B * E_abs_max + static_cast<double>(N) * A;
                    double rate_bound = E_bound + 0.5 * R_max;
                    int nsub = std::max(2, static_cast<int>(std::ceil(dt_slice * rate_bound / 0.15)));
                    if (noise_on) {
                        nsub = std::max(nsub, static_cast<int>(std::ceil(dt_slice * R_max / 0.05)));
                    }
                    double dt = dt_slice / static_cast<double>(nsub);
                    max_rk4_param = std::max(max_rk4_param, dt * rate_bound);

                    auto rhs = [&](const std::vector<cd>& v, std::vector<cd>& dv) {
                        for (int st = 0; st < d; ++st) {
                            double re = -0.5 * R_tot[st];
                            double im = -B * E_diag[st];
                            dv[st] = cd(re, im) * v[st];
                        }
                        cd mIA(0.0, A); // -i * (-A) = +i * A
                        for (int st = 0; st < d; ++st) {
                            cd vs = mIA * v[st];
                            for (int q = 0; q < N; ++q) dv[st ^ (1 << q)] += vs;
                        }
                    };

                    for (int sub = 0; sub < nsub; ++sub) {
                        for (int tr = 0; tr < n_traj; ++tr) {
                            auto& psi = psis[tr];
                            bool jumped = false;
                            if (noise_on) {
                                double dp_tot = 0.0;
                                for (int q = 0; q < N; ++q) {
                                    double acc = 0.0;
                                    const auto& rqv = rq[q];
                                    for (int st = 0; st < d; ++st) acc += rqv[st] * std::norm(psi[st]);
                                    dp_q[q] = dt * acc;
                                    dp_tot += dp_q[q];
                                }
                                max_dp_tot = std::max(max_dp_tot, dp_tot);
                                if (dp_tot > 0.25) throw std::runtime_error("QJMC jump probability too large!");
                                if (rng.uniform() < dp_tot && dp_tot > 0.0) {
                                    double u = rng.uniform() * dp_tot, acc = 0.0;
                                    int cq = N - 1;
                                    for (int q = 0; q < N; ++q) {
                                        acc += dp_q[q];
                                        if (u <= acc) {
                                            cq = q;
                                            break;
                                        }
                                    }
                                    double n2 = 0.0;
                                    int bit = 1 << cq;
                                    const auto& srqv = sqrt_rq[cq];
                                    for (int st = 0; st < d; ++st) {
                                        int src = st ^ bit;
                                        jtmp[st] = srqv[src] * psi[src];
                                        n2 += std::norm(jtmp[st]);
                                    }
                                    double invn = 1.0 / std::sqrt(std::max(n2, 1e-30));
                                    for (int st = 0; st < d; ++st) psi[st] = jtmp[st] * invn;
                                    ++total_jumps;
                                    jumped = true;
                                }
                            }
                            if (!jumped) {
                                // State-dependent non-Hermitian no-jump RK4 step:
                                // dpsi/dt = -i H(sm) psi - 0.5 sum_q L_q^dag L_q psi
                                rhs(psi, k1);
                                for (int i = 0; i < d; ++i) tmp[i] = psi[i] + 0.5 * dt * k1[i];
                                rhs(tmp, k2);
                                for (int i = 0; i < d; ++i) tmp[i] = psi[i] + 0.5 * dt * k2[i];
                                rhs(tmp, k3);
                                for (int i = 0; i < d; ++i) tmp[i] = psi[i] + dt * k3[i];
                                rhs(tmp, k4);
                                double n2 = 0.0;
                                for (int i = 0; i < d; ++i) {
                                    psi[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                                    n2 += std::norm(psi[i]);
                                }
                                if (do_renorm) {
                                    double invn = 1.0 / std::sqrt(std::max(n2, 1e-30));
                                    for (int i = 0; i < d; ++i) psi[i] *= invn;
                                }
                            }
                        }
                    }
                }

                GlauberQJMCRet ret;
                ret.avg_pop.assign(d, 0.0);
                double norm2_sum = 0.0;
                for (int tr = 0; tr < n_traj; ++tr) {
                    double n2 = 0.0;
                    for (int st = 0; st < d; ++st) {
                        double p = std::norm(psis[tr][st]);
                        ret.avg_pop[st] += p;
                        n2 += p;
                    }
                    norm2_sum += n2;
                }
                for (int st = 0; st < d; ++st) ret.avg_pop[st] /= static_cast<double>(n_traj);
                ret.mean_final_norm2 = norm2_sum / static_cast<double>(n_traj);
                ret.mean_jumps = static_cast<double>(total_jumps) / static_cast<double>(n_traj);
                ret.max_dp_tot = max_dp_tot;
                ret.max_rk4_param = max_rk4_param;
                return ret;
            };

            auto evolve_glauber_dm = [&](int N, const std::vector<double>& E_diag, double tf, double T, double g0,
                                         int n_slices, DMDiagnostics& dg) -> CMat {
                int d = 1 << N;
                CMat rho(d);
                double inv_d = 1.0 / static_cast<double>(d);
                for (int i = 0; i < d * d; ++i) rho.d[i] = cd(inv_d, 0.0);
                double dt_slice = tf / static_cast<double>(n_slices);
                std::vector<std::vector<double>> sqrt_rq(N, std::vector<double>(d, 0.0));
                std::vector<double> R_tot(d, 0.0);
                double E_abs_max = 0.0;
                for (int st = 0; st < d; ++st) E_abs_max = std::max(E_abs_max, std::abs(E_diag[st]));

                CMat k1(d), k2(d), k3(d), k4(d), tmp(d);
                for (int sl = 0; sl < n_slices; ++sl) {
                    double sm = (sl + 0.5) / static_cast<double>(n_slices);
                    double A = 1.0 - sm, B = sm;
                    double R_max = 0.0;
                    bool noise_on = (g0 > 0.0 && sm > 0.05);
                    if (noise_on) {
                        std::fill(R_tot.begin(), R_tot.end(), 0.0);
                        for (int q = 0; q < N; ++q) {
                            for (int st = 0; st < d; ++st) {
                                double dE = B * (E_diag[st ^ (1 << q)] - E_diag[st]);
                                double r = glauber_rate(dE, T, g0);
                                sqrt_rq[q][st] = std::sqrt(r);
                                R_tot[st] += r;
                            }
                        }
                        for (int st = 0; st < d; ++st) R_max = std::max(R_max, R_tot[st]);
                    } else {
                        std::fill(R_tot.begin(), R_tot.end(), 0.0);
                    }
                    double E_bound = B * E_abs_max + static_cast<double>(N) * A;
                    int nsub = std::max(4, static_cast<int>(std::ceil(dt_slice * (E_bound + R_max) / 0.20)));
                    double dt = dt_slice / static_cast<double>(nsub);
                    auto rhs = [&](const CMat& r, CMat& dr) {
                        for (int a = 0; a < d; ++a) {
                            for (int b = 0; b < d; ++b) {
                                // -i [H, r]_{a,b}
                                cd val = cd(0.0, -B * (E_diag[a] - E_diag[b])) * r(a, b);
                                cd comm_x(0.0, 0.0);
                                for (int q = 0; q < N; ++q) {
                                    int bit = 1 << q;
                                    comm_x += r(a ^ bit, b) - r(a, b ^ bit);
                                }
                                val += cd(0.0, A) * comm_x; // -i * (-A) * [sum X, r]
                                if (noise_on) {
                                    val -= 0.5 * (R_tot[a] + R_tot[b]) * r(a, b);
                                    for (int q = 0; q < N; ++q) {
                                        int bit = 1 << q;
                                        int sa = a ^ bit, sb = b ^ bit;
                                        val += (sqrt_rq[q][sa] * sqrt_rq[q][sb]) * r(sa, sb);
                                    }
                                }
                                dr(a, b) = val;
                            }
                        }
                    };
                    for (int sub = 0; sub < nsub; ++sub) {
                        rhs(rho, k1);
                        for (int i = 0; i < d * d; ++i) tmp.d[i] = rho.d[i] + 0.5 * dt * k1.d[i];
                        rhs(tmp, k2);
                        for (int i = 0; i < d * d; ++i) tmp.d[i] = rho.d[i] + 0.5 * dt * k2.d[i];
                        rhs(tmp, k3);
                        for (int i = 0; i < d * d; ++i) tmp.d[i] = rho.d[i] + dt * k3.d[i];
                        rhs(tmp, k4);
                        for (int i = 0; i < d * d; ++i)
                            rho.d[i] += (dt / 6.0) * (k1.d[i] + 2.0 * k2.d[i] + 2.0 * k3.d[i] + k4.d[i]);
                    }
                }
                dg.trace_err = std::abs(mat_trace_real(rho) - 1.0);
                dg.herm_err = mat_herm_err(rho);
                dg.min_eig = min_eig_herm(rho);
                global_max_trace_err = std::max(global_max_trace_err, dg.trace_err);
                global_max_herm_err = std::max(global_max_herm_err, dg.herm_err);
                global_min_dm_eig = std::min(global_min_dm_eig, dg.min_eig);
                return rho;
            };

            auto build_unenc_E = [&](double alpha, double J12, double h1, double h2, double dh0, double dh1) {
                std::vector<double> E(4, 0.0);
                for (int st = 0; st < 4; ++st) {
                    double z0 = ((st >> 0) & 1) ? -1.0 : 1.0;
                    double z1 = ((st >> 1) & 1) ? -1.0 : 1.0;
                    E[st] = alpha * (J12 * z0 * z1 + h1 * z0 + h2 * z1) + dh0 * z0 + dh1 * z1;
                }
                return E;
            };

            auto build_pal2_E = [&](double Ep, double alpha, double J12, double h1, double h2, const double dh[8]) {
                std::vector<double> E(256, 0.0);
                for (int st = 0; st < 256; ++st) {
                    double z[8];
                    for (int q = 0; q < 8; ++q) z[q] = ((st >> q) & 1) ? -1.0 : 1.0;
                    double ep = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        ep -= Ep * (z[k] * z[3] + z[k + 4] * z[7]);
                        ep += alpha * (J12 * z[k] * z[k + 4] + h1 * z[k] + h2 * z[k + 4]);
                    }
                    for (int q = 0; q < 8; ++q) ep += dh[q] * z[q];
                    E[st] = ep;
                }
                return E;
            };

            auto score_pal2 = [&](const std::vector<double>& pops, double& p_dec, double& p_code) {
                p_dec = 0.0;
                p_code = 0.0;
                for (int st = 0; st < 256; ++st) {
                    double p = pops[st];
                    int b1 = __builtin_popcount(st & 7);
                    int b2 = __builtin_popcount((st >> 4) & 7);
                    if (b1 <= 1 && b2 >= 2) p_dec += p;
                    if (((st & 15) == 0 || (st & 15) == 15) &&
                        (((st >> 4) & 15) == 0 || ((st >> 4) & 15) == 15)) {
                        p_code += p;
                    }
                }
            };

            double Jmax = 4.0, T = 0.6, h1 = -0.35, h2 = 0.25, J12 = 1.0, tf = 10.0;
            double g0 = 0.08, sigJ = 0.05;
            int n_slices = 100;
            // Shared disorder realizations across unencoded and all E_p values
            const int n_dis = 5;
            RNG drng(1412777ULL);
            double dh_draws[n_dis][8];
            for (int dr = 0; dr < n_dis; ++dr)
                for (int q = 0; q < 8; ++q) dh_draws[dr][q] = sigJ * Jmax * drng.normal();
            double dh_zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            // (i) Direct validation of state-dependent non-Hermitian QJMC vs exact Lindblad DM on d=4
            auto E_u_jmax_clean = build_unenc_E(Jmax, J12, h1, h2, 0.0, 0.0);
            DMDiagnostics dg_u;
            CMat rho_u_jmax = evolve_glauber_dm(2, E_u_jmax_clean, tf, T, g0, n_slices, dg_u);
            auto qj_u_jmax = run_glauber_qjmc(2, E_u_jmax_clean, tf, T, g0, n_slices, 2000, 1412901ULL, true);
            // (ii) Unrenormalized unitary (g0=0) RK4 norm-preservation control at E_p = 4.0
            auto E_p4_clean = build_pal2_E(4.0, Jmax / 5.0, J12, h1, h2, dh_zero);
            auto ctrl_p4 = run_glauber_qjmc(8, E_p4_clean, tf, T, 0.0, n_slices, 1, 1412902ULL, false);

            out << "  \"qac_2logical_validation\": {\n"
                << "    \"noise_model\": \"local_glauber_thermal_bitflip\",\n"
                << "    \"g0\": " << fmt(g0) << ", \"T\": " << fmt(T) << ", \"tf\": " << fmt(tf)
                << ", \"J_max\": " << fmt(Jmax) << ", \"sigma_J\": " << fmt(sigJ)
                << ", \"n_dis\": " << n_dis << ",\n"
                << "    \"d4_dm_p_gs\": " << fmt(rho_u_jmax(2, 2).real())
                << ", \"d4_qjmc_p_gs\": " << fmt(qj_u_jmax.avg_pop[2])
                << ", \"d4_qjmc_vs_dm_abs_diff\": " << fmt(std::abs(rho_u_jmax(2, 2).real() - qj_u_jmax.avg_pop[2]))
                << ", \"d4_qjmc_norm2\": " << fmt(qj_u_jmax.mean_final_norm2)
                << ", \"d4_dm_trace_err\": " << fmt(dg_u.trace_err) << ",\n"
                << "    \"unitary_Ep4_unrenorm_norm2\": " << fmt(ctrl_p4.mean_final_norm2)
                << ", \"unitary_Ep4_max_rk4_param\": " << fmt(ctrl_p4.max_rk4_param) << "\n"
                << "  },\n";

            out << "  \"qac_2logical_qjmc\": [\n";
            // Unencoded unit-scale baseline (alpha_L = 1.0, reference only) and J_max-matched baseline (alpha_L = 4.0)
            for (int mode = 0; mode < 2; ++mode) {
                double a_u = (mode == 0) ? 1.0 : Jmax;
                auto E_c = build_unenc_E(a_u, J12, h1, h2, 0.0, 0.0);
                DMDiagnostics dgc;
                CMat rc = evolve_glauber_dm(2, E_c, tf, T, g0, n_slices, dgc);
                double p_clean = rc(2, 2).real();
                double p_dis = 0.0;
                for (int dr = 0; dr < n_dis; ++dr) {
                    auto E_d = build_unenc_E(a_u, J12, h1, h2, dh_draws[dr][0], dh_draws[dr][4]);
                    DMDiagnostics dgd;
                    CMat rd = evolve_glauber_dm(2, E_d, tf, T, g0, n_slices, dgd);
                    p_dis += rd(2, 2).real();
                }
                p_dis /= n_dis;
                RMat Hf_u(4, 0.0);
                for (int st = 0; st < 4; ++st) Hf_u(st, st) = E_c[st];
                CMat rg_u = gibbs_state(Hf_u, T);
                out << "    {\"model\": \"" << (mode == 0 ? "unencoded_2q_unit_ref" : "unencoded_2q_Jmax_glauber_dm")
                    << "\", \"Ep\": 0, \"alpha_L\": " << fmt(a_u)
                    << ", \"p_decoded_gs_clean\": " << fmt(p_clean)
                    << ", \"p_decoded_gs_dis\": " << fmt(p_dis)
                    << ", \"p_gibbs_gs_clean\": " << fmt(rg_u(2, 2).real())
                    << ", \"mean_final_norm2\": 1},\n";
            }

            std::vector<double> Eps = {0.5, 1.0, 2.0, 4.0};
            for (size_t ei = 0; ei < Eps.size(); ++ei) {
                double Ep = Eps[ei];
                double alpha = Jmax / (1.0 + Ep);
                auto E_c = build_pal2_E(Ep, alpha, J12, h1, h2, dh_zero);
                auto rc = run_glauber_qjmc(8, E_c, tf, T, g0, n_slices, 400, 1413000ULL + ei * 100, true);
                double p_dec_clean = 0.0, p_code_clean = 0.0;
                score_pal2(rc.avg_pop, p_dec_clean, p_code_clean);

                double p_dec_dis = 0.0, p_code_dis = 0.0, n2_dis = 0.0, jmp_dis = 0.0;
                double max_dp = rc.max_dp_tot, max_rk4 = rc.max_rk4_param;
                for (int dr = 0; dr < n_dis; ++dr) {
                    auto E_d = build_pal2_E(Ep, alpha, J12, h1, h2, dh_draws[dr]);
                    auto rd = run_glauber_qjmc(8, E_d, tf, T, g0, n_slices, 100, 1413500ULL + ei * 100 + dr, true);
                    double pd = 0.0, pc = 0.0;
                    score_pal2(rd.avg_pop, pd, pc);
                    p_dec_dis += pd;
                    p_code_dis += pc;
                    n2_dis += rd.mean_final_norm2;
                    jmp_dis += rd.mean_jumps;
                    max_dp = std::max(max_dp, rd.max_dp_tot);
                    max_rk4 = std::max(max_rk4, rd.max_rk4_param);
                }
                p_dec_dis /= n_dis;
                p_code_dis /= n_dis;
                n2_dis /= n_dis;
                jmp_dis /= n_dis;
                out << "    {\"model\": \"pal_qac_2log_glauber_qjmc\", \"Ep\": " << fmt(Ep)
                    << ", \"alpha_L\": " << fmt(alpha)
                    << ", \"p_decoded_gs_clean\": " << fmt(p_dec_clean)
                    << ", \"p_code_clean\": " << fmt(p_code_clean)
                    << ", \"p_decoded_gs_dis\": " << fmt(p_dec_dis)
                    << ", \"p_code_dis\": " << fmt(p_code_dis)
                    << ", \"mean_final_norm2_clean\": " << fmt(rc.mean_final_norm2)
                    << ", \"mean_final_norm2_dis\": " << fmt(n2_dis)
                    << ", \"mean_jumps_clean\": " << fmt(rc.mean_jumps)
                    << ", \"mean_jumps_dis\": " << fmt(jmp_dis)
                    << ", \"max_dp_tot\": " << fmt(max_dp)
                    << ", \"max_rk4_param\": " << fmt(max_rk4)
                    << ", \"n_traj_clean\": 400, \"n_traj_dis\": " << (n_dis * 100) << "}"
                    << (ei + 1 < Eps.size() ? "," : "") << "\n";
            }
            out << "  ],\n";
        }

        out << "  \"diagnostics\": {\n"
            << "    \"max_jacobi_res\": " << fmt(global_max_jacobi_res) << ",\n"
            << "    \"max_dm_trace_err\": " << fmt(global_max_trace_err) << ",\n"
            << "    \"max_dm_herm_err\": " << fmt(global_max_herm_err) << ",\n"
            << "    \"min_dm_eig\": " << fmt(global_min_dm_eig) << "\n"
            << "  }\n";
        out << "}\n";

        if (argc > 1) {
            std::ofstream ofs(argv[1]);
            if (!ofs) throw std::runtime_error(std::string("Cannot write ") + argv[1]);
            ofs << out.str();
        } else {
            std::cout << out.str();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
