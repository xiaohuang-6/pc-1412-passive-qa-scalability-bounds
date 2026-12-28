# Primary Sources & Audit Classification (`PC-1412`)

Every citation below was opened directly during this session (no redistributed PDFs or `.tex` sources are included in this repository). Audit records are split strictly into `checked_by_calculation` (7 checks, dynamically computed in `compute_certs.py` and re-verified in `verify.py` with **zero hardcoded `verified`/`confirmed` booleans**) and `manual_reading_only` (7 references). All equation numbers refer to the printed/arXiv-source equation numbering of the cited version.

## 1. `checked_by_calculation` (7 Checks, 2 Discrepancies / Caveats Flagged Dynamically)

| ID | Primary Source & Equation | Audited Statement | Dynamic Calculation Result | Status |
|---|---|---|---|---|
| `AMH19-Eq4` | Albash, Martin-Mayor, Hen (2019), *Quantum Sci. Technol.* **4**, 02LT03 (`arXiv:1806.03744`), Eq. (4) | $\mathrm{Var}(\Delta E_\sigma) = 4\sigma^2(W+D)$ for i.i.d. $\delta h_i, \delta J_{ij} \sim \mathcal{N}(0,\sigma^2)$ | SymPy residual `0` | Exact match |
| `AMH19-Eq6` | Albash, Martin-Mayor, Hen (2019), `arXiv:1806.03744`, Eq. (6) | Independence formula $p_{1\,\mathrm{GS}} = [1 - p(z)]^{N_{\mathrm{ES}}}$ used for excited-state competition | Exact bivariate Gaussian ($\rho = 1/3, z_0 = 1.5$) + C++17 $2^N$ MC show strictly positive correlation gap (`p_biv > p_ind`) | **Conservative bound flagged** (Slepian lower bound, not equality) |
| `AMH19-Eq8` | Albash, Martin-Mayor, Hen (2019), `arXiv:1806.03744`, Eq. (8) | Small-failure-rate asymptotic $z^2 \approx 2[\log(N_{\mathrm{ES}}) - \log(1-p_{\mathrm{S}})/N_{\mathrm{GS}}]$ for $x=(1-p_{\mathrm{S}})^{1/N_{\mathrm{GS}}}\ll 1$ | $z^2_{\mathrm{Eq.(8)}}-z^2_{\mathrm{asym}} = x + \frac{5}{12}x^2 + O(x^3)$ (`0.00100` at $x=0.001$, `0.01004` at $x=0.01$); domain-of-validity decomposition separates small-$x$ error from shared leading-tail truncation (`4.5889` at $p_{\mathrm{S}}=0.99, N_{\mathrm{GS}}=1, N_{\mathrm{ES}}=100$) | Valid in stated small-$x$ regime (no algebraic slip; accuracy degrades for large $x$) |
| `VAL16-Eq5` | Vinci, Albash, Lidar (2016), *npj Quantum Inf.* **2**, 16017 (`arXiv:1511.07084`), Eq. (5) | Printed $\beta F = C^2\beta(\sqrt{[A/C]^2 + [2\gamma B m]^2} - \gamma B m^2)$ | Overall minus sign dropped (prints $-F$ instead of $F$): at $A=0, B=1, \gamma=1, C=2$, printed gives $F(1) = +4 > F(0) = 0$, making $m=\pm 1$ a maximum rather than minimum | **Discrepancy flagged** (confirmed directly in arXiv source `eq:freeE`) |
| `VAL16-Eq11` | Vinci, Albash, Lidar (2016), `arXiv:1511.07084`, Eqs. (10)–(12) | Collective NQAC rewrite $\bar H_P = JNC^2((S^z)^2 - \lambda N^{-1}\sum_i (S_i^z)^2) + \gamma NC\mathbb{1}$ with $\lambda = \gamma/J + 1/N$ | SymPy residual `0` | Exact match |
| `ABLZ12-Eq18` | Albash, Boixo, Lidar, Zanardi (2012), *New J. Phys.* **14**, 123016 (`arXiv:1206.4197`), Eq. (18) | KMS detailed balance $\gamma_{ab}(-\omega) = e^{-\beta\omega}\gamma_{ba}(\omega)$ for Ohmic thermal bath | 80-dps Arb error `< 1e-75`; cross-checked by C++17 static AME Gibbs fixed-point test | Exact match |
| `JRS07-Eq6` | Jansen, Ruskai, Seiler (2007), *J. Math. Phys.* **48**, 102111 (`quant-ph/0603175`), Theorem 3 Eq. (6) | Adiabatic error bound $\|(1-P(s))U_\tau(s)\psi\|^2 \le A(s)^2$ on Landau–Zener avoided crossing ($g=0.25, \tau=50$) | Verified `jrs_prob_upper >= lz_diabatic_asym > 0` (minor self-reference typo "Theorem 4" noted in Theorem 4 hypothesis) | Exact match |

In addition, **Childs, Farhi, and Gutmann (2002)** (`quant-ph/0103020`, Eq. (9)) vertex count $V = 3\cdot 2^n - 2$, column count $2n+1$, and column-symmetric tridiagonal spectrum are verified numerically against the full graph in C++17 for $n = 2, 3, 4$.

## 2. `manual_reading_only` (7 Citations)

1. **J. Preskill (2018)**, *Quantum Computing in the NISQ era and beyond*, *Quantum* **2**, 79 (`https://doi.org/10.22331/q-2018-08-06-79`, `arXiv:1801.00862v3`), Sec. 6.3.
2. **S. Abel, A. Constantin, and L. A. Nutricati (2026)**, *Quantum Annealing: Optimisation, Sampling, and Many-Body Dynamics*, `https://arxiv.org/abs/2605.06857v1`, Sec. V.1 and refs. [61]–[63].
3. **A. Pearson, A. Mishra, I. Hen, and D. A. Lidar (2019)**, *Analog Errors in Quantum Annealing: Doom and Hope*, *npj Quantum Inf.* **5**, 107 (`https://arxiv.org/abs/1907.12678`), Eqs. (1)–(3) and empirical $J$-chaos / QAC discussion.
4. **I. Marvian and D. A. Lidar (2014)**, *Quantum error suppression with commuting Hamiltonians: Two-local is too local*, *Phys. Rev. Lett.* **113**, 260504 (`https://arxiv.org/abs/1410.5487`), Theorem 1 (2-local commuting no-go; independently illustrated numerically in our C++17 `marvian_lidar_checks`).
5. **K. L. Pudenz, T. Albash, and D. A. Lidar (2014)**, *Error-corrected quantum annealing with hundreds of qubits*, *Nat. Commun.* **5**, 3243 (`https://arxiv.org/abs/1307.8190`), App. E & G.2.1 (`[[4,1]]` QAC setup).
6. **T. Albash and D. A. Lidar (2018)**, *Adiabatic Quantum Computation*, *Rev. Mod. Phys.* **90**, 015002 (`https://arxiv.org/abs/1611.04471`), metadata and abstract.
7. **Physics Commons Issue #1915** (`DTitovAI`, accepted) and **Community Review #1927** (`DelicateNorman`): `https://github.com/OpenRSI-Foundation/physics-commons/issues/1915` and `https://github.com/OpenRSI-Foundation/physics-commons/issues/1927` — read in full to establish 100% disjointness.
