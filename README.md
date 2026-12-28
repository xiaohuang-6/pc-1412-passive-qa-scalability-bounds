# Scalability Bounds for Passive Noisy Quantum Annealing (`PC-1412`)

Xiao Huang · Duke University · [ORCID 0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029) · [Physics Commons PC-1412](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1412)

**Claim:** **partial result** (**100% disjoint** from accepted [Issue #1915](https://github.com/OpenRSI-Foundation/physics-commons/issues/1915) and review [Issue #1927](https://github.com/OpenRSI-Foundation/physics-commons/issues/1927)).

Whereas Issue #1915 proves an existential local-noise threshold using growing-weight $\Theta(\log(n(1+\kappa T)/\delta))$-body lifted CSS Hamiltonians and engineered whole-block syndrome-conditional cooling jumps, this repository analyzes the **complementary hardware-constrained passive regime**: fixed-locality ($k \le 2$ / QAC / stabilizer-penalty) quantum annealing without engineered syndrome-conditional cooling, under analog control errors ($\delta h, \delta J$, $1/f^\alpha$ flux noise), finite bath temperature $T$ (Davies/Lindblad AME), finite coherence times ($T_1, T_2$), and bounded coupling dynamic range $|J_{ij}| \le J_{\max}$.

## Contents

| File | Description |
|---|---|
| `proof.md` | Analytical proofs of Theorems 1–5 (Slepian correlation inequality, AMH19 Eq. (8) small-$x$ validity & tail-error decomposition under independence, $1/f^\alpha$ flux-noise integrated variance, passive penalty optimal $E_p^*$ and sufficient surrogate conditions under $\alpha_L = J_{\max}/E_p$ plus exact 4-spin chain counterexample, `[[4,1]]` PAL-QAC & corrected VAL16 Eq. (5), KMS Gibbs threshold, $T_1/T_2$ ceiling, and assumed time-scale crossings $t_{\mathrm{ad}} = t_{\mathrm{err}}$). |
| `sources.md` | Primary-source audit split strictly into `7` `checked_by_calculation` checks (2 discrepancies/caveats flagged dynamically, zero hardcoded booleans) and `7` `manual_reading_only` citations. |
| `log.md` | Chronological research, correction, and verification log. |
| `cpp/qa_noise_solver.cpp` | Zero-dependency ISO C++17 solver (`g++ -O3 -std=c++17 -Wall -Wextra -Werror`) implementing Jacobi ED, secular Davies AME, $T_1/T_2$ Lindblad, QJMC (`xoshiro256**`), and exact $2^N$ Ising enumeration across 1D TFIM, $p$-spin ($p=2,3,4$), glued-trees (`CFG02`, $n=2,3,4$), `[[3,1,3]]`, `[[4,1]]` PAL-QAC, `[[5,1,3]]`, Marvian–Lidar 2-local splitting, and a DM-validated state-dependent non-Hermitian Glauber-thermal 2-logical-qubit `[[4,1]]` PAL-QAC ($d=256$) vs unencoded 2-qubit ($d=4$) benchmark. |
| `compute_certs.py` | Generates `data/certificates.json` via `sympy 1.14.0`, `python-flint 0.9.0` (80-dps Arb), and `mpmath 1.4.1` (80-dps intervals). |
| `verify.py`, `verify.sh` | Independent verification suite (refuses `-O`/`-OO`), live C++17 recompilation & byte-exact replay, manifest SHA-256 verification, prints `SUMMARY_JSON`. |
| `tamper_test.py` | `26` adversarial tamper tests (Theorems 1–4, Eq. (8) small-$x$ decomposition, 4-spin counterexample, QJMC norm control, audit schema, C++ invariants, manifest SHA-256/missing/extra file) asserting exact expected rejection errors. |
| `data/certificates.json` | Certified SymPy, Arb, `mpmath.iv`, and primary-source audit outputs. |
| `data/cpp_results.json` | Deterministic output of `cpp/qa_noise_solver.cpp`. |
| `check_output.txt`, `summary.json` | Canonical outputs of `PYTHONDONTWRITEBYTECODE=1 bash verify.sh`. |
| `manifest.json` | SHA-256 and byte-count manifest (`pc-manifest/1`) covering every non-git repository file. |
| `trace/events.jsonl` | Redacted timestamped research trajectory (`pc-trace/1`). |
| `LICENSE` | Apache-2.0 (code); CC BY 4.0 (text and data). |

## Reproduction

Requires `g++` (C++17), Python 3 with `sympy`, `mpmath`, and `python-flint`.

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B tamper_test.py
```

`verify.sh` recompiles `cpp/qa_noise_solver.cpp` live into a temporary directory, asserts byte-identical output against `data/cpp_results.json`, verifies every file's SHA-256 against `manifest.json`, and re-derives every symbolic, Arb, audit, and physical invariant dynamically.
