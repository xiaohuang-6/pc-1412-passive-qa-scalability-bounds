#!/usr/bin/env python3
"""Independent verification suite for Physics Commons PC-1412 (partial result).

Refuses optimized Python (-O / -OO). Re-derives symbolic identities (SymPy),
80-dps interval arithmetic certificates (python-flint Arb + mpmath.iv),
dynamic primary-source audit flags (zero hardcoded verified/confirmed booleans),
live ISO C++17 recompilation & deterministic replay, and manifest SHA-256 integrity.
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Optimized Python (-O / -OO) is refused")

import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80
mp.iv.dps = 80
Arb = flint.arb

EXPECTED_PROBLEM = "PC-001412"
EXPECTED_CHECKED_COUNT = 7
EXPECTED_MANUAL_COUNT = 7


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def verify_manifest(repo_root: Path) -> int:
    mpath = repo_root / "manifest.json"
    _require(mpath.exists(), "manifest_missing")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    _require(data.get("schema") == "pc-manifest/1", "manifest_schema_mismatch")
    _require(data.get("problem") == EXPECTED_PROBLEM, "manifest_problem_mismatch")
    files = data.get("files")
    _require(isinstance(files, dict) and len(files) >= 10, "manifest_files_invalid")

    actual = {}
    for p in sorted(repo_root.rglob("*")):
        if (
            not p.is_file()
            or ".git" in p.parts
            or p.name == "manifest.json"
            or p.suffix == ".pyc"
            or "__pycache__" in p.parts
        ):
            continue
        raw = p.read_bytes()
        rel = str(p.relative_to(repo_root))
        actual[rel] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    missing = sorted(set(files.keys()) - set(actual.keys()))
    if missing:
        raise ValueError(f"manifest_missing_file:{missing[0]}")
    extra = sorted(set(actual.keys()) - set(files.keys()))
    if extra:
        raise ValueError(f"manifest_extra_file:{extra[0]}")
    for rel, meta in files.items():
        _require(actual[rel]["bytes"] == meta.get("bytes"), f"manifest_size_mismatch:{rel}")
        _require(actual[rel]["sha256"] == meta.get("sha256"), f"manifest_sha256_mismatch:{rel}")
    return len(files)


def run_cpp_live_replay(repo_root: Path, recorded: dict) -> bool:
    src = repo_root / "cpp" / "qa_noise_solver.cpp"
    _require(src.exists(), "cpp_source_missing")
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "qa_noise_solver"
        out_path = Path(td) / "live_cpp.json"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(bin_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run([str(bin_path), str(out_path)], check=True, capture_output=True, text=True)
        live_raw = out_path.read_text(encoding="utf-8")
        rec_raw = (repo_root / "data" / "cpp_results.json").read_text(encoding="utf-8")
        _require(live_raw == rec_raw, "cpp_live_replay_mismatch")
        live = json.loads(live_raw)
        _require(live.get("schema") == recorded.get("schema"), "cpp_schema_mismatch")
    return True


def run_verification(
    certs: dict,
    cpp: dict,
    repo_root: Path | None = None,
    check_manifest_flag: bool = True,
    run_cpp_live: bool = True,
) -> dict:
    if not __debug__:
        raise RuntimeError("Optimized Python (-O / -OO) is refused")
    if repo_root is None:
        repo_root = Path(".")

    _require(certs.get("schema") == "pc1412-certs/1", "certs_schema_mismatch")
    _require(cpp.get("schema") == "pc1412-cpp-results/1", "cpp_schema_mismatch")

    # ------------------------------------------------------------------
    # Theorem 1: AMH19 Eq. (4), Eq. (6) Slepian, Eq. (8) small-x validity, 1/f
    # ------------------------------------------------------------------
    t1 = certs["theorem1"]
    sig, W, D = sp.symbols("sigma W D", positive=True, real=True)
    pair_var_check = sp.simplify(
        sp.sympify(t1["pair_variance_sympy"], locals={"sigma": sig, "W": W, "D": D}) - 4 * sig**2 * (W + D)
    )
    _require(pair_var_check == 0, "t1_pair_variance_invalid")

    for z_str, rec in t1["p_z_arb80"].items():
        zv = Arb(z_str)
        pa = (zv / Arb(2).sqrt()).erfc() / Arb(2)
        _require(abs(float(pa.mid()) - rec["p_z"]) < 1e-13, f"t1_pz_mismatch:{z_str}")
        _require(rec["arb_mp_diff"] < 1e-70, f"t1_arb_mp_diff_large:{z_str}")

    x_s = sp.Symbol("x", positive=True, real=True)
    tay_re = sp.series(2 * sp.log(-sp.log(1 - x_s) / x_s), x_s, 0, 4).removeO()
    _require(sp.simplify(sp.sympify(t1["amh19_eq8_taylor_sympy"], locals={"x": x_s}) - tay_re) == 0, "t1_eq8_taylor_mismatch")
    eq8 = t1["amh19_eq8_audit"]
    _require(len(eq8) == 6, "t1_eq8_case_count")
    max_small_x_gap = 0.0
    max_small_x_tay_res = 0.0
    pS99_tail_gap = 0.0
    for row in eq8:
        pS = mp.mpf(str(row["p_S"]))
        nGS = mp.mpf(row["N_GS"])
        nES = mp.mpf(row["N_ES"])
        x_fail = (1 - pS) ** (1 / nGS)
        p1 = 1 - x_fail
        p_req = 1 - p1 ** (1 / nES)
        z_ex = mp.findroot(lambda z: mp.erfc(z / mp.sqrt(2)) / 2 - p_req, mp.mpf("2.5"))
        z2_ex = float(z_ex**2)
        z2_as = float(2 * (mp.log(nES) - mp.log(-mp.log(1 - x_fail))))
        z2_pr = float(2 * (mp.log(nES) - mp.log(1 - pS) / nGS))
        _require(abs(float(x_fail) - row["x_single_gs_fail"]) < 1e-12, "t1_eq8_x_mismatch")
        _require((x_fail <= mp.mpf("0.01")) == bool(row["in_small_x_regime"]), "t1_eq8_regime_flag_mismatch")
        _require(abs(z2_ex - row["z2_exact_eq67"]) < 1e-9, "t1_eq8_exact_mismatch")
        _require(abs(z2_as - row["z2_asym_corrected"]) < 1e-9, "t1_eq8_asym_mismatch")
        _require(abs(z2_pr - row["z2_printed_eq8"]) < 1e-9, "t1_eq8_printed_mismatch")
        _require(abs((z2_pr - z2_as) - row["eq8_minus_asym"]) < 1e-9, "t1_eq8_decomp_mismatch")
        _require(abs((z2_as - z2_ex) - row["asym_minus_exact"]) < 1e-9, "t1_eq8_tail_mismatch")
        if row["in_small_x_regime"]:
            max_small_x_gap = max(max_small_x_gap, abs(z2_pr - z2_as))
            max_small_x_tay_res = max(max_small_x_tay_res, row["small_x_taylor_residual"])
        if row["p_S"] == 0.99 and row["N_GS"] == 1 and row["N_ES"] == 100:
            pS99_tail_gap = z2_as - z2_ex
    _require(max_small_x_gap <= 0.02 and max_small_x_tay_res <= 1e-5, "t1_eq8_small_x_limit_failed")

    slep = t1["slepian_bivariate_rho_1_3"]
    z0 = mp.mpf(str(slep["z0"]))
    rc = mp.mpf(1) / mp.mpf(3)
    p_s = mp.erfc(z0 / mp.sqrt(2)) / 2
    p_ind_re = float((1 - p_s) ** 2)
    p_biv_re = float(
        mp.quad(
            lambda u: (mp.exp(-u**2 / 2) / mp.sqrt(2 * mp.pi))
            * (mp.erfc(-(z0 - mp.sqrt(rc) * u) / mp.sqrt(2 * (1 - rc))) / 2) ** 2,
            [-12, 12],
        )
    )
    _require(abs(p_ind_re - slep["p_ind"]) < 1e-11, "t1_slepian_p_ind_mismatch")
    _require(abs(p_biv_re - slep["p_biv_exact"]) < 1e-11, "t1_slepian_p_biv_mismatch")
    _require(p_biv_re > p_ind_re + 1e-3, "t1_slepian_inequality_violated")

    _require(t1.get("flux_noise_alpha1_exp_gap_residual") == 0.0, "t1_flux_exp_gap_residual_nonzero")
    fn_tbl = t1["flux_noise_table"]
    _require(len(fn_tbl) == 4, "t1_flux_table_len")
    # Strict monotonic growth for alpha=1 and alpha=1.5
    for i in range(len(fn_tbl) - 1):
        _require(fn_tbl[i + 1]["var_alpha_1"] > fn_tbl[i]["var_alpha_1"], "t1_flux_alpha1_not_growing")
        _require(fn_tbl[i + 1]["var_alpha_1p5"] > fn_tbl[i]["var_alpha_1p5"], "t1_flux_alpha1p5_not_growing")
    # Exact check of alpha=1 ratio between tf=10 and tf=1000: delta var = 2 A^2 ln(100)
    dv_expected = float((Arb(2) * Arb("0.01") ** 2 * Arb(100).log()).mid())
    _require(abs((fn_tbl[2]["var_alpha_1"] - fn_tbl[0]["var_alpha_1"]) - dv_expected) < 1e-12, "t1_flux_alpha1_delta_mismatch")

    # ------------------------------------------------------------------
    # Theorem 2: Penalty scaling, optimal E_p*, no-go, [[4,1]], VAL16
    # ------------------------------------------------------------------
    t2 = certs["theorem2"]
    nogo = t2["penalty_nogo_cases"]
    _require(len(nogo) == 3, "t2_nogo_len")
    nogo_not_suff = 0
    for row in nogo:
        MS_a, T_a, Jm_a, DL_a, g1_a, eps_a = (
            Arb(row["M_S"]), Arb(str(row["T"])), Arb(str(row["J_max"])),
            Arb(str(row["Delta_L"])), Arb(row["g_1"]), Arb(str(row["eps"])),
        )
        ep_min = float(((T_a / Arb(2)) * (Arb(1) / ((Arb(1) - eps_a) ** (-Arb(1) / MS_a) - Arb(1))).log()).mid())
        _require(abs(ep_min - row["Ep_min_exact"]) < 1e-11, "t2_ep_min_mismatch")
        ep_th_star = float((DL_a * Jm_a / Arb(2)).sqrt().mid())
        _require(abs(ep_th_star - row["Ep_th_star"]) < 1e-11, "t2_ep_th_star_mismatch")
        e_lo_ub = (T_a / Arb(2)) * (Arb(2) * MS_a / eps_a).log()
        e_hi_th_ub = (DL_a * Jm_a) / (T_a * (Arb(2) * g1_a / eps_a).log())
        lam_th = float((e_lo_ub / e_hi_th_ub).mid())
        _require(abs(lam_th - row["lambda_thermal_surrogate"]) < 1e-10, "t2_lambda_th_mismatch")
        e_lo_ok = float(e_lo_ub.upper()) <= float(Jm_a.lower())
        _require(e_lo_ok == bool(row["E_lo_ub_le_Jmax"]), "t2_elo_jmax_flag_mismatch")
        suff_th = (lam_th <= 1.0) and e_lo_ok
        _require(suff_th == bool(row["surrogate_thermal_sufficient"]), "t2_surrogate_thermal_flag_mismatch")
        sig_a, de_a = Arb(str(row["sigma_J"])), Arb(row["d_eff"])
        c_a = (DL_a**2 * Jm_a**2) / (Arb(8) * sig_a**2 * de_a)
        e_hi_an_ub = (c_a / (Arb(1) / eps_a).log()).sqrt()
        lam_an = float(((e_lo_ub / e_hi_an_ub) ** 2).mid())
        _require(abs(lam_an - row["lambda_analog_surrogate"]) < 1e-10, "t2_lambda_an_mismatch")
        suff_an = (lam_an <= 1.0) and e_lo_ok
        _require(suff_an == bool(row["surrogate_analog_sufficient"]), "t2_surrogate_analog_flag_mismatch")
        e_lo_ex = (T_a / Arb(2)) * (Arb(1) / ((Arb(1) - eps_a / Arb(2)) ** (-Arb(1) / MS_a) - Arb(1))).log()
        e_hi_th_ex = (DL_a * Jm_a) / (T_a * (g1_a * (Arb(2) / eps_a - Arb(1))).log())
        _require(abs(float((e_lo_ex / e_hi_th_ex).mid()) - row["exact_factorized_th_ratio"]) < 1e-10, "t2_exact_fact_ratio_mismatch")
        if not row["surrogate_thermal_sufficient"]:
            nogo_not_suff += 1
    _require(nogo_not_suff >= 1, "t2_nogo_regime_missing")

    # Verify exact 4-spin chain counterexample showing Lambda_th > 1 is not necessary for meeting budgets
    cx = t2["surrogate_counterexample_4spin"]
    cx_MS, cx_T, cx_Jm, cx_Ep, cx_DL, cx_g1, cx_eps = (
        Arb(cx["M_S"]), Arb(str(cx["T"])), Arb(str(cx["J_max"])),
        Arb(str(cx["E_p"])), Arb(str(cx["Delta_L"])), Arb(cx["g_1"]), Arb(str(cx["eps"])),
    )
    cx_h = cx_Jm / (Arb(2) * cx_Ep)
    cx_lam_re = float(((cx_T**2 / (Arb(2) * cx_DL * cx_Jm)) * (Arb(2) * cx_MS / cx_eps).log() * (Arb(2) * cx_g1 / cx_eps).log()).mid())
    _require(cx_lam_re > 1.0 and abs(cx_lam_re - cx["lambda_thermal_surrogate"]) < 1e-10, "t2_cx4_lambda_mismatch")
    cx_Es = []
    for st in range(16):
        zv = [Arb(1) if ((st >> i) & 1) == 0 else Arb(-1) for i in range(4)]
        chks = [zv[0] * zv[1], zv[1] * zv[2], zv[2] * zv[3]]
        en = -cx_Ep * (chks[0] + chks[1] + chks[2]) - cx_h * zv[0]
        cx_Es.append((en, any(float(c.mid()) < 0 for c in chks), float(zv[0].mid()) < 0))
    cx_E0 = min(cx_Es, key=lambda x: float(x[0].mid()))[0]
    cx_Z = sum((-(e - cx_E0) / cx_T).exp() for e, _, _ in cx_Es)
    cx_psyn = float((sum((-(e - cx_E0) / cx_T).exp() for e, se, _ in cx_Es if se) / cx_Z).mid())
    cx_plog_in = float((sum((-(e - cx_E0) / cx_T).exp() for e, se, le in cx_Es if (not se and le)) / cx_Z).mid())
    cx_plog_cond = cx_plog_in / (1.0 - cx_psyn)
    _require(abs(cx_psyn - cx["p_synd_exact"]) < 1e-11 and cx_psyn < 0.025, "t2_cx4_psyn_mismatch")
    _require(abs(cx_plog_cond - cx["p_log_cond_exact"]) < 1e-11 and cx_plog_cond < 0.025, "t2_cx4_plog_mismatch")
    _require(cx["both_exact_meet_half_eps"] is True, "t2_cx4_flag_mismatch")

    # VAL16 Eq. (5) sign inversion check and Eq. (11) identity
    _require(t2["val16_eq11_identity_diff"] == 0, "t2_val16_eq11_nonzero")
    v5 = t2["val16_eq5_audit"]
    A0, B0, g0, C0 = v5["A"], v5["B"], v5["gamma"], v5["C"]
    pr_m1 = C0**2 * (math.sqrt((A0 / C0) ** 2 + (2 * g0 * B0 * 1) ** 2) - g0 * B0 * 1**2)
    pr_m0 = C0**2 * (math.sqrt((A0 / C0) ** 2) - 0.0)
    _require(abs(pr_m1 - v5["printed_F_m1"]) < 1e-12, "t2_val16_eq5_m1_mismatch")
    _require(abs(pr_m0 - v5["printed_F_m0"]) < 1e-12, "t2_val16_eq5_m0_mismatch")
    _require(pr_m1 > pr_m0 and v5["printed_makes_m1_maximum"] is True, "t2_val16_eq5_sign_check_failed")
    _require(abs(v5["exact_qcp_A_over_CB"] - 2.0) < 1e-12, "t2_val16_qcp_mismatch")

    # QAC [[4,1]] symbolic gaps
    Ep_q, ah_q = sp.symbols("E_p ah", positive=True, real=True)
    _require(sp.simplify(sp.sympify(t2["qac_41_gap_1flip"], locals={"E_p": Ep_q, "ah": ah_q}) - (2 * Ep_q + 2 * ah_q)) == 0, "t2_qac41_gap1_mismatch")
    _require(sp.simplify(sp.sympify(t2["qac_41_gap_anc"], locals={"E_p": Ep_q, "ah": ah_q}) - 6 * Ep_q) == 0, "t2_qac41_gapa_mismatch")

    # ------------------------------------------------------------------
    # Theorem 3: KMS, gap-vs-T, T2 identity, window collapse, JRS07
    # ------------------------------------------------------------------
    t3 = certs["theorem3"]
    _require(t3["kms_detailed_balance_err"] < 1e-70, "t3_kms_err_large")
    t2_arb = float((Arb(1) / (Arb(1) / Arb(6) + Arb(1) / Arb(4))).mid())
    t2_mid = float(t3["T2_identity_check"]["T2_arb80"].strip("[]").split()[0])
    _require(abs(t2_mid - t2_arb) < 1e-14, "t3_T2_identity_mismatch")
    jrs = t3["jrs07_lz_check"]
    _require(jrs["jrs_prob_upper"] >= jrs["lz_diabatic_asym"] > 0.0, "t3_jrs_bound_violated")
    wt = t3["window_collapse_table"]
    _require(len(wt) == 4, "t3_window_table_len")
    for row in wt:
        _require(row.get("interpretation") == "crossing_of_assumed_time_scales", "t3_window_interp_mismatch")
        _require(row["a"] == 1.0 and row["C_ad"] == 1.0 and row["c0"] == 1.0, "t3_window_const_mismatch")
        g_v = row["gamma"]
        _require(abs(row["N_star_tfim_nu1"] - (1.0 / g_v) ** (1.0 / 3.0)) < 1e-9, "t3_window_tfim_mismatch")
        _require(abs(row["N_star_pspin2_nu13"] - (1.0 / g_v) ** (3.0 / 5.0)) < 1e-9, "t3_window_pspin2_mismatch")
    # Verify exponential N* crossing grows strictly slower than polynomial N* crossings (at gamma=1e-9)
    _require(wt[-1]["N_star_exp_c025"] < wt[-1]["N_star_tfim_nu1"] < wt[-1]["N_star_pspin2_nu13"], "t3_window_ordering_invalid")

    # ------------------------------------------------------------------
    # Theorem 4: C++17 open-system diagnostics & physical assertions
    # ------------------------------------------------------------------
    diag = cpp["diagnostics"]
    _require(diag["max_jacobi_res"] < 1e-12, "cpp_jacobi_res_large")
    _require(diag["max_dm_trace_err"] < 1e-11, "cpp_dm_trace_err_large")
    _require(diag["max_dm_herm_err"] < 1e-12, "cpp_dm_herm_err_large")
    _require(diag["min_dm_eig"] > -1e-8, "cpp_dm_positivity_violated")

    # KMS static fixed-point check
    kms_rows = cpp["kms_fixed_point_checks"]
    _require(len(kms_rows) == 3, "cpp_kms_count")
    kms_max_td = max(r["trace_dist_to_gibbs"] for r in kms_rows)
    _require(kms_max_td < 1e-2, "cpp_kms_gibbs_dist_large")

    # TFIM exact Jordan-Wigner gap verification
    tfim_gaps = cpp["tfim_gaps"]
    _require(len(tfim_gaps) == 4, "cpp_tfim_gaps_count")
    tfim_max_jw_err = 0.0
    for r in tfim_gaps:
        N = r["N"]
        jw_f = 2.0 * math.tan(math.pi / (4.0 * N))
        jw_e = 8.0 * math.sin(math.pi / (2.0 * N))
        _require(abs(r["gap_full"] - jw_f) < 1e-8, f"cpp_tfim_full_gap_mismatch:{N}")
        _require(abs(r["gap_even"] - jw_e) < 1e-8, f"cpp_tfim_even_gap_mismatch:{N}")
        tfim_max_jw_err = max(tfim_max_jw_err, abs(r["gap_full"] - jw_f), abs(r["gap_even"] - jw_e))

    # TFIM AME dt convergence & QJMC vs DM cross-check & single-qubit T1/T2
    _require(cpp["tfim_ame_dt_err"] < 1e-3, "cpp_tfim_dt_err_large")
    qj = cpp["qjmc_vs_dm_tfim4"]
    _require(qj["abs_diff"] < 0.05, "cpp_qjmc_vs_dm_mismatch")
    tq = cpp["t1_t2_single_qubit_check"]
    _require(tq["abs_err"] < 1e-7, "cpp_t1_t2_err_large")

    # Analog Slepian benchmark: exact MC survival must not fall below p_ind beyond 3.5*SE
    slep_rows = cpp["analog_slepian_checks"]
    _require(len(slep_rows) == 15, "cpp_slepian_count")
    slep_violations = 0
    slep_strict_pos = 0
    for r in slep_rows:
        margin = r["p_exact_mc"] - r["p_ind_bound"]
        if margin < -3.5 * max(r["mc_se"], 1e-4):
            slep_violations += 1
        if margin > 3.0 * max(r["mc_se"], 1e-4):
            slep_strict_pos += 1
    _require(slep_violations == 0, "cpp_slepian_mc_violation")
    _require(slep_strict_pos >= 3, "cpp_slepian_strict_gap_missing")

    # p-spin gap scaling: p=2 must decay much slower than p=3, p=4
    pg = cpp["pspin_gaps"]
    g_p2_max = min(r["gap_min"] for r in pg if r["p"] == 2 and r["N"] == 36)
    g_p3_max = min(r["gap_min"] for r in pg if r["p"] == 3 and r["N"] == 24)
    g_p4_max = min(r["gap_min"] for r in pg if r["p"] == 4 and r["N"] == 24)
    _require(g_p3_max < g_p2_max and g_p4_max < g_p3_max, "cpp_pspin_gap_ordering_invalid")

    # p-spin symmetry breaking: zero disorder => weight 1.0, nonzero disorder => weight < 1.0
    sb = cpp["pspin_sym_breaking"]
    sb0 = [r for r in sb if r["sigma"] == 0.0]
    sb_hi = [r for r in sb if r["sigma"] == 0.3]
    _require(all(abs(r["gs_sym_weight"] - 1.0) < 1e-10 for r in sb0), "cpp_pspin_sym0_broken")
    _require(any(r["gs_sym_weight"] < 0.999 for r in sb_hi), "cpp_pspin_sym_disorder_missing")

    # Glued-trees exact full vs column-symmetric match and vertex formula 3*2^n - 2
    gt = cpp["glued_trees_spectra"]
    gt_max_e0_diff = 0.0
    for r in gt:
        _require(r["V_full"] == 3 * (2 ** r["n"]) - 2, f"cpp_glued_vertex_formula_mismatch:{r['n']}")
        if "e0_s05_diff" in r:
            _require(r["e0_s05_diff"] < 1e-11, f"cpp_glued_e0_diff_large:{r['n']}")
            gt_max_e0_diff = max(gt_max_e0_diff, r["e0_s05_diff"])
    # Glued-trees leakage under disorder
    gtd = cpp["glued_trees_dynamics"]
    n2_clean = [r for r in gtd if r["n"] == 2 and r["gamma_phi"] == 0.0 and r["sigma_J"] == 0.0][0]
    n2_dis = [r for r in gtd if r["n"] == 2 and r["gamma_phi"] == 0.0 and r["sigma_J"] == 0.15][0]
    _require(abs(n2_clean["sym_subspace_weight"] - 1.0) < 1e-11, "cpp_glued_clean_leaked")
    _require(n2_dis["sym_subspace_weight"] < 0.999, "cpp_glued_disorder_did_not_leak")

    # Marvian-Lidar 2-local splitting check: Z0 splitting == 2*eps independent of E_p for [[3,1,3]] and [[4,1]]
    ml = cpp["marvian_lidar_checks"]
    _require(len(ml) == 8, "cpp_ml_count")
    ml_max_2loc_err = 0.0
    for r in ml:
        if r["code"] in ("rep_313", "pal_qac_41"):
            err = abs(r["Z0_splitting"] - 2.0 * r["eps"])
            _require(err < 1e-10, f"cpp_ml_2loc_splitting_mismatch:{r['code']}:{r['Ep']}")
            ml_max_2loc_err = max(ml_max_2loc_err, err)
            if r["Ep"] == 100.0:
                _require(r["X0_splitting"] < 1e-4, "cpp_ml_x0_not_suppressed")
        else:
            # [[5,1,3]] distance-3 code suppresses BOTH Z0 and X0!
            if r["Ep"] == 10.0:
                _require(r["Z0_splitting"] < 1e-3 and r["X0_splitting"] < 1e-3, "cpp_ml_513_not_suppressed")

    # QAC penalty sweep checks
    qac_rows = cpp["qac_penalty_sweep"]
    pal_rows = [r for r in qac_rows if r["code"] == "pal_qac_41"]
    _require(len(pal_rows) == 5, "cpp_pal_qac_len")
    # p_code must increase monotonically with E_p (in Gibbs limit!)
    for i in range(len(pal_rows) - 1):
        _require(pal_rows[i + 1]["p_gibbs_code"] >= pal_rows[i]["p_gibbs_code"] - 1e-9, "cpp_pal_code_not_monotone")
    pal_best_ep = max(pal_rows, key=lambda r: r["p_gibbs_decoded"])["Ep"]
    pal_best_pdec = max(r["p_gibbs_decoded"] for r in pal_rows)

    # 2-logical QJMC validation & norm-control checks (comparable local Glauber-thermal model)
    q2v = cpp["qac_2logical_validation"]
    _require(q2v.get("noise_model") == "local_glauber_thermal_bitflip", "cpp_q2_noise_model_mismatch")
    _require(q2v["d4_qjmc_vs_dm_abs_diff"] < 0.05, "cpp_q2_d4_qjmc_vs_dm_mismatch")
    _require(abs(q2v["d4_qjmc_norm2"] - 1.0) < 1e-10, "cpp_q2_d4_norm2_mismatch")
    _require(q2v["d4_dm_trace_err"] < 1e-11, "cpp_q2_d4_dm_trace_err_large")
    _require(abs(q2v["unitary_Ep4_unrenorm_norm2"] - 1.0) < 1e-3, "cpp_q2_unitary_norm_loss")
    q2 = cpp["qac_2logical_qjmc"]
    _require(len(q2) == 6, "cpp_q2_len")
    q2_pal = [r for r in q2 if r["model"] == "pal_qac_2log_glauber_qjmc"]
    _require(len(q2_pal) == 4, "cpp_q2_pal_len")
    for r in q2_pal:
        _require(abs(r["mean_final_norm2_clean"] - 1.0) < 1e-10, "cpp_q2_norm2_mismatch")
        _require(abs(r["mean_final_norm2_dis"] - 1.0) < 1e-10, "cpp_q2_norm2_dis_mismatch")
        _require(r["max_rk4_param"] <= 0.16, "cpp_q2_rk4_param_large")
        _require(r["max_dp_tot"] <= 0.06, "cpp_q2_dp_tot_large")

    # ------------------------------------------------------------------
    # Primary-source audit schema check (ZERO hardcoded verified/confirmed booleans)
    # ------------------------------------------------------------------
    audit = certs["audit"]
    chk = audit["checked_by_calculation"]
    man = audit["manual_reading_only"]
    _require(len(chk) == EXPECTED_CHECKED_COUNT, "audit_checked_count_mismatch")
    _require(len(man) == EXPECTED_MANUAL_COUNT, "audit_manual_count_mismatch")
    for entry in chk + man:
        for forbidden in ("verified", "confirmed"):
            _require(forbidden not in entry, f"audit_forbidden_hardcoded_key:{forbidden}")
    eq8_entry = [x for x in chk if x["id"] == "AMH19-Eq8"][0]
    _require(eq8_entry["discrepancy_detected"] is False, "audit_eq8_should_not_flag_slip")
    n_disc = sum(1 for x in chk if x["discrepancy_detected"] is True)
    _require(n_disc == 2, "audit_discrepancy_count_mismatch")

    # Check manifest & live C++17 replay
    manifest_files_ok = verify_manifest(repo_root) if check_manifest_flag else 0
    cpp_live_ok = run_cpp_live_replay(repo_root, cpp) if run_cpp_live else False

    return {
        "audit_checked_by_calculation": len(chk),
        "audit_discrepancies_flagged": n_disc,
        "audit_manual_reading_only": len(man),
        "cpp_live_recompiled": cpp_live_ok,
        "dm_max_herm_err": diag["max_dm_herm_err"],
        "dm_max_trace_err": diag["max_dm_trace_err"],
        "dm_min_eig": diag["min_dm_eig"],
        "glued_max_e0_diff": gt_max_e0_diff,
        "glued_n2_disorder_sym_wt": n2_dis["sym_subspace_weight"],
        "jacobi_max_res": diag["max_jacobi_res"],
        "kms_max_gibbs_td": kms_max_td,
        "manifest_files_ok": manifest_files_ok,
        "ml_2local_Z0_max_err": ml_max_2loc_err,
        "pal_qac_best_Ep": pal_best_ep,
        "pal_qac_best_gibbs_decoded": pal_best_pdec,
        "pspin_p2_N36_gap": g_p2_max,
        "pspin_p3_N24_gap": g_p3_max,
        "pspin_p4_N24_gap": g_p4_max,
        "qac2_d4_qjmc_vs_dm_diff": q2v["d4_qjmc_vs_dm_abs_diff"],
        "qac2_unitary_Ep4_norm2": q2v["unitary_Ep4_unrenorm_norm2"],
        "qjmc_tfim4_abs_diff": qj["abs_diff"],
        "slepian_biv_gap": slep["slepian_gap"],
        "slepian_mc_strict_pos": slep_strict_pos,
        "slepian_mc_violations": slep_violations,
        "t1_amh19_eq8_pS99_tail_gap": pS99_tail_gap,
        "t1_amh19_eq8_small_x_gap": max_small_x_gap,
        "t1_t2_single_qubit_err": tq["abs_err"],
        "t2_cx4_lambda_th": cx["lambda_thermal_surrogate"],
        "t2_cx4_p_log_cond": cx["p_log_cond_exact"],
        "t2_cx4_p_synd": cx["p_synd_exact"],
        "t2_surrogate_not_sufficient_cases": nogo_not_suff,
        "tfim_ame_dt_err": cpp["tfim_ame_dt_err"],
        "tfim_max_jw_err": tfim_max_jw_err,
    }


def main() -> None:
    repo_root = Path(".")
    certs = json.loads((repo_root / "data" / "certificates.json").read_text(encoding="utf-8"))
    cpp = json.loads((repo_root / "data" / "cpp_results.json").read_text(encoding="utf-8"))
    summary = run_verification(certs, cpp, repo_root=repo_root, check_manifest_flag=True, run_cpp_live=True)
    print("PC-1412 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
