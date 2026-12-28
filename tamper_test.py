#!/usr/bin/env python3
"""26 adversarial tamper tests for Physics Commons PC-1412 verify.py.

Every test mutates an in-memory copy (or temporary repo copy for manifest tests)
and asserts that verify.py rejects it with the EXACT expected error substring.
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Optimized Python (-O / -OO) is refused")

import copy
import json
import shutil
import tempfile
from pathlib import Path

import verify as V


def expect_reject(name: str, fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        msg = str(exc)
        if substr not in msg:
            raise AssertionError(f"[{name}] wrong error: expected {substr!r}, got {msg!r}") from exc
        print(f"  REJECTED OK [{name}] -> {msg}")
        return
    raise AssertionError(f"[{name}] unexpectedly PASSED (expected {substr!r})")


def main() -> None:
    repo = Path(".")
    certs0 = json.loads((repo / "data" / "certificates.json").read_text(encoding="utf-8"))
    cpp0 = json.loads((repo / "data" / "cpp_results.json").read_text(encoding="utf-8"))

    def run_mem(c, p):
        return V.run_verification(c, p, repo_root=repo, check_manifest_flag=False, run_cpp_live=False)

    tests = []

    def add(name, mutator, substr, is_cpp=False):
        def fn():
            c = copy.deepcopy(certs0)
            p = copy.deepcopy(cpp0)
            mutator(p if is_cpp else c)
            run_mem(c, p)
        tests.append((name, fn, substr))

    # 1-8: Theorem 1 mutations
    add("certs_schema", lambda c: c.__setitem__("schema", "bad"), "certs_schema_mismatch")
    add("t1_pair_var", lambda c: c["theorem1"].__setitem__("pair_variance_sympy", "2*sigma**2*(W+D)"), "t1_pair_variance_invalid")
    add("t1_pz_bad", lambda c: c["theorem1"]["p_z_arb80"]["1"].__setitem__("p_z", 0.2), "t1_pz_mismatch:1")
    add("t1_eq8_exact", lambda c: c["theorem1"]["amh19_eq8_audit"][0].__setitem__("z2_exact_eq67", 99.0), "t1_eq8_exact_mismatch")
    add("t1_eq8_decomp", lambda c: c["theorem1"]["amh19_eq8_audit"][1].__setitem__("eq8_minus_asym", 0.5), "t1_eq8_decomp_mismatch")
    add("t1_slepian_flip", lambda c: c["theorem1"]["slepian_bivariate_rho_1_3"].__setitem__("p_biv_exact", 0.1), "t1_slepian_p_biv_mismatch")
    add("t1_flux_nonmono", lambda c: c["theorem1"]["flux_noise_table"][1].__setitem__("var_alpha_1", 1e-9), "t1_flux_alpha1_not_growing")
    add("t1_flux_delta", lambda c: c["theorem1"]["flux_noise_table"][2].__setitem__("var_alpha_1", 0.0021), "t1_flux_alpha1_delta_mismatch")

    # 9-14: Theorem 2 mutations
    add("t2_ep_min", lambda c: c["theorem2"]["penalty_nogo_cases"][0].__setitem__("Ep_min_exact", 0.1), "t2_ep_min_mismatch")
    add("t2_ep_star", lambda c: c["theorem2"]["penalty_nogo_cases"][0].__setitem__("Ep_th_star", 9.9), "t2_ep_th_star_mismatch")
    add("t2_surrogate_flag", lambda c: c["theorem2"]["penalty_nogo_cases"][0].__setitem__("surrogate_thermal_sufficient", False), "t2_surrogate_thermal_flag_mismatch")
    add("t2_cx4_counterexample", lambda c: c["theorem2"]["surrogate_counterexample_4spin"].__setitem__("p_synd_exact", 0.03), "t2_cx4_psyn_mismatch")
    add("t2_val16_eq5", lambda c: c["theorem2"]["val16_eq5_audit"].__setitem__("printed_F_m1", -4.0), "t2_val16_eq5_m1_mismatch")
    add("t2_qac41_gap", lambda c: c["theorem2"].__setitem__("qac_41_gap_anc", "4*E_p"), "t2_qac41_gapa_mismatch")

    # 15-17: Theorem 3 & audit mutations
    add("t3_kms_err", lambda c: c["theorem3"].__setitem__("kms_detailed_balance_err", 1e-5), "t3_kms_err_large")
    add("audit_hardcoded_verified", lambda c: c["audit"]["manual_reading_only"][0].__setitem__("verified", True), "audit_forbidden_hardcoded_key:verified")
    add("audit_disc_count", lambda c: c["audit"]["checked_by_calculation"][0].__setitem__("discrepancy_detected", True), "audit_discrepancy_count_mismatch")

    # 18-23: Theorem 4 C++ mutations
    add("cpp_dm_trace", lambda p: p["diagnostics"].__setitem__("max_dm_trace_err", 1e-3), "cpp_dm_trace_err_large", is_cpp=True)
    add("cpp_tfim_gap", lambda p: p["tfim_gaps"][0].__setitem__("gap_full", 1.23), "cpp_tfim_full_gap_mismatch:4", is_cpp=True)
    add("cpp_glued_vtx", lambda p: p["glued_trees_spectra"][0].__setitem__("V_full", 99), "cpp_glued_vertex_formula_mismatch:2", is_cpp=True)
    add("cpp_ml_split", lambda p: p["marvian_lidar_checks"][0].__setitem__("Z0_splitting", 0.01), "cpp_ml_2loc_splitting_mismatch:rep_313:1", is_cpp=True)
    add("q2_unitary_norm_loss", lambda p: p["qac_2logical_validation"].__setitem__("unitary_Ep4_unrenorm_norm2", 0.32), "cpp_q2_unitary_norm_loss", is_cpp=True)
    add("q2_pal_norm2_drift", lambda p: p["qac_2logical_qjmc"][-1].__setitem__("mean_final_norm2_clean", 0.32), "cpp_q2_norm2_mismatch", is_cpp=True)

    # 24-26: Manifest tamper tests (in temporary directory copy)
    def copy_repo_to(td: Path) -> Path:
        dst = td / "repo"
        shutil.copytree(repo, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
        return dst

    def test_manifest_sha():
        with tempfile.TemporaryDirectory() as td:
            d = copy_repo_to(Path(td))
            p = d / "README.md"
            raw = p.read_bytes()
            p.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            V.verify_manifest(d)

    def test_manifest_missing():
        with tempfile.TemporaryDirectory() as td:
            d = copy_repo_to(Path(td))
            (d / "sources.md").unlink()
            V.verify_manifest(d)

    def test_manifest_extra():
        with tempfile.TemporaryDirectory() as td:
            d = copy_repo_to(Path(td))
            (d / "rogue.txt").write_text("extra\n", encoding="utf-8")
            V.verify_manifest(d)

    tests.append(("manifest_sha256", test_manifest_sha, "manifest_sha256_mismatch:README.md"))
    tests.append(("manifest_missing", test_manifest_missing, "manifest_missing_file:sources.md"))
    tests.append(("manifest_extra", test_manifest_extra, "manifest_extra_file:rogue.txt"))

    assert len(tests) == 26, f"Expected 26 tests, got {len(tests)}"
    for name, fn, substr in tests:
        expect_reject(name, fn, substr)
    print(f"TAMPER_TESTS_REJECTED={len(tests)}/{len(tests)}")


if __name__ == "__main__":
    main()
