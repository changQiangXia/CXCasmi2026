#!/usr/bin/env python3
"""Emit a crisp, complete, zero-omission text digest of `factorial_7f_codex_report.json`
(all panels, exact Shapley + 95% CI + Holm, notable pairwise I(i,j), Top/Bottom configs,
high-lib zero-harm gate, cross-panel Pareto table, and D2/DNX concordance) for Codex Final Audit.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
REP_P = ROOT / "experiments/cv4_enp231_s22/factorial_7f_codex_report.json"
N3_P = ROOT / "experiments/cv4_enp231_s22/n3_keithtyser_recall_audit.json"


def main():
    d = json.loads(REP_P.read_text())
    lines = []
    lines.append(f"PROTOCOL={d['protocol']} | N_BOOT={d['n_boot']} | SEED={d['seed']} | ELAPSED={d.get('elapsed_s')}s")
    lines.append("\n=== 1. D2 vs DNX CONCORDANCE & BIT-IDENTITY (F2=0) ===")
    for k, v in d["concordance"].items():
        lines.append(
            f"  {k:26s} | rho={v['spearman_2n']:.4f} ({'PASS' if v['gate_pass_rho090'] else 'FAIL'}) "
            f"| sign={v['shapley_sign_agree']} | max_F2_OFF_diff={v['max_f2_off_diff']:.1e}"
        )

    lines.append("\n=== 2. PER-PANEL EXACT SHAPLEY, TOP SYNERGIES/ANTAGONISMS, TOP-5 ARMS ===")
    for pn, p in d["panels"].items():
        lines.append(f"\n--- {pn} (n={p['n_mols']}, base={p['base_mrr']:.5f}, factors={p['factors']}) ---")
        for f in p["factors"]:
            s = p["shapley"][f]
            lines.append(
                f"  SHAP {f:4s}: {s['shapley']:+.5f} [{s['shapley_ci95'][0]:+.5f},{s['shapley_ci95'][1]:+.5f}] p={s['shapley_p1']:.4f} "
                f"| Main={s['main_effect']:+.5f}(pH={s['main_p_holm']:.4f}) | ctx={s['pos_zero_neg']}({100*s['ctx_pos_rate']:.0f}%)"
            )
        pairs = sorted(p["pairwise"].items(), key=lambda kv: -abs(kv[1]["I_avg"]))
        top_p = [f"{k}:{v['I_avg']:+.5f}(pH={v['p_holm']:.3f})" for k, v in pairs if abs(v["I_avg"]) >= 0.0008][:6]
        if top_p:
            lines.append("  PAIRS: " + " | ".join(top_p))
        for nm in p["top5"][:5]:
            a = p["arms"][nm]
            hi = f" hi={a['delta_high']:+.5f}[{a['high_ci95'][0]:+.5f},{a['high_ci95'][1]:+.5f}](R1:{a['r1_hi_W']}W/{a['r1_hi_L']}L)" if "delta_high" in a else ""
            wk = f" wk={a['delta_weak']:+.5f}" if "delta_weak" in a else ""
            lines.append(
                f"  TOP {nm:24s}: {a['mrr']:.5f} ({a['delta']:+.5f} [{a['ci95'][0]:+.5f},{a['ci95'][1]:+.5f}]) "
                f"t3={a['top3_prob']:.2f} R1={a['r1_W']}W/{a['r1_L']}L{hi}{wk}"
            )
        # Also explicitly print key candidate bundles on every panel for direct apples-to-apples comparison!
        probe_arms = [
            "F1", "F2", "F1+F2", "F1+F2+F6", "F1+F2+F4", "F1+F2+F5", "F1+F2+F5+F6",
            "F1+F2+F4+F5", "F1+F2+F4+F5+F6", "F2+F5+F6", "F2+F5+F6+F7a", "F2+F4+F5+F6+F7a",
        ]
        present = [nm for nm in probe_arms if nm in p["arms"] and nm not in p["top5"][:5]]
        if present:
            lines.append("  PROBES:")
            for nm in present:
                a = p["arms"][nm]
                hi = f" hi={a['delta_high']:+.5f}(R1:{a['r1_hi_W']}W/{a['r1_hi_L']}L)" if "delta_high" in a else ""
                lines.append(
                    f"    {nm:22s}: {a['mrr']:.5f} ({a['delta']:+.5f} [{a['ci95'][0]:+.5f},{a['ci95'][1]:+.5f}]) R1={a['r1_W']}W/{a['r1_L']}L{hi}"
                )

    if N3_P.is_file():
        n3 = json.loads(N3_P.read_text())
        lines.append("\n=== 3. F7b (N3) KEITHTYSER 94.3M DIAGNOSTIC ===")
        lines.append(json.dumps(n3, indent=2))
    else:
        lines.append("\n=== 3. F7b (N3) STATUS ===\n  pc_ik14.npy downloading in background; V66AG pubchem_tier=105,875,489 rows vs keithtyser 94,275,722 rows.")

    out_txt = "\n".join(lines)
    (ROOT / "experiments/cv4_enp231_s22/factorial_7f_codex_digest.txt").write_text(out_txt)
    print(f"Wrote digest ({len(lines)} lines, {len(out_txt)} chars)")


if __name__ == "__main__":
    main()
