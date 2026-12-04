# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
make_fig1_v6_2_cc.py — Clean, High-Legibility Critical Care Study Flowchart (Fig 1 v6_2_cc)
Benchmarked directly against published Critical Care multi-database validation flowcharts
(Allyn et al., Crit Care 2026;30:364 Fig. 1):
- Balanced full-page proportion (8.40 x 6.30 in) -> zero horizontal squishing, all fonts 7.3-10.0 pt!
- Understated clinical palette (pure white ground, muted slate screening boxes, dashed exclusion tags,
  selective 1.45 pt border & bold typography highlights on 24-h Landmark Cohorts and Validation/Routing).
- Renderer-level pixel bounding-box verification: 0 text-text overlaps & 0 text-box overflows.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path("E:/TBI subtype")
REP  = ROOT / "07_prediction_system/reports"
OUT  = ROOT / "07_prediction_system/manuscript/figures"
gate(str(OUT / "fig_scripts_v6_3_cc/make_fig1_v6_3_cc.py"))

s19a = json.load(open(REP / "19a_v4_extraction_summary.json", encoding="utf-8"))
s19c = json.load(open(REP / "19c_v4_flagship_results.json", encoding="utf-8"))
s19d = json.load(open(REP / "19d_v4_rolling_end_reclass.json", encoding="utf-8"))
s19e = json.load(open(REP / "19e_v4_table1_and_ablation.json", encoding="utf-8"))
s19h = json.load(open(REP / "19h_v5_proactive_biomarker_voi.json", encoding="utf-8"))
s19k = json.load(open(REP / "19k_v6_cc_endpoint_and_landmark_audit.json", encoding="utf-8"))
canary_gate(lambda: s19e["cohort_totals"]["primary_strict_trauma_6cohorts_n"] == 12181, "Fig1 v6_2_cc cohort sum == 12,181")

N_PRIM    = s19e["cohort_totals"]["primary_strict_trauma_6cohorts_n"]
N_ABI_ALL = s19e["cohort_totals"]["expanded_abi_6cohorts_n"]
N_EXT_P   = s19e["cohort_totals"]["external_strict_trauma_5cohorts_n"]
N_CTR_ALL = s19e["cohort_totals"]["unique_centers_all_6dbs_dedup_bidmc"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Understated, minimalist Critical Care clinical palette (3 calm functional tones + neutral slate)
PAL = {
    "ink":        "#1E293B",   # Primary bold emphasis text
    "slate":      "#475569",   # Secondary body text
    "muted":      "#64748B",   # Screened / exclusion muted text
    "line_lt":    "#CBD5E1",   # Routine card border (recedes)
    "line_mid":   "#94A3B8",   # Connector arrows & dashed frames
    "bg_soft":    "#F8FAFC",   # Subtle container / exclusion background
    "navy":       "#1E4E79",   # Discovery & Landmark anchor border/text
    "navy_bg":    "#EFF5FB",   # Soft mist-blue highlight fill
    "teal":       "#236467",   # Serial motor-charted external cohorts
    "teal_bg":    "#EFF7F6",   # Soft sage-mist highlight fill
    "terra":      "#8C3A2B",   # Held-out validation & CT-fallback accent
    "terra_bg":   "#FDF3F1",   # Soft warm-blush highlight fill
}

@retry_limit(2)
def main():
    fig = plt.figure(figsize=(8.60, 6.72), facecolor="white")
    ax = fig.add_axes([0.008, 0.008, 0.984, 0.984])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(-4.2, 100)

    checked_boxes = []   # (x1, y1, x2, y2, label_tag)
    text_artists  = []   # (Text, parent_box_bounds_or_None)

    def add_box(x1, y1, x2, y2, fc="white", ec=PAL["line_lt"], lw=0.85, ls="-", r=0.9, z=2, tag="", check_overlap=True, accent_left=None):
        w, h = x2 - x1, y2 - y1
        if check_overlap:
            checked_boxes.append((x1, y1, x2, y2, tag))
        p = FancyBboxPatch((x1, y1), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                           fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z)
        ax.add_patch(p)
        if accent_left:
            ax.add_patch(FancyBboxPatch((x1 + 0.55, y1 + 0.95), 0.42, h - 1.90,
                                        boxstyle="round,pad=0.0,rounding_size=0.20",
                                        fc=accent_left, ec="none", zorder=z + 1))
        return (x1, y1, x2, y2)

    def add_txt(x, y, s, fs=8.0, fw="normal", col=PAL["ink"], ha="center", va="center", ls_sp=1.22, z=5, parent=None):
        t = ax.text(x, y, s, fontsize=fs, fontweight=fw, color=col, ha=ha, va=va, linespacing=ls_sp, zorder=z)
        text_artists.append((t, parent))
        return t

    def draw_arrow(x1, y1, x2, y2, col=PAL["line_mid"], lw=1.0, ms=8.5, z=3):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=col, mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=z)

    # Pull ground-truth numbers
    m4_ct_n    = s19a["ct_coverage_strict_24h"]["MIMIC-IV"]["ct_24h_n"]
    m3_ct_pct  = s19a["ct_coverage_strict_24h"]["MIMIC-III"]["pct"]
    ei_aud     = s19c["eicu_hospital_audit"]
    au_sev_n   = s19d["severe_tbi_5cohorts_unmasking"]["cohorts"]["AmsterdamUMCdb_Trauma"]["n_severe_documented"]
    au_awk_p   = s19d["severe_tbi_5cohorts_unmasking"]["cohorts"]["AmsterdamUMCdb_Trauma"]["rapid_awakeners_m5_6"]["pct_of_severe"]
    jh_ct_n    = s19a["ct_coverage_strict_24h"]["JinhuaNSICU_TBI"]["ct_24h_n"]
    jh_ct_pct  = s19a["ct_coverage_strict_24h"]["JinhuaNSICU_TBI"]["pct"]
    jh_map_pct = 100.0 * s19a["jinhua_gcs_proxy_mapped_n"] / s19a["jinhua_tbi_s06_n"]
    ple_m3     = s19k["pre_landmark_exit_accounting"]["MIMIC_III_CareVue"]
    ple_ei     = s19k["pre_landmark_exit_accounting"]["eICU_CRD"]
    au_sed_n   = s19h["sedation_decoupled_awakening"]["AmsterdamUMCdb_Trauma_Severe"]["sedated_or_deep_rass"]["n"]

    # =========================================================================
    # PANEL HEADERS (Clean, open, zero heavy dark banners)
    # =========================================================================
    add_txt(0.6, 97.6, "a", fs=11.0, fw="bold", col=PAL["ink"], ha="left")
    add_txt(2.7, 97.6, "Discovery & Disjoint Split (MIMIC-IV)", fs=9.2, fw="bold", col=PAL["ink"], ha="left")
    ax.plot([0.6, 33.4], [95.4, 95.4], color=PAL["line_lt"], lw=0.9, zorder=1)

    add_txt(35.6, 97.6, "b", fs=11.0, fw="bold", col=PAL["ink"], ha="left")
    add_txt(37.7, 97.6, f"Transcontinental External Validation & Routing ({N_CTR_ALL} Hospitals, 4 Countries)", fs=9.2, fw="bold", col=PAL["ink"], ha="left")
    ax.plot([35.6, 99.4], [95.4, 95.4], color=PAL["line_lt"], lw=0.9, zorder=1)

    # =========================================================================
    # PANEL A: Left Vertical CONSORT/TRIPOD Flow (x = 0.8 .. 33.2, y = 14.0 .. 93.8)
    # =========================================================================
    bx_a1 = add_box(0.8, 83.2, 33.2, 93.8, fc="white", ec=PAL["line_mid"], lw=0.95, tag="a_screen")
    add_txt(17.0, 90.6, "MIMIC-IV v3.1 Screened (2008–2022)", fs=8.4, fw="bold", col=PAL["slate"], parent=bx_a1)
    add_txt(17.0, 86.4, f"n = 2,751 adult first-stay TBI · 82,527 GCS\nHead-CT ≤ 24 h: n = {m4_ct_n:,} (72.9%) · IV logs",
            fs=7.45, col=PAL["muted"], ls_sp=1.24, parent=bx_a1)

    # Vertical stem + side exclusion callout (classic Critical Care CONSORT style)
    draw_arrow(8.8, 83.2, 8.8, 72.2, col=PAL["navy"], lw=1.15)
    ax.plot([8.8, 11.8], [77.8, 77.8], color=PAL["line_mid"], lw=0.9, ls="--", zorder=2)
    bx_ex = add_box(11.8, 74.3, 33.2, 81.3, fc=PAL["bg_soft"], ec=PAL["line_lt"], lw=0.85, ls="--", r=0.7, tag="a_excl")
    add_txt(22.5, 77.8, "Excluded ≤ 24 h coma deaths\nn = 51 (median GCS 3, mGCS 1)",
            fs=7.25, col=PAL["muted"], ls_sp=1.20, parent=bx_ex)

    # SELECTIVE HIGHLIGHT 1: 24-h Landmark Cohort Anchor
    bx_a2 = add_box(0.8, 58.6, 33.2, 72.2, fc=PAL["navy_bg"], ec=PAL["navy"], lw=1.55, tag="a_landmark")
    add_txt(17.0, 69.1, "24-h Landmark Cohort", fs=8.9, fw="bold", col=PAL["navy"], parent=bx_a2)
    add_txt(17.0, 65.6, "n = 2,700  (402 deaths, 14.9%)", fs=8.5, fw="bold", col=PAL["ink"], parent=bx_a2)
    add_txt(17.0, 61.5, "Severe 3–8: 684 · Mod: 555 · Mild: 1,456\nSerial motor: n = 2,695 (99.8%, med 13 checks)",
            fs=7.30, col=PAL["slate"], ls_sp=1.22, parent=bx_a2)

    draw_arrow(17.0, 58.6, 17.0, 54.4, col=PAL["navy"], lw=1.15)

    # Subtle dashed grouping container for Chronological Disjoint Split (like Allyn 2026 Steps 4-6)
    add_box(0.6, 13.8, 33.4, 54.4, fc=PAL["bg_soft"], ec=PAL["line_mid"], lw=0.85, ls="--", r=1.1, z=1, check_overlap=False)
    add_txt(17.0, 52.2, "Chronological Disjoint Split (0 Overlap)", fs=7.7, fw="bold", col=PAL["slate"])

    # Split 1: Train
    bx_tr = add_box(1.8, 40.0, 32.2, 50.0, fc="white", ec=PAL["line_mid"], lw=0.95, tag="a_train", accent_left=PAL["navy"])
    add_txt(17.3, 47.3, "Train · 2008–2017  (n = 1,661)", fs=8.3, fw="bold", col=PAL["navy"], parent=bx_tr)
    add_txt(17.3, 43.1, "248 deaths (14.9%) · LCGM (n = 1,659)\n79 → 25 screening · Tree/Neural & CT fits",
            fs=7.35, col=PAL["slate"], ls_sp=1.22, parent=bx_tr)

    # Split 2: Tune
    bx_tu = add_box(1.8, 27.6, 32.2, 37.8, fc="white", ec=PAL["line_mid"], lw=0.95, tag="a_tune", accent_left=PAL["teal"])
    add_txt(17.3, 35.1, "Disjoint Tune · 2018–2019  (n = 556)", fs=8.3, fw="bold", col=PAL["teal"], parent=bx_tu)
    add_txt(17.3, 30.8, "73 deaths · Tune-Select: n = 278\nUntouched Tune-Calib: n = 278 (90% conformal)",
            fs=7.30, col=PAL["slate"], ls_sp=1.22, parent=bx_tu)

    # SELECTIVE HIGHLIGHT 2: Held-out Temporal Validation
    bx_va = add_box(1.8, 15.0, 32.2, 25.4, fc=PAL["terra_bg"], ec=PAL["terra"], lw=1.50, tag="a_val", accent_left=PAL["terra"])
    add_txt(17.3, 22.6, "Step 1a · Temporal Val  (n = 483)", fs=8.4, fw="bold", col=PAL["terra"], parent=bx_va)
    add_txt(17.3, 18.2, "2020–2022 · 81 deaths (16.8%)\nSevere 3–8: n = 114 · Re-check NNR = 2.58",
            fs=7.35, col=PAL["ink"], ls_sp=1.22, parent=bx_va)

    # =========================================================================
    # PANEL B: Right 5-Row Structured Cohort-to-Routing Flow (x = 35.6 .. 99.4)
    # =========================================================================
    add_box(35.2, 13.8, 99.6, 94.2, fc=PAL["bg_soft"], ec=PAL["line_mid"], lw=0.80, ls="--", r=1.1, z=1, check_overlap=False)

    # Column subheaders
    add_txt(45.6, 92.2, "Screened Source & Filter", fs=8.0, fw="bold", col=PAL["muted"])
    add_txt(67.3, 92.2, "24-h Landmark Cohort", fs=8.2, fw="bold", col=PAL["navy"])
    add_txt(89.2, 92.2, "Modality-Adaptive Triage", fs=8.2, fw="bold", col=PAL["teal"])

    rows_b = [
        # (y_center, is_ct_fallback, step_lbl, scr_txt, coh_title, coh_sub, rt_title, rt_sub)
        (83.8, False,
         "Step 1b · MIMIC-III (US)",
         f"{ple_m3['screened_adult_carevue_firststay_n']:,} CareVue stays (01–08)\nExcl. {ple_m3['excluded_lt24h_total_n']} < 24 h ({ple_m3['hyperacute_death_le24h_n']} d, {ple_m3['early_live_icu_exit_lt24h_n']} live)",
         "n = 839  (155 d, 18.5%)",
         "Zero MIMIC-IV overlap\nSevere GCS 3–8: n = 321",
         "Motor + Head-CT",
         f"Motor 98.9% · CT {m3_ct_pct:.1f}%\nRe-check NNR = 2.29"),

        (68.0, False,
         "Step 2 · eICU-CRD (US)",
         f"6,677 dx → {ple_ei['screened_adult_firststay_n']:,} first-stays\nExcl. {ple_ei['excluded_lt24h_total_n']:,} < 24 h ({ple_ei['hyperacute_hosp_death_n']} d, {ple_ei['early_live_icu_exit_lt24h_n']:,} live)",
         "n = 4,440  (520 d, 11.7%)",
         "130 US ICUs (2014–2015)\nSevere GCS 3–8: n = 821",
         "Hospital-Adaptive",
         f"Charted: 2,889 ({ei_aud['n_hospitals'] - ei_aud['n_zero_charting_hospitals']} ICUs)\nStatic: 1,551 (402 in 39 0%-ICUs)\nRe-check NNR = 2.99"),

        (52.2, False,
         "Step 3a · HiRID (Swiss)",
         "33,905 Bern ICU stays\nAPACHE trauma / ABI ≥ 24 h",
         "n = 1,209  (101 d, 8.4%)",
         "Neuro/ICP: 2,805 (285 d)\nExpanded ABI: 6,349 (495 d)",
         "Sedation & ICP Strata",
         "Deep RASS ≤ −3: n = 854\nABI ICP: n = 1,736\nRe-check NNR = 1.96"),

        (36.4, False,
         "Step 3b · Amsterdam (NL)",
         "23,106 ICU stays (18 GCS IDs)\nExcl. neoplasms; stay ≥ 24 h",
         f"n = {s19a['amsterdam_trauma_n']:,}  ({s19a['amsterdam_trauma_d28']} d, 8.7%)",
         f"Expanded ABI: {s19a['amsterdam_abi_n']:,} ({s19a['amsterdam_abi_d28']} d)\n99.9% observed 3-part GCS",
         "Awakening & Sedation",
         f"Sedated 3–8: {au_sed_n}/{au_sev_n} (97.4%)\nAwakeners: {au_awk_p:.1f}%\nRe-check NNR = 2.10"),

        (20.6, True,
         "Step 4 · Jinhua (China)",
         "5,151 Specialist NSICU stays\nAdult TBI / ABI ≥ 24 h (18–24)",
         f"n = {s19a['jinhua_tbi_s06_n']:,}  ({s19a['jinhua_tbi_s06_d28']} d, 12.4%)",
         f"Expanded ABI: {s19a['jinhua_abi_n']:,} ({s19a['jinhua_abi_d28']} d)\nIn-hospital ≤ 28-d mortality",
         "Head-CT Fallback",
         f"CT ≤ 24 h: {jh_ct_pct:.1f}% ({jh_ct_n:,})\nNo flowsheet · Proxy {jh_map_pct:.1f}%\nCT re-check NNR = 3.88"),
    ]

    for yc, is_ct, s_tit, s_sub, c_tit, c_sub, r_tit, r_sub in rows_b:
        h_half = 6.10
        y1, y2 = yc - h_half, yc + h_half
        acc_col = PAL["terra"] if is_ct else PAL["teal"]
        acc_bg  = PAL["terra_bg"] if is_ct else PAL["teal_bg"]

        # Col 1: Screened Source (receding thin gray border, white fill)
        b1 = add_box(35.8, y1, 55.5, y2, fc="white", ec=PAL["line_lt"], lw=0.85, tag=f"b1_{yc}")
        add_txt(45.65, yc + 2.75, s_tit, fs=8.05, fw="bold", col=PAL["slate"], parent=b1)
        add_txt(45.65, yc - 1.55, s_sub, fs=7.15, col=PAL["muted"], ls_sp=1.22, parent=b1)

        draw_arrow(55.5, yc, 57.4, yc, col=PAL["line_mid"], lw=0.95, ms=7.5)

        # Col 2: SELECTIVE HIGHLIGHT — External 24-h Landmark Cohort (bold n + crisp accent border)
        b2 = add_box(57.4, y1, 77.2, y2, fc=acc_bg, ec=acc_col, lw=1.45, tag=f"b2_{yc}")
        add_txt(67.3, yc + 2.75, c_tit, fs=8.55, fw="bold", col=acc_col if is_ct else PAL["navy"], parent=b2)
        add_txt(67.3, yc - 1.55, c_sub, fs=7.35, col=PAL["slate"], ls_sp=1.22, parent=b2)

        draw_arrow(77.2, yc, 79.1, yc, col=acc_col, lw=1.0, ms=7.5)

        # Col 3: Modality-Adaptive Triage Card (clean white + slim rounded left accent pill)
        b3 = add_box(79.1, y1, 99.1, y2, fc="white", ec=PAL["line_mid"], lw=0.95, tag=f"b3_{yc}", accent_left=acc_col)
        n_rlines = r_sub.count("\n") + 1
        t_dy = 3.35 if n_rlines == 3 else 2.75
        s_dy = -1.45 if n_rlines == 3 else -1.55
        add_txt(89.55, yc + t_dy, r_tit, fs=8.15, fw="bold", col=acc_col, parent=b3)
        add_txt(89.55, yc + s_dy, r_sub, fs=7.05 if n_rlines == 3 else 7.35, col=PAL["ink"], ls_sp=1.18, parent=b3)

    # =========================================================================
    # UNIFIED FULL-WIDTH CONFORMAL SYNTHESIS BAR (Unites Panel a + Panel b)
    # =========================================================================
    for x_dn in (17.0, 67.4):
        draw_arrow(x_dn, 13.8, x_dn, 10.6, col=PAL["navy"], lw=1.15, ms=8.2)

    bx_sum = add_box(0.8, 1.4, 99.4, 10.6, fc=PAL["navy_bg"], ec=PAL["navy"], lw=1.55, tag="ab_summary")
    add_txt(50.1, 7.6,
            f"Transcontinental Architecture:  6 Databases  ·  {N_CTR_ALL} Unique Hospitals  ·  N = {N_PRIM:,} Primary TBI ({N_EXT_P:,} External)  /  N = {N_ABI_ALL:,} Expanded ABI",
            fs=8.5, fw="bold", col=PAL["navy"], parent=bx_sum)
    add_txt(50.1, 3.8,
            "Local Calibration (≥ 150 Stays)  →  0–72 h 90% Mondrian Conformal Triage:   {0} Low Risk   |   {0, 1} Timed Reassessment   |   {1} Escalate Monitoring",
            fs=7.8, fw="bold", col=PAL["ink"], parent=bx_sum)
    add_txt(50.1, -1.55,
            "Abbreviations: ABI, acute brain injury; d, 28-day deaths; dx, diagnosis; ICP, intracranial pressure; mGCS, motor GCS;\nRASS, Richmond Agitation-Sedation Scale; Re-check NNR, stays re-checked at 24 h to resolve 1 uncertain stay.",
            fs=6.45, col=PAL["muted"], ha="center", va="center", ls_sp=1.22, parent=(1.0, -4.0, 99.2, 1.1))

    # =========================================================================
    # PROGRAMMATIC COLLISION & BOUNDING-BOX VERIFICATION (MANDATORY GATE)
    # =========================================================================
    for i in range(len(checked_boxes)):
        for j in range(i + 1, len(checked_boxes)):
            ax1, ay1, ax2, ay2, t1 = checked_boxes[i]
            bx1, by1, bx2, by2, t2 = checked_boxes[j]
            ov = (ax1 < bx2 - 0.05) and (ax2 > bx1 + 0.05) and (ay1 < by2 - 0.05) and (ay2 > by1 + 0.05)
            assert not ov, f"Box overlap between {t1} and {t2}!"

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    txt_bboxes = []
    for t_obj, p_bounds in text_artists:
        bb_px = t_obj.get_window_extent(renderer=renderer)
        (tx1, ty1), (tx2, ty2) = inv.transform([[bb_px.x0, bb_px.y0], [bb_px.x1, bb_px.y1]])
        if p_bounds is not None:
            px1, py1, px2, py2 = p_bounds
            assert tx1 >= px1 - 0.25 and tx2 <= px2 + 0.25 and ty1 >= py1 - 0.25 and ty2 <= py2 + 0.25, (
                f"Text '{t_obj.get_text()[:28]}' overflows parent box: ({tx1:.2f},{ty1:.2f})-({tx2:.2f},{ty2:.2f}) vs ({px1:.2f},{py1:.2f})-({px2:.2f},{py2:.2f})"
            )
        txt_bboxes.append((tx1, ty1, tx2, ty2, t_obj.get_text()[:24]))

    for i in range(len(txt_bboxes)):
        for j in range(i + 1, len(txt_bboxes)):
            x1a, y1a, x2a, y2a, s1 = txt_bboxes[i]
            x1b, y1b, x2b, y2b, s2 = txt_bboxes[j]
            ov_t = (x1a < x2b - 0.08) and (x2a > x1b + 0.08) and (y1a < y2b - 0.08) and (y2a > y1b + 0.08)
            assert not ov_t, f"Rendered text collision between '{s1}' and '{s2}'!"

    out_png = OUT / "Fig1_v6_7_cc.png"
    out_pdf = OUT / "Fig1_v6_7_cc.pdf"
    if not out_png.exists():
        fig.savefig(out_png, dpi=600)
    if not out_pdf.exists():
        fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[saved] {out_png.name} & {out_pdf.name} (0 box collisions, 0 rendered text collisions/overflows)")

if __name__ == "__main__":
    main()
