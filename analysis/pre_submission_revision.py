"""Reproduce the manuscript tables (Tables 3-8) and prose facts without training.

Run --check to verify the manuscript tables; --render emits a JSON bundle
of derived artifacts for review. This script never changes the manuscript.
Historical panel confidence intervals in results are not used here.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from headline_systems import FEATURED, GRID, load_cells as load_predictions, score, short
from dumps import _auc, _f1_macro
from register_b import (BACKBONES, CNN, TRANSFORMERS, DATASETS, RGB_PRESERVING,
                        CHROMA_ONLY, load_cells, adding_rgb_deltas)
from colour_space_tables import PRETTY

METRICS = ("Accuracy", "Macro-F1", "Sensitivity", "Specificity", "AUC-ROC")
REPETITIONS = 10000
BOOTSTRAP_SEED = 20260906
ROW_END = r" \\"


def metrics(y, p):
    pred = p >= .5
    tp = np.sum(pred & (y == 1))
    tn = np.sum(~pred & (y == 0))
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    m, n = tp + fn, tn + fp
    if not m or not n:
        return None
    auc = (rankdata(p)[y == 1].sum() - m * (m + 1) / 2) / (m * n)
    return np.array([100 * (tp + tn) / len(y),
                     tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
                     100 * tp / m, 100 * tn / n, auc])


def paired_bootstrap(y, rgb, multi, groups, seed):
    """Non-stratified cluster percentile bootstrap, common draws for both arms.

    All observations in a sampled group travel together; duplicated groups are
    duplicated in full. Models, thresholds, and ensemble composition stay fixed.
    The output estimates case-sampling uncertainty, not training/selection error.
    """
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    samples = []
    discarded = 0
    while len(samples) < REPETITIONS:
        idx = np.concatenate([members[g] for g in rng.integers(len(unique), size=len(unique))])
        a, b = metrics(y[idx], rgb[idx]), metrics(y[idx], multi[idx])
        if a is None or b is None:
            discarded += 1
            continue
        samples.append(np.stack([a, b, b - a]))
    samples = np.asarray(samples)
    a, b = metrics(y, rgb), metrics(y, multi)
    estimate = np.stack([a, b, b - a])
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return {
        "n_units": len(y), "n_groups": len(unique), "discarded_draws": discarded,
        "seed": seed, "repetitions": REPETITIONS,
        "rows": [{"metric": metric, "rgb": estimate[0, i], "multi": estimate[1, i],
                  "delta": estimate[2, i], "rgb_ci": [lo[0, i], hi[0, i]],
                  "multi_ci": [lo[1, i], hi[1, i]], "delta_ci": [lo[2, i], hi[2, i]]}
                 for i, metric in enumerate(METRICS)],
    }


def fmt(x, digits=2, signed=False):
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def interval(values, digits=2, signed=False):
    return "[" + ", ".join(fmt(v, digits, signed) for v in values) + "]"


def table(caption, label, spec, header, rows, colsep="4pt"):
    return "\n".join([r"\begin{table*}[htbp]", r"\centering",
                      r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\footnotesize", r"\setlength{\tabcolsep}{" + colsep + "}",
                      r"\begin{tabular}{" + spec + "}", r"\toprule", header,
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table*}"])


# Captions of the manuscript tables, as in paper/paper.tex.
CAPTIONS = {
    'T11_por_backbone_medio': (
        'Effect of adding transformed color spaces to RGB. Each entry is the mean difference over the seven color sets that add transformed spaces to RGB, relative to the RGB baseline of the same backbone and dataset. Ranges give the observed extrema over those sets. Accuracy differences are in percentage points, and AUC differences are on the original scale. No. positive counts the sets with a strictly positive difference.'),
    'T5_rgb_indispensavel': (
        'Effect of removing and adding RGB on accuracy and AUC, in \\emph{Register B}. The first block compares each transformed-only input with the RGB baseline of the same backbone, and the second compares each transformed-only set with and without RGB added. Each row covers 105 contrasts (15 backbones and 7 transformed-only sets), and ranges are their observed extrema.'),
    'T9_familia_cenario': (
        'Architecture-family summaries in Register B: 56 CNN and 49 Transformer contrasts per operation and dataset. Values are accuracy differences in percentage points relative to the RGB baseline. Ranges are observed extrema across cells, and the last column counts contrasts with a positive difference.'),
    'H2_melhores_sistemas': (
        'Multi-space system per dataset (selected by ensemble-averaged validation AUC) vs.\\ the RGB system of the same backbone (Register A, Section~\\ref{sec:scoring}). Small type: 95\\% cluster bootstrap intervals (Section~\\ref{sec:metricsuncert}). Difference: multi-space minus RGB. L, Y, and H denote LAB, YCrCb, and HSV. FN: false negatives (class counts in Table~\\ref{tab:datasets}).'),
    'T7_literatura': (
        'Comparison with published neural networks on NeoJaundice. The MSCEF rows are the CNNs shared with \\cite{SkinDataset:2023,Aslan:2026} and ViT-L/16, each selected by validation AUC as in Table~\\ref{tab:featured_systems}, and are scored at patient level. Published scores are image-level, as reported in \\cite{SkinDataset:2023,Aslan:2026}, whose training protocols differ from ours. +ROI: skin region segmented with YOLO and SAM ~\\cite{Terven:2023,KirillovICCV:2023}, while +ROI+LSTM adds an LSTM head. L, Y, and H denote LAB, YCrCb, and HSV. n.r.: not reported.'),
    'G2_atribuicao': (
        'Attribution agreement on retrained replicas of six (backbone, dataset) pairs (Section~\\ref{sec:attribution}). Each value is the median over test images of the per-image Pearson correlation between two attribution maps, averaged over seed pairs: 10 within the RGB arm (RGB--RGB), 10 within the multi-space arm (Multi--Multi), and 25 across arms (RGB--Multi). L, Y, and H denote LAB, YCrCb, and HSV. Constant Grad-CAM maps have no defined correlation and are skipped (one test image for MobileNetV3-L, two for DenseNet121).'),
}


ROW = r" \tabularnewline"


def sg(x, digits):
    """Signed number for the manuscript tables; a value that rounds to zero carries no sign."""
    if round(x, digits) == 0:
        return f"{0.0:.{digits}f}"
    return ("$+$" if x > 0 else "$-$") + f"{abs(x):.{digits}f}"


def srange(values, digits, sep=", "):
    return "[" + sep.join(sg(v, digits) for v in values) + "]"


def latex_table(caption, label, size, colsep, spec, header, rows,
                before_tabular=(), end_tabular=r"\end{tabular}", after_tabular=()):
    return "\n".join([r"\begin{table*}[htbp]", r"\centering", r"\caption{" + caption + "}",
                      r"\label{" + label + "}", size, r"\setlength{\tabcolsep}{" + colsep + "}",
                      *before_tabular, r"\begin{tabular}{" + spec + "}", r"\toprule", *header,
                      r"\midrule", *rows, r"\bottomrule", end_tabular, *after_tabular, r"\end{table*}"])


# Table 7: CNNs shared with the published NeoJaundice works, plus the ViT-L/16 of Table 6.
LITERATURE_BACKBONES = (("densenet121", "DenseNet-121"), ("efficientnet_b4", "EfficientNet-B4"),
                        ("resnet18", "ResNet18"), ("vit_l_16", "ViT-L/16"))
# Published image-level scores, as reported in SkinDataset:2023 and Aslan:2026 (superscript a:
# computed from the confusion matrices in Aslan:2026).
PUBLISHED_ROWS = (
    r"DenseNet-121~\cite{SkinDataset:2023} & n.r. & 74.20 & n.r. & n.r. & n.r. & 0.814",
    r"EfficientNet-B4~\cite{SkinDataset:2023} & n.r. & 75.20 & n.r. & n.r. & n.r. & 0.829",
    r"Swin-Base~\cite{SkinDataset:2023} & n.r. & 71.60 & n.r. & n.r. & n.r. & 0.794",
    r"ResNet18~\cite{Aslan:2026} & RGB & 76.15 & 68.2 & 81.8$^{\mathrm{a}}$ & 0.752$^{\mathrm{a}}$ & n.r.",
    r"\quad+ROI~\cite{Aslan:2026} & RGB & 75.86 & 76.0 & 75.7$^{\mathrm{a}}$ & 0.755$^{\mathrm{a}}$ & n.r.",
    r"\quad+ROI+LSTM~\cite{Aslan:2026} & RGB & 76.45 & 74.0 & 78.3$^{\mathrm{a}}$ & 0.759$^{\mathrm{a}}$ & n.r.",
    r"MobileNetV2~\cite{Aslan:2026} & RGB & 71.39 & 69.2 & 72.9$^{\mathrm{a}}$ & 0.708$^{\mathrm{a}}$ & n.r.",
    r"\quad+ROI~\cite{Aslan:2026} & RGB & 70.04 & 63.9 & 74.7$^{\mathrm{a}}$ & 0.692$^{\mathrm{a}}$ & n.r.",
    r"\quad+ROI+LSTM~\cite{Aslan:2026} & RGB & 71.68 & 67.5 & 74.7$^{\mathrm{a}}$ & 0.710$^{\mathrm{a}}$ & n.r.",
)


# Table 8 row order: the NJN pairs as retrained, then the NeoJaundice transformers.
ATTRIBUTION_ORDER = (("NJN", "mobilenetv3_large"), ("NJN", "densenet121"), ("NJN", "dinov3_vits16"),
                     ("NeoJaundice", "deit_base"), ("NeoJaundice", "deit_small"), ("NeoJaundice", "vit_l_16"))


def select_by_validation_auc(predictions, ds, bb):
    """Table 6 criterion: highest ensemble validation AUC among the preserved chromatic arms."""
    candidates = sorted(k for k, v in predictions.items()
                        if k[:2] == (ds, bb) and k[2] != "RGB" and "val" in v)
    return candidates, max(candidates, key=lambda k: _auc(predictions[k]["val"]["true"],
                                                          predictions[k]["val"]["prob"]))


def manuscript_tables(cells, predictions, clinical, selection):
    """LaTeX of Tables 3-8 exactly as they appear in paper/paper.tex."""
    blocks = {}
    families = (("Convolutional", CNN), ("Attention-based", TRANSFORMERS))

    # Table 3: adding transformed spaces to RGB, per backbone (Register B).
    rows = []
    for i, ds in enumerate(DATASETS):
        if i:
            rows.append(r"\midrule")
        rows += [r"\multicolumn{7}{c}{\textbf{" + ds + r"}} \\", r"\midrule"]
        for j, (family, bbs) in enumerate(families):
            if j:
                rows.append(r"\addlinespace[3pt]")
            rows.append(r"\multicolumn{7}{@{}l}{\emph{" + family + r"}} \\")
            for bb in bbs:
                acc = [cells[(ds, bb, cs)].accuracy - cells[(ds, bb, "RGB")].accuracy for cs in RGB_PRESERVING]
                auc = [cells[(ds, bb, cs)].auc - cells[(ds, bb, "RGB")].auc for cs in RGB_PRESERVING]
                rows.append(" & ".join([PRETTY[bb], sg(st.mean(acc), 2), srange([min(acc), max(acc)], 2),
                                        f"{sum(x > 0 for x in acc)}/7", sg(st.mean(auc), 4),
                                        srange([min(auc), max(auc)], 4), f"{sum(x > 0 for x in auc)}/7"]) + r" \\")
    blocks["T11_por_backbone_medio"] = latex_table(
        CAPTIONS["T11_por_backbone_medio"], "tab:per_backbone_mean", r"\fontsize{8.3}{10}\selectfont", "5pt",
        "@{}l r c c r c c@{}",
        [r"& \multicolumn{3}{c}{\textbf{Accuracy ($\Delta$, p.p.)}} & \multicolumn{3}{c}{\textbf{AUC ($\Delta$)}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"\textbf{Backbone} & \textbf{Mean} & \textbf{Range} & \textbf{No. positive} & \textbf{Mean} & \textbf{Range} & \textbf{No. positive} \\"],
        rows)

    # Table 4: removing and adding RGB (Register B), accuracy and AUC.
    add = {m: adding_rgb_deltas(cells, m) for m in ("accuracy", "auc")}
    rows = []
    for i, (kind, title) in enumerate((("removing", "Removing RGB: transformed-only input vs. RGB baseline"),
                                       ("adding", "Adding RGB: transformed-only set with vs. without RGB"))):
        if i:
            rows.append(r"\midrule")
        rows += [r"\multicolumn{9}{c}{\textit{" + title + "}}" + ROW, r"\addlinespace[2pt]"]
        for ds in DATASETS:
            values = [ds]
            for metric, digits in (("accuracy", 2), ("auc", 3)):
                d = ([getattr(cells[(ds, bb, cs)], metric) - getattr(cells[(ds, bb, "RGB")], metric)
                      for bb in BACKBONES for cs in CHROMA_ONLY] if kind == "removing"
                     else [add[metric][(ds, bb, cs)] for bb in BACKBONES for cs in RGB_PRESERVING])
                values += [sg(st.mean(d), digits), sg(st.median(d), digits),
                           srange([min(d), max(d)], digits), f"{sum(x > 0 for x in d)}/105"]
            rows.append(" & ".join(values) + ROW)
    blocks["T5_rgb_indispensavel"] = latex_table(
        CAPTIONS["T5_rgb_indispensavel"], "tab:rgb_indispensable", r"\fontsize{8.5}{10}\selectfont", "2.8pt",
        "@{}l r r c r r r c r@{}",
        [r"& \multicolumn{4}{c}{\textbf{Accuracy difference (p.p.)}} & \multicolumn{4}{c}{\textbf{AUC difference}}" + ROW,
         r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
         r"\textbf{Dataset} & \textbf{Mean} & \textbf{Median} & \textbf{Range} & \textbf{No. positive} & \textbf{Mean} & \textbf{Median} & \textbf{Range} & \textbf{No. positive}" + ROW],
        rows)

    # Table 5: architecture families (Register B), accuracy.
    rows = []
    for i, ds in enumerate(DATASETS):
        if i:
            rows.append(r"\midrule")
        rows += [r"\multicolumn{8}{c}{\textbf{" + ds + "}}" + ROW, r"\addlinespace[2pt]"]
        for family, bbs in (("CNN", CNN), ("Transformer", TRANSFORMERS)):
            values = [f"{family:<11}", str(len(bbs)), fmt(st.mean(cells[(ds, bb, "RGB")].accuracy for bb in bbs))]
            for spaces in (RGB_PRESERVING, CHROMA_ONLY):
                d = [cells[(ds, bb, cs)].accuracy - cells[(ds, bb, "RGB")].accuracy for bb in bbs for cs in spaces]
                values += [sg(st.mean(d), 2), srange([min(d), max(d)], 2)]
            values.append(f"{sum(x > 0 for x in d)}/{len(d)}")
            rows.append(" & ".join(values) + ROW)
    blocks["T9_familia_cenario"] = latex_table(
        CAPTIONS["T9_familia_cenario"], "tab:family_setting", r"\fontsize{8.3}{10}\selectfont", "5pt",
        "@{}l c c c c c c c@{}",
        [r"& & & \multicolumn{2}{c}{\textbf{Adding to RGB}} & \multicolumn{3}{c}{\textbf{Removing RGB}}" + ROW,
         r"\cmidrule(lr){4-5}\cmidrule(l){6-8}",
         r"\textbf{Family} & \textbf{Models} & \textbf{RGB acc.} & \textbf{Mean $\Delta$} & \textbf{Range} & \textbf{Mean $\Delta$} & \textbf{Range} & \textbf{No. positive}" + ROW],
        rows)

    # Table 6: illustrative systems (Register A) with paired cluster-bootstrap intervals.
    order = ("Accuracy", "Sensitivity", "Specificity", "Macro-F1", "AUC-ROC")
    digits = {"Accuracy": 2, "Sensitivity": 1, "Specificity": 1, "Macro-F1": 3, "AUC-ROC": 3}

    def ci_row(stats, key, delta=False):
        cells_ = []
        for m in order:
            d = 4 if (delta and m == "AUC-ROC") else digits[m]
            lo, hi = stats[m][key]
            text = srange([lo, hi], d, ",") if delta else "[" + fmt(lo, d) + "," + fmt(hi, d) + "]"
            cells_.append(r"\ci{" + text + "}")
        return " & & " + " & ".join(cells_[:3]) + " & & " + " & ".join(cells_[3:]) + ROW

    rows = []
    for i, ds in enumerate(DATASETS):
        result, bb = clinical[ds], FEATURED[ds]
        stats = {r["metric"]: r for r in result["rows"]}
        if i:
            rows.append(r"\midrule")
        title = ds if ds == "NJN" else ds + " (patient level)"
        rows += [r"\multicolumn{8}{c}{\textbf{" + title + "}}" + ROW, r"\addlinespace[2pt]"]
        fns = {}
        for kind, cs in (("rgb", "RGB"), ("multi", result["colorset"])):
            s = score(predictions[(ds, bb, cs)]["test"], .5)
            fns[kind] = s["fn"]
            rows.append(" & ".join([PRETTY[bb], short(cs), fmt(s["accuracy"]), fmt(s["sensitivity"], 1),
                                    fmt(s["specificity"], 1), str(s["fn"]), fmt(s["f1_macro"], 3),
                                    fmt(s["auc_roc"], 3)]) + ROW)
            rows.append(ci_row(stats, kind + "_ci"))
        diff = fns["multi"] - fns["rgb"]
        rows.append(" & ".join([r"\multicolumn{2}{@{}l}{\quad\emph{Difference}}",
                                *(sg(stats[m]["delta"], digits[m]) for m in order[:3]),
                                ("$+$" if diff > 0 else "$-$" if diff < 0 else "") + str(abs(diff)),
                                sg(stats["Macro-F1"]["delta"], 3), sg(stats["AUC-ROC"]["delta"], 4)]) + ROW)
        rows.append(ci_row(stats, "delta_ci", delta=True))
    blocks["H2_melhores_sistemas"] = latex_table(
        CAPTIONS["H2_melhores_sistemas"], "tab:featured_systems", r"\scriptsize", "2.2pt",
        "@{}l l r r r r r r@{}",
        [r"\textbf{Backbone} & \textbf{Color set} & \textbf{Acc. (\%)} & \textbf{Sens. (\%)} & \textbf{Spec. (\%)} & \textbf{FN} & \textbf{Macro-F1} & \textbf{AUC}" + ROW],
        rows)

    # Table 7: MSCEF at patient level vs. published image-level scores on NeoJaundice.
    rows = []
    for bb, name in LITERATURE_BACKBONES:
        _, chosen = select_by_validation_auc(predictions, "NeoJaundice", bb)
        s = score(predictions[chosen]["test"], .5)
        rows.append(" & ".join([f"MSCEF ({name})", short(chosen[2]), fmt(s["accuracy"]), fmt(s["sensitivity"], 1),
                                fmt(s["specificity"], 1), fmt(s["f1_macro"], 3), fmt(s["auc_roc"], 3)]) + ROW)
    rows.append(r"\midrule")
    rows += [r + ROW for r in PUBLISHED_ROWS]
    blocks["T7_literatura"] = latex_table(
        CAPTIONS["T7_literatura"], "tab:literature", r"\scriptsize", "4pt", "@{}l l r r r r r@{}",
        [r"\textbf{Method} & \textbf{Color set} & \textbf{Acc. (\%)} & \textbf{Sens. (\%)} & \textbf{Spec. (\%)} & \textbf{Macro-F1} & \textbf{AUC}" + ROW],
        rows, after_tabular=(r"\par\vskip3pt",
                             r"{\footnotesize\raggedright $^{\mathrm{a}}$Computed from the confusion matrices in~\cite{Aslan:2026}\par}"))

    # Table 8: attribution agreement on the retrained replicas.
    by_ds = {ds: [] for ds in DATASETS}
    with (ROOT / "results/G2_attribution_shift.csv").open(encoding="utf-8") as handle:
        records = sorted(csv.DictReader(handle, delimiter=";"),
                         key=lambda r: ATTRIBUTION_ORDER.index((r["dataset"], r["backbone"])))
        for row in records:
            method = "Grad-CAM" if row["family"] == "cnn" else "Rollout"
            by_ds[row["dataset"]].append(" & ".join([
                PRETTY[row["backbone"]], short(row["colorset"]), method,
                "$" + row["grid"].replace("x", r" \times ") + "$",
                fmt(float(row["r_within_rgb"]), 3), fmt(float(row["r_within_multi"]), 3),
                fmt(float(row["r_between"]), 3)]) + ROW)
    rows = []
    for i, ds in enumerate(DATASETS):
        if i:
            rows.append(r"\midrule")
        rows += [r"\multicolumn{7}{c}{\textbf{" + ds + "}}" + ROW, r"\addlinespace[2pt]", *by_ds[ds]]
    blocks["G2_atribuicao"] = latex_table(
        CAPTIONS["G2_atribuicao"], "tab:attribution", r"\fontsize{8.5}{10}\selectfont", "4pt",
        "@{}l l c c c c c@{}",
        [r"& & & & \multicolumn{3}{c}{\textbf{Agreement (Pearson $r$)}}" + ROW, r"\cmidrule(l){5-7}",
         r"\textbf{Backbone} & \textbf{Color set} & \textbf{Method} & \textbf{Grid} & \textbf{RGB--RGB} & \textbf{Multi--Multi} & \textbf{RGB--Multi}" + ROW],
        rows, before_tabular=(r"%\resizebox{\linewidth}{!}{%",), end_tabular=r"\end{tabular}%", after_tabular=("%}",))
    return blocks


def build_bundle():
    cells, predictions = load_cells(), load_predictions()
    clinical, selection, featured_rows = {}, [], []
    for ds_index, ds in enumerate(DATASETS):
        bb = FEATURED[ds]
        candidates = sorted((k for k, v in predictions.items()
                             if k[:2] == (ds, bb) and k[2] != "RGB" and "val" in v))
        selected = max(candidates, key=lambda k: _auc(predictions[k]["val"]["true"],
                                                     predictions[k]["val"]["prob"]))
        selection.extend({"dataset": ds, "backbone": bb, "colorset": k[2],
                          "validation_auc": _auc(predictions[k]["val"]["true"], predictions[k]["val"]["prob"]),
                          "selected": k == selected} for k in candidates)
        a, b = predictions[(ds, bb, "RGB")]["test"], predictions[selected]["test"]
        for field in ("unit_ids", "true", "img_paths", "img_patient_ids"):
            np.testing.assert_array_equal(a[field], b[field], err_msg=f"unaligned {ds}/{field}")
        assert a["n_seeds"] == b["n_seeds"] == 5
        groups = a["unit_ids"] if ds == "NeoJaundice" else a["img_patient_ids"]
        expected = (149, 149) if ds == "NeoJaundice" else (152, 151)
        assert (len(a["true"]), len(np.unique(groups))) == expected
        result = paired_bootstrap(a["true"], a["prob"], b["prob"], groups,
                                  BOOTSTRAP_SEED + ds_index)
        result["backbone"], result["colorset"] = bb, selected[2]
        clinical[ds] = result
        unit = "patient" if ds == "NeoJaundice" else "image"
        positives = int(np.sum(a["true"]))
        if featured_rows:
            featured_rows.append(r"\addlinespace[3pt]")
        featured_rows.append(r"\multicolumn{8}{@{}l}{\textit{" + ds + "} --- " + unit + r" level ($N=" +
                             str(expected[0]) + r"$, " + str(positives) + r" positive)}" + ROW_END)
        # Linha da estimativa e, logo abaixo, a do IC 95% em corpo menor, para todas as métricas.
        digits = {"Accuracy": 2, "Macro-F1": 3, "Sensitivity": 1, "Specificity": 1, "AUC-ROC": 3}
        order = ("Accuracy", "Sensitivity", "Specificity", "Macro-F1", "AUC-ROC")
        rows = {r["metric"]: r for r in result["rows"]}
        def sfmt(x, d, signed):
            # Um limite que arredonda para zero sai sem sinal ("0.0", não "+0.0").
            return fmt(0.0, d) if signed and round(x, d) == 0 else fmt(x, d, signed)
        def ci_row(key, delta=False):
            cells = []
            for m in order:
                d = 4 if (delta and m == "AUC-ROC") else digits[m]
                lo, hi = rows[m][key]
                # 6 pt explícitos: nesta classe \scriptsize (9 pt) é maior do que o corpo da tabela (7 pt).
                cells.append(r"{\fontsize{6}{7}\selectfont [" + sfmt(lo, d, delta) + ", " + sfmt(hi, d, delta) + "]}")
            return "   & & " + " & ".join(cells[:3]) + " & & " + " & ".join(cells[3:]) + ROW_END
        fns = {}
        for kind, cs, arm in (("rgb", "RGB", a), ("multi", selected[2], b)):
            s = score(arm, .5)
            fns[kind] = s["fn"]
            values = [PRETTY[bb], short(cs), fmt(s["accuracy"]), fmt(s["sensitivity"], 1),
                      fmt(s["specificity"], 1), str(s["fn"]), fmt(s["f1_macro"], 3), fmt(s["auc_roc"], 3)]
            featured_rows.append("  " + " & ".join(values) + ROW_END)
            featured_rows.append(ci_row(kind + "_ci"))
        delta = [r"\multicolumn{2}{@{}l}{\quad Difference}"]
        for m in order[:3]:
            delta.append(fmt(rows[m]["delta"], digits[m], signed=True))
        delta.append(f"{fns['multi'] - fns['rgb']:+d}")
        delta.append(fmt(rows["Macro-F1"]["delta"], 3, signed=True))
        delta.append(fmt(rows["AUC-ROC"]["delta"], 4, signed=True))
        featured_rows.append("  " + " & ".join(delta) + ROW_END)
        featured_rows.append(ci_row("delta_ci", delta=True))
        if ds == "NeoJaundice":
            img_pos = int(np.sum(a["img_true"]))
            featured_rows.append(r"\addlinespace[3pt]")
            featured_rows.append(r"\multicolumn{8}{@{}l}{\textit{NeoJaundice} --- image level (447 images from 149 infants, " +
                                 str(img_pos) + r" positive; no intervals)}" + ROW_END)
            for cs, arm in (("RGB", a), (selected[2], b)):
                s = score(dict(arm, prob=arm["img_prob"], true=arm["img_true"]), .5)
                featured_rows.append("  " + " & ".join([PRETTY[bb], short(cs), fmt(s["accuracy"]),
                                     fmt(s["sensitivity"], 1), fmt(s["specificity"], 1), str(s["fn"]),
                                     fmt(s["f1_macro"], 3), fmt(s["auc_roc"], 3)]) + ROW_END)
            featured_rows.append(r"\addlinespace[2pt]")
            featured_rows.append(r"\multicolumn{8}{@{}l}{\textit{Published benchmark}~\cite{SkinDataset:2023} --- image level, different partition}" + ROW_END)
            for name, acc, auc in (("EfficientNet-B4", "75.2", "0.829"), ("DenseNet-121", "74.2", "0.814"), ("Swin-base", "71.6", "0.794")):
                featured_rows.append("  " + name + " & n.r. & " + acc + " & n.r. & n.r. & n.r. & n.r. & " + auc + ROW_END)

    blocks = manuscript_tables(cells, predictions, clinical, selection)
    auc_rows = []
    for ds in DATASETS:
        for bb in BACKBONES:
            d = [cells[(ds, bb, cs)].auc - cells[(ds, bb, "RGB")].auc for cs in RGB_PRESERVING]
            auc_rows.append(" & ".join([ds, PRETTY[bb], fmt(cells[(ds, bb, "RGB")].auc, 4),
                            fmt(st.mean(d), 4, True), interval([min(d), max(d)], 4, True), f"{sum(x > 0 for x in d)}/7"]) + ROW_END)
    sup_rows = []
    for ds in DATASETS:
        sup_rows.append(r"\multicolumn{4}{l}{\textbf{" + ds + "}}" + ROW_END)
        for row in clinical[ds]["rows"]:
            digits = 4 if row["metric"] in ("Macro-F1", "AUC-ROC") else 2
            values = [row["metric"]]
            for kind in ("rgb", "multi", "delta"):
                values.append(fmt(row[kind], digits, kind == "delta") + " " + interval(row[kind + "_ci"], digits, kind == "delta"))
            sup_rows.append(" & ".join(values) + ROW_END)
    supplement = "\n".join([
        r"\documentclass[10pt]{article}", r"\usepackage[a4paper,margin=18mm]{geometry}",
        r"\usepackage{booktabs,amsmath,float}", r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\begin{document}", r"\section*{Supplementary statistical results}",
        "Companion to the pre-submission manuscript on multi-space chromatic early fusion. "
        "All predictions, thresholds and models are fixed. The test set is used only for evaluation.",
        table("Available validation candidates for the two illustrative systems. Selection is restricted to preserved prediction files; it is not an ensemble-AUC search across all 14 alternatives.",
              "sup:selection", "@{}l l l r l@{}", "Dataset & Backbone & Color set & Val. AUC & Selected" + ROW_END,
              [" & ".join([r["dataset"], PRETTY[r["backbone"]], short(r["colorset"]), fmt(r["validation_auc"], 4), "yes" if r["selected"] else "no"]) + ROW_END for r in selection]),
        table("Fixed-system performance and paired differences (multi-space minus RGB), with 95\\% cluster-bootstrap percentile intervals from 10,000 draws. Accuracy, sensitivity, specificity and their differences use percentage units; F1 and AUC use their original scales.",
              "sup:clinical", "@{}l c c c@{}", "Metric & RGB [95\\% CI] & Multi-space [95\\% CI] & Difference [95\\% CI]" + ROW_END, sup_rows),
        "NJN retains image-level scoring and resamples all 151 inferred test groups, carrying all images of each sampled group together (152 images in total). "
        "NeoJaundice first averages probabilities per patient and then resamples its 149 patients. Sampling is non-stratified, with replacement. "
        "Identical draws are used for both arms. Single-class draws, if any, are discarded. Random seeds are 20260906 and 20260907, respectively. "
        "Intervals are conditional on the fitted ensembles, the selected configurations and the frozen split. They do not include training, selection or cross-domain uncertainty. "
        "Paired intervals are unadjusted descriptive uncertainty estimates, not a family of confirmatory significance tests.",
        r"\clearpage",
        table("Threshold-independent companion to the accuracy panels: all seven RGB-preserving alternatives versus each backbone's RGB baseline in Register B. Observed ranges describe treatment variation, not sampling uncertainty. No configuration is selected.",
              "sup:auc", "@{}l l r r c r@{}", "Dataset & Backbone & RGB AUC & Mean $\\Delta$AUC & Range & Positive" + ROW_END, auc_rows),
        r"\end{document}", ""]).replace(r"\begin{table*}[htbp]", r"\begin{table}[H]").replace(r"\end{table*}", r"\end{table}")
    # Factos em prosa, recalculados dos artefactos, que o --check exige encontrar no .tex.
    seed_std = [c.std_seed_auc for c in cells.values()]
    levers = {}
    with (ROOT / "results/H0_alavancas.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            levers[(row["dataset"], row["lever"])] = (int(row["n_cells"]), float(row["vs_manuscript"]))
    positives = {}
    for ds, path, group in (("NJN", "splits/njn_split.csv", "pseudo_patient"), ("NeoJaundice", "splits/neojaundice_split.csv", "patient_id")):
        with (ROOT / path).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                positives[(ds, row["split"])] = positives.get((ds, row["split"]), 0) + int(row["label"])
    val_thr = {}
    for ds in DATASETS:
        bb = FEATURED[ds]
        chosen = next(r["colorset"] for r in selection if r["dataset"] == ds and r["selected"])
        for cs in ("RGB", chosen):
            v = predictions[(ds, bb, cs)]
            best, thr = -1.0, 0.5
            for cand in GRID:
                f1 = _f1_macro(v["val"]["true"], (v["val"]["prob"] >= cand).astype(int))
                if f1 > best + 1e-12 or (abs(f1 - best) <= 1e-12 and abs(cand - 0.5) < abs(thr - 0.5)):
                    best, thr = f1, float(cand)
            val_thr[(ds, cs == "RGB")] = dict(score(v["test"], thr), threshold=thr)
    vt = val_thr
    facts = {
        "val_threshold": (f"on NJN the thresholds become ${vt[('NJN', True)]['threshold']:.2f}$ (RGB) and ${vt[('NJN', False)]['threshold']:.2f}$ (multi-space) "
                          f"and accuracy ${vt[('NJN', True)]['accuracy']:.2f}\\%$ against ${vt[('NJN', False)]['accuracy']:.2f}\\%$, with sensitivity "
                          f"${vt[('NJN', True)]['sensitivity']:.1f}\\%$ against ${vt[('NJN', False)]['sensitivity']:.1f}\\%$; on NeoJaundice the RGB threshold "
                          f"{'stays at' if vt[('NeoJaundice', True)]['threshold'] == 0.5 else 'becomes'} ${vt[('NeoJaundice', True)]['threshold']:.2f}$ and the multi-space one becomes "
                          f"${vt[('NeoJaundice', False)]['threshold']:.2f}$, giving ${vt[('NeoJaundice', True)]['accuracy']:.2f}\\%$ against ${vt[('NeoJaundice', False)]['accuracy']:.2f}\\%$ accuracy "
                          f"and ${vt[('NeoJaundice', True)]['sensitivity']:.1f}\\%$ against ${vt[('NeoJaundice', False)]['sensitivity']:.1f}\\%$ sensitivity "
                          f"({vt[('NeoJaundice', False)]['fn']} false negatives)"),
        "auc_panels": (f"area under the receiver operating characteristic curve (AUC) ranged from ${min(st.mean(cells[(ds, bb, cs)].auc - cells[(ds, bb, 'RGB')].auc for cs in RGB_PRESERVING) for ds in DATASETS for bb in BACKBONES):+.4f}$ "
                       f"to ${max(st.mean(cells[(ds, bb, cs)].auc - cells[(ds, bb, 'RGB')].auc for cs in RGB_PRESERVING) for ds in DATASETS for bb in BACKBONES):+.4f}$"),
        "seed_dispersion": f"median standard deviation of the test AUC across the five seeds of a cell is ${st.median(seed_std):.3f}$",
        "levers": (f"over the {levers[('NJN', '+ 5-seed ensemble')][0]} cells per dataset with preserved test predictions, all read at threshold $0.5$, "
                   f"the five-seed ensemble adds $+{levers[('NJN', '+ 5-seed ensemble')][1]:.2f}$ percentage points (p.p.) of accuracy on NJN and "
                   f"$+{levers[('NeoJaundice', '+ 5-seed ensemble')][1]:.2f}$ on NeoJaundice to the per-seed image-level mean, and the patient unit a further "
                   f"$+{levers[('NeoJaundice', '+ protocol unit')][1] - levers[('NeoJaundice', '+ 5-seed ensemble')][1]:.2f}$ p.p.\\ on NeoJaundice"),
        "positives_njn": f"532 / 529 ({positives[('NJN', 'train')]}) & 76 / 75 ({positives[('NJN', 'val')]}) & 152 / 151 ({positives[('NJN', 'test')]})",
        "positives_neo_valtest": f"225 / 75 ({positives[('NeoJaundice', 'val')]}) & 447 / 149 ({positives[('NeoJaundice', 'test')]})",
    }
    literature = []
    for bb, _ in LITERATURE_BACKBONES:
        candidates, chosen = select_by_validation_auc(predictions, "NeoJaundice", bb)
        literature.extend({"backbone": bb, "colorset": k[2],
                           "validation_auc": _auc(predictions[k]["val"]["true"], predictions[k]["val"]["prob"]),
                           "selected": k == chosen} for k in candidates)
    return {"blocks": blocks, "clinical": clinical, "selection": selection,
            "literature_selection": literature,
            "canonical_prediction_cells": len(predictions), "supplement": supplement, "facts": facts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true",
                        help="grava results/pre_submission_statistics.json (os blocos LaTeX só existem inline em paper.tex; use --render para os ver)")
    args = parser.parse_args()
    bundle = build_bundle()
    if args.render:
        print(json.dumps(bundle, indent=2))
    if args.write:
        (ROOT / "results/pre_submission_statistics.json").write_text(
            json.dumps({k: v for k, v in bundle.items() if k not in ("blocks", "supplement")}, indent=2))
        print("escrito o JSON de estatísticas; os blocos LaTeX vivem só em paper.tex (--render para os ver)")
    if args.check:
        saved = json.loads((ROOT / "results/pre_submission_statistics.json").read_text())
        assert saved == {k: v for k, v in bundle.items() if k not in ("blocks", "supplement")}
        paper_path = ROOT / "paper/paper.tex"
        if not paper_path.is_file():
            # Repositório público sem o manuscrito: a reprodução numérica continua valendo.
            print("PASS: paired bootstrap, selection artifacts and prose facts reproduced from "
                  "preserved predictions; manuscript comparison skipped (paper/ not present)")
            return
        paper = paper_path.read_text()
        for name, block in bundle["blocks"].items():
            start, end = f"%% <<<TABLE:{name}>>>", f"%% <<<END TABLE:{name}>>>"
            actual = paper.split(start, 1)[1].split(end, 1)[0].strip()
            assert actual == block, f"manuscript table differs: {name}"
        assert "%% <<<APPENDIX:statistics>>>" not in paper
        assert "Supplementary Table" not in paper and "\\ref{app:" not in paper
        for name, text in bundle["facts"].items():
            assert text in paper, f"prose fact not found in manuscript: {name}: {text}"
        print(f"PASS: {len(bundle['blocks'])} integrated manuscript tables, {len(bundle['facts'])} prose facts, "
              "paired bootstrap and selection artifacts")


if __name__ == "__main__":
    main()
