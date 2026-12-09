"""Combine completed PRISM recovery cells into paired tables and an upload bundle."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile


L3 = "vae-our-nl"
CONDITIONS = {
    "reconstruction": (),
    "noise": ("mode", "sigma", "draw"),
    "missing_pixels": ("mask", "region", "draw"),
    "interpolation": (),
}
HIGHER = {"psnr", "psnr_valid", "ssim", "scc", "q2n"}
LOWER = {"sam_valid", "sam_rad", "mse", "sid", "band_difference_mae",
         "jaggedness", "jaggedness_per_path", "endpoint_sam_valid"}
METRICS = {
    "reconstruction": ("psnr", "sam_valid", "ssim", "sid", "scc", "q2n"),
    "noise": ("psnr", "sam_valid", "sam_rad", "psnr_drop", "sam_valid_increase"),
    "missing_pixels": ("psnr_valid", "sam_valid", "psnr"),
    "interpolation": ("jaggedness_per_path", "endpoint_sam_valid", "path_length"),
}


def write_csv(path, rows, prefixes=()):
    fields = list(dict.fromkeys([*prefixes, *(key for row in rows for key in row)]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def flatten(records, section):
    for record in records:
        payload = record[section]
        for row in payload if isinstance(payload, list) else [payload]:
            provenance = {key: record[key] for key in ("dataset", "model", "seed", "checkpoint_epoch")}
            if section == "reconstruction":
                provenance.update({key: record.get(key) for key in
                                   ("trainable_parameters", "peak_cuda_reserved_bytes_at_checkpoint")})
            yield {**provenance, **row}


def sorted_groups(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return groups


def summarize(rows, conditions, metrics, expected_seeds):
    """Average draws within a seed, then average seeds with equal weight."""
    keys = ("dataset", "model", *(key for key in conditions if key != "draw"))
    groups = sorted_groups(rows, keys)
    for key, group in groups.items():
        seed_rows = sorted_groups(group, ("seed",))
        entry = dict(zip(keys, key))
        entry["seeds"] = ",".join(str(seed[0]) for seed in sorted(seed_rows))
        entry["coverage"] = "complete" if {seed[0] for seed in seed_rows} == set(expected_seeds) else "partial"
        for metric in metrics:
            means = [mean(values) for items in seed_rows.values()
                     if (values := [row[metric] for row in items if row.get(metric) is not None])]
            entry[metric] = mean(means) if means else None
        yield entry


def paired_deltas(rows, conditions, controls, section):
    keys = ("dataset", "seed", *conditions)
    by_model = {(row["model"], *(row[key] for key in keys)): row for row in rows}
    for row in rows:
        identifier = {key: row[key] for key in keys}
        for control in controls:
            if control == row["model"]:
                continue
            other = by_model.get((control, *identifier.values()))
            if other is None:
                continue
            for metric in sorted((HIGHER | LOWER) & row.keys()):
                a, b = row[metric], other[metric]
                if a is None or b is None:
                    verdict, delta = "unavailable", None
                else:
                    delta = a - b if metric in HIGHER else b - a
                    margin = 0.25 if metric.startswith("psnr") else 0.002 if metric.startswith("sam") else None
                    verdict = "no margin set" if margin is None else (
                        "improved" if delta > margin else "regressed" if delta < -margin else "within margin")
                yield {**identifier, "section": section, "model": row["model"], "control": control,
                       "metric": metric, "model_value": a, "control_value": b,
                       "positive_is_better_delta": delta, "point_estimate_verdict": verdict}


def paired_summary(rows, expected_seeds):
    fields = ("section", "dataset", "model", "control", "mode", "sigma", "mask", "region", "metric")
    groups = sorted_groups([{key: row.get(key, "") for key in fields} | row for row in rows], fields)
    for key, group in groups.items():
        seed_rows = sorted_groups(group, ("seed",))
        values = {}
        for (seed,), items in seed_rows.items():
            deltas = [item["positive_is_better_delta"] for item in items
                      if item["positive_is_better_delta"] is not None]
            if deltas:
                values[seed] = mean(deltas)
        metric = key[-1]
        margin = 0.25 if metric.startswith("psnr") else 0.002 if metric.startswith("sam") else None
        verdict = "unavailable"
        if values and set(values) != set(expected_seeds):
            verdict = "partial"
        elif values and margin is None:
            verdict = "no margin set"
        elif values:
            low, high = min(values.values()), max(values.values())
            verdict = ("improved" if low > margin else "regressed" if high < -margin else
                       "within margin" if low >= -margin and high <= margin else "mixed")
        yield {
            **dict(zip(fields, key)), "paired_seeds": ",".join(str(seed) for seed in sorted(values)),
            "mean_delta": mean(values.values()) if values else None,
            "min_seed_delta": min(values.values()) if values else None,
            "max_seed_delta": max(values.values()) if values else None,
            "screening_margin": margin, "screening_verdict": verdict,
        }


def display(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def markdown_table(rows, columns, rankings=()):
    leaders = {}
    ranks = ("mode", "sigma", "mask", "region")
    for row in rows:
        if row["coverage"] != "complete":
            continue
        condition = tuple(row.get(key) for key in ranks)
        for metric in rankings:
            value = row.get(metric)
            key = (condition, metric)
            if value is not None and (key not in leaders or
                    (value > leaders[key] if metric in HIGHER else value < leaders[key])):
                leaders[key] = value
    result = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        condition = tuple(row.get(key) for key in ranks)
        cells = []
        for column in columns:
            value = row.get(column)
            formatted = display(value)
            if row["coverage"] == "complete" and value is not None and leaders.get((condition, column)) == value:
                formatted = f"**{formatted}**"
            cells.append(formatted)
        result.append("| " + " | ".join(cells) + " |")
    return result


def produce_report(out, records, status, datasets, seeds, models, inference_files, probe_files, verdict_ok,
                   *, report_root=None):
    report_root = out if report_root is None else report_root
    report_dir = report_root / "tables"
    report_dir.mkdir(parents=True, exist_ok=True)
    files = []
    summaries = {}
    comparisons = []
    for section, conditions in CONDITIONS.items():
        rows = list(flatten(records, section))
        files.append(report_dir / f"{section}-per-seed.csv")
        write_csv(files[-1], rows, ("dataset", "model", "seed", "checkpoint_epoch", *conditions))
        metrics = tuple(dict.fromkeys((*METRICS[section], *(
            metric for row in rows for metric in row if metric in (HIGHER | LOWER)))))
        summaries[section] = list(summarize(rows, conditions, metrics, seeds))
        files.append(report_dir / f"{section}-summary.csv")
        write_csv(files[-1], summaries[section], ("dataset", "model", "seeds", "coverage",
                                                  *(key for key in conditions if key != "draw"), *metrics))
        controls = [L3, "prism-corruption-control"]
        comparisons += paired_deltas(rows, conditions, controls, section)
    delta_summary = list(paired_summary(comparisons, seeds))
    for name, rows in (("paired-deltas", comparisons), ("paired-delta-summary", delta_summary),
                       ("cell-status", status)):
        files.append(report_dir / f"{name}.csv")
        write_csv(files[-1], rows, ("dataset", "model", "seed") if name != "paired-delta-summary" else
                  ("dataset", "model", "control", "metric"))

    final = [
        "# PRISM recovery grid", "",
        f"Evaluated **{len(records)}/{len(status)}** dataset/model/seed cells.", "",
        f"Complete legacy probes: **{sum(row.get('probes') == 'complete' for row in status)}**. "
        "See cell-status.csv for partial probe sets.", "",
        "Held-out packed test data. PSNR uses pooled normalized MSE and SAM angles are in radians. "
        "Clean reconstruction uses deterministic posterior means, the σ = 0 reference. "
        "The historical CSV used its own split and aggregation. Bold marks the best full-coverage "
        "score within each condition. Noise and mask draws are shared across models.", "",
        "The paired tables use positive deltas for better results. The screening verdict requires "
        "the same directional change beyond the margin in every available required seed. "
        "Results within ±0.25 dB or ±0.002 rad in every required seed are within margin. "
        "These are descriptive two-seed comparisons, without a scene-level confidence interval. "
        "Check clean and missing-pixel regressions before promoting a noise winner.", "",
    ]
    telegram = []
    for dataset in datasets:
        final += [f"## {dataset}", ""]
        final += ["### Paired changes versus L3", "",
                  "Positive deltas favour the variant. The ranges and coverage are in the CSV.", "",
                  "| Model | Clean ΔPSNR | Clean ΔSAM-valid | σ = 0.5 ΔPSNR | Random hole ΔPSNR-valid | Block hole ΔPSNR-valid |",
                  "|---|---:|---:|---:|---:|---:|"]
        matched = {(row["model"], row["section"], row["metric"], row["mode"], row["sigma"],
                    row["mask"], row["region"]): row for row in delta_summary
                   if row["control"] == L3 and row["dataset"] == dataset}
        comparisons_to_display = (
            ("reconstruction", "psnr", "", "", "", ""),
            ("reconstruction", "sam_valid", "", "", "", ""),
            ("noise", "psnr", "latent", 0.5, "", ""),
            ("missing_pixels", "psnr_valid", "", "", "random-10pct", "hole"),
            ("missing_pixels", "psnr_valid", "", "", "block-10pct", "hole"),
        )
        for model in models:
            if model == L3:
                continue
            values = [matched.get((model, *comparison)) for comparison in comparisons_to_display]
            cells = [f"{display(row['mean_delta'])} ({row['screening_verdict']})" if row else "—"
                     for row in values]
            final.append("| " + " | ".join([model, *cells]) + " |")
        final.append("")
        compact = [f"{dataset} | complete seeds: {','.join(map(str, seeds))}",
                   "Model | clean PSNR / SAM-v | latent PSNR σ=.01,.05,.1,.3,.5,1 | random/block hole PSNR-valid"]
        for section, conditions in CONDITIONS.items():
            rows = [row for row in summaries[section] if row["dataset"] == dataset]
            columns = ["model", "coverage", *(key for key in conditions if key != "draw"), *METRICS[section]]
            final += [f"### {section.replace('_', ' ').title()}", "",
                      *markdown_table(rows, columns, [metric for metric in METRICS[section]
                                                      if metric in HIGHER or metric in LOWER]), ""]
        for model in models:
            clean = next((r for r in summaries["reconstruction"]
                          if r["dataset"] == dataset and r["model"] == model), {})
            noise = [r for r in summaries["noise"] if r["dataset"] == dataset and
                     r["model"] == model and r["mode"] == "latent"]
            holes = [r for r in summaries["missing_pixels"] if r["dataset"] == dataset and
                     r["model"] == model and r["region"] == "hole"]
            compact.append(f"{model} ({clean.get('coverage', 'missing')}) | "
                           f"{display(clean.get('psnr'))}/{display(clean.get('sam_valid'))} | "
                           f"{'/'.join(display(r['psnr']) for r in noise) or '—'} | "
                           f"{'/'.join(display(r['psnr_valid']) for r in holes) or '—'}")
        telegram.append("\n".join(compact))
    report = report_dir / "results.md"
    report.write_text("\n".join(final), encoding="utf-8")
    files.append(report)
    bundle_name = "prism-recovery-results.zip" if report_root == out else f"prism-recovery-{datasets[0]}.zip"
    bundle = report_root / bundle_name
    temp_bundle = bundle.with_suffix(".zip.tmp")
    with ZipFile(temp_bundle, "w", ZIP_DEFLATED) as archive:
        probe_tables = ([report_dir / name for name in ("probes.csv", "stats.csv", "DIAGNOSTICS.txt")]
                        if probe_files and verdict_ok else [])
        for path in [out / "manifest.json", *files, *probe_tables, *probe_files, *inference_files]:
            if path.is_file():
                base = report_root if path.is_relative_to(report_root) else out
                archive.write(path, arcname=path.relative_to(base))
    temp_bundle.replace(bundle)
    return bundle, telegram
