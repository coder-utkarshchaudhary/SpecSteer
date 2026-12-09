"""Run the PRISM architecture grid, then evaluate and publish its combined results."""

import argparse
import html
import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from inference.prism_recovery_report import L3, produce_report


DATASETS = ("IIRS", "AVIRIS", "CRIMS")
EFFECTIVE_BATCH = {"IIRS": 32, "AVIRIS": 16, "CRIMS": 16}
MODELS = (
    L3, "prism-corruption-control",
    "prism-mask", "prism-adapter", "prism-gate-shared", "prism-gate",
    "prism-multiscale", "prism-continuum", "prism-joint",
)
FOCUSED_MODELS = (
    L3, "prism-corruption-control", "prism-mask", "prism-continuum",
    "prism-mask-robust", "prism-continuum-robust",
)
AVAILABLE_MODELS = tuple(dict.fromkeys((*MODELS, *FOCUSED_MODELS)))


@dataclass(frozen=True)
class Cell:
    dataset: str
    model: str
    seed: int

    @property
    def name(self):
        return f"{self.dataset}__{self.model}__seed{self.seed}"

    def checkpoint(self, root, select="sam"):
        return root / self.dataset / f"{self.model}_seed{self.seed}_best{select}.pt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets")
    parser.add_argument("--models")
    parser.add_argument("--focused-recovery", action="store_true",
                        help="Run the AVIRIS/CRISM mask and continuum grid with the original L3 gate")
    parser.add_argument("--seeds", default="67,69")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=60,
                        help="Default is the full 60-epoch budget for every arm")
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--probe-patches", type=int, default=64,
                        help="P1–P5 patch cap per checkpoint (0 disables legacy probes)")
    parser.add_argument("--limit-train", type=int, default=0, help="Cap packed training patches for a pilot")
    parser.add_argument("--limit-test", type=int, default=0, help="Cap test patches for a pilot")
    parser.add_argument("--packed-root", type=Path, default=Path("data/packed"))
    parser.add_argument("--reference-ckpt-dir", type=Path, default=Path("model"),
                        help="Directory containing existing dataset subdirectories with best-SAM L3 checkpoints")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--no-telegram", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--input-noise", action="store_true",
                        help="Also evaluate per-band input Gaussian noise at the six levels")
    parser.add_argument("--relative-noise", action="store_true",
                        help="Also scale latent noise by training-set per-channel standard deviations")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Use this grid's completed training cells and retry missing inference")
    parser.add_argument("--publish-only", action="store_true",
                        help="Rebuild and deliver tables from available cached inference")
    parser.add_argument("--by-dataset", action="store_true",
                        help="Train, evaluate and publish each dataset before moving to the next")
    parser.add_argument("--defer-telegram", action="store_true",
                        help="Save each dataset ZIP locally and upload queued ZIPs after the last dataset")
    parser.add_argument("--skip-training-for", default="",
                        help="Comma-separated datasets to evaluate from completed checkpoints in --by-dataset mode")
    args = parser.parse_args()
    if args.datasets is None:
        args.datasets = ",".join(DATASETS[1:] if args.focused_recovery else DATASETS)
    if args.models is None:
        args.models = ",".join(FOCUSED_MODELS if args.focused_recovery else MODELS)
    if args.out_dir is None:
        args.out_dir = Path("results/prism_recovery_focused" if args.focused_recovery else "results/prism_recovery")
    try:
        args.datasets = tuple(dict.fromkeys(item.strip().upper() for item in args.datasets.split(",")))
        requested = tuple(dict.fromkeys(item.strip() for item in args.models.split(",")))
        args.seeds = tuple(dict.fromkeys(int(seed) for seed in args.seeds.split(",")))
        if not set(args.datasets) <= set(DATASETS) or not set(requested) <= set(AVAILABLE_MODELS):
            raise ValueError(f"Supported datasets: {DATASETS}. Supported models: {AVAILABLE_MODELS}.")
        if "prism-adapter" in requested and L3 not in requested:
            raise ValueError("prism-adapter requires the existing vae-our-nl reference in the grid")
        model_order = FOCUSED_MODELS if args.focused_recovery else AVAILABLE_MODELS
        if args.focused_recovery and not set(requested) <= set(model_order):
            raise ValueError(f"Supported focused models: {FOCUSED_MODELS}.")
        args.models = tuple(model for model in model_order if model in requested)
        if any(seed < 0 for seed in args.seeds) or min(args.epochs, args.patience, args.microbatch, args.eval_batch) < 1:
            raise ValueError("Use positive epoch and batch values, and nonnegative seeds")
        if min(args.workers, args.probe_patches, args.limit_train, args.limit_test) < 0 or any(
                EFFECTIVE_BATCH[ds] % args.microbatch for ds in args.datasets):
            raise ValueError("Microbatch must divide each dataset's effective batch and workers must be nonnegative")
        if args.limit_train and args.limit_train < max(EFFECTIVE_BATCH[ds] for ds in args.datasets):
            raise ValueError("--limit-train must allow at least one effective batch")
        if args.evaluate_only and args.publish_only:
            raise ValueError("Choose one of --evaluate-only or --publish-only")
        args.skip_training_for = frozenset(
            item.strip().upper() for item in args.skip_training_for.split(",") if item.strip()
        )
        if args.skip_training_for and (
                not args.by_dataset or not args.skip_training_for <= set(args.datasets)):
            raise ValueError("--skip-training-for requires --by-dataset and datasets in the grid")
        if args.defer_telegram and not args.by_dataset:
            raise ValueError("--defer-telegram requires --by-dataset")
    except ValueError as exc:
        parser.error(str(exc))
    args.out_dir = args.out_dir.resolve()
    args.packed_root = args.packed_root.resolve()
    args.reference_ckpt_dir = args.reference_ckpt_dir.resolve()
    return args


def preflight(args, datasets, *, evaluate_only):
    import numpy as np
    import torch

    from modules.registry import MODEL_NAMES
    from utils.config import DATASETS as config

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the remote grid. Use --dry-run to preview the plan.")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 1024**3:.1f} GiB", flush=True)
    if not set(args.models) <= set(MODEL_NAMES):
        raise ValueError("Run manifest contains an unregistered model")
    splits = (("train", "test") if args.probe_patches or args.relative_noise else ("test",)) if evaluate_only else (
        "train", "valid", "test")
    for dataset in datasets:
        for split in splits:
            path = args.packed_root / dataset / f"{split}.npy"
            shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
            minimum = EFFECTIVE_BATCH[dataset] if split == "train" else 1
            if len(shape) != 4 or shape[0] < minimum or shape[1:] != (64, 64, config[dataset]["input_channels"]):
                raise ValueError(f"{path}: unexpected shape {shape}, expected at least {minimum} 64x64 patches")


def run_stage(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{log.stem} -> {log}", flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {subprocess.list2cmdline(command)}\n")
        handle.flush()
        status = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
    if status:
        print(f"[FAIL] {log.stem}: exit {status}. Details in {log}", flush=True)
    return status == 0


def do_train(args, cell, root, log):
    command = [
        sys.executable, "-u", "-m", "train.train",
        "--model", cell.model, "--dataset", cell.dataset, "--loss", "physics", "--seed", str(cell.seed),
        "--loader-seed", str(cell.seed),
        "--epochs", str(args.epochs), "--patience", str(args.patience), "--ckpt-dir", str(root),
        "--packed-root", str(args.packed_root / cell.dataset), "--num-workers", str(args.workers),
        "--batch-size", str(args.microbatch),
        "--accumulation-steps", str(EFFECTIVE_BATCH[cell.dataset] // args.microbatch),
    ]
    if args.no_telegram:
        command.append("--no-telegram")
    if args.no_wandb:
        command.append("--no-wandb")
    if args.limit_train:
        command.extend(("--limit-train", str(args.limit_train)))
    if cell.model == "prism-adapter":
        base = Cell(cell.dataset, L3, cell.seed).checkpoint(args.reference_ckpt_dir)
        command.extend(("--init-checkpoint", str(base)))
    return run_stage(command, log)


def do_evaluate(args, cell, checkpoint, output, log):
    command = [
        sys.executable, "-u", "-m", "inference.prism_recovery",
        "--dataset", cell.dataset, "--model", cell.model, "--seed", str(cell.seed),
        "--checkpoint", str(checkpoint), "--out", str(output),
        "--packed-root", str(args.packed_root / cell.dataset), "--batch-size", str(args.eval_batch),
        "--num-workers", str(args.workers),
    ]
    if args.input_noise:
        command.append("--input-noise")
    if args.relative_noise:
        command.append("--relative-noise")
    if args.limit_test:
        command.extend(("--limit-test", str(args.limit_test)))
    return run_stage(command, log)


def do_probes(args, cell, checkpoint, out):
    return run_stage([
        sys.executable, "-u", "-m", "inference.probes",
        "--dataset", cell.dataset, "--model", cell.model, "--loss", "physics", "--seed", str(cell.seed),
        "--split", "test", "--ckpt", str(checkpoint), "--packed-root", str(args.packed_root / cell.dataset),
        "--out-dir", str(out / "probes"), "--max-patches", str(args.probe_patches),
        "--probe-batch", str(args.eval_batch), "--p5-max-patches", str(min(8, args.probe_patches)),
    ], out / "logs" / f"{cell.name}-probes.log")


def ready_checkpoint(path, marker):
    return (marker.is_file() and path.is_file() and
            marker.read_text(encoding="utf-8").strip() == checkpoint_signature(path))


def checkpoint_signature(path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


class DeferredReports:
    def __init__(self, args, notifier):
        self.out = args.out_dir
        self.datasets = args.datasets
        self.notifier = notifier
        self.enabled = not args.no_telegram

    def log(self, event, dataset=None):
        log = self.out / "logs" / "telegram-delivery.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                                     "event": event, "dataset": dataset}) + "\n")

    def state_path(self, dataset):
        return self.out / "by-dataset" / dataset / "telegram-delivery.json"

    def read(self, dataset):
        path = self.state_path(dataset)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def write(self, dataset, state):
        path = self.state_path(dataset)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(path)

    def stage(self, dataset, bundle, tables, summary, complete):
        self.write(dataset, {"file": bundle.name, "tables": tables, "summary": summary,
                             "complete": complete, "sent": False})
        self.log("zip_saved", dataset)

    def deliver(self, reason):
        if not self.enabled:
            return True
        ok = True
        self.log(f"delivery_{reason}")
        for dataset in self.datasets:
            state = self.read(dataset)
            if not state or state["sent"]:
                continue
            bundle = self.state_path(dataset).parent / state["file"]
            self.log("zip_upload_started", dataset)
            if not self.notifier.send_document(bundle, caption=state["summary"], fallback=False):
                self.log("zip_upload_failed", dataset)
                print(f"Telegram upload failed. ZIP remains queued at {bundle}", flush=True)
                ok = False
                continue
            state["sent"] = True
            self.write(dataset, state)
            self.log("zip_upload_succeeded", dataset)
            for table in state["tables"]:
                sent = self.notifier.send(f"<pre>{html.escape(table)}</pre>")
                self.log("summary_accepted" if sent else "summary_failed", dataset)
        return ok


def interrupt_grid(signum, _frame):
    raise KeyboardInterrupt(f"Received {signal.Signals(signum).name}")


def run_datasets(args, cells, references, notifier):
    deferred = DeferredReports(args, notifier) if args.defer_telegram else None
    handlers = {}
    if deferred:
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None and signal.getsignal(sig) != signal.SIG_IGN:
                handlers[sig] = signal.signal(sig, interrupt_grid)
    try:
        if deferred and not deferred.deliver("startup"):
            return 1
        for dataset in args.datasets:
            report_root = args.out_dir / "by-dataset" / dataset
            if deferred:
                state = deferred.read(dataset)
                if state.get("complete") and (report_root / state["file"]).is_file():
                    deferred.log("completed_dataset_reused", dataset)
                    continue
            group = [cell for cell in cells if cell.dataset == dataset]
            result = run_group(args, group, references, notifier, (dataset,), report_root,
                               evaluate_only=args.evaluate_only or dataset in args.skip_training_for,
                               deferred=deferred)
            if result:
                if deferred:
                    deferred.deliver("incomplete")
                return result
        return 0 if not deferred or deferred.deliver("finished") else 1
    except KeyboardInterrupt:
        if deferred is None:
            raise
        deferred.log("interrupted")
        deferred.deliver("interrupted")
        return 130
    except Exception:
        if deferred:
            deferred.log("run_failed")
            deferred.deliver("failed")
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    args = parse_args()
    cells = [Cell(dataset, model, seed) for dataset, model, seed in product(args.datasets, args.models, args.seeds)]
    references = {cell: cell.checkpoint(args.reference_ckpt_dir) for cell in cells if cell.model == L3}
    to_train = 0 if args.evaluate_only or args.publish_only else sum(
        cell not in references and cell.dataset not in args.skip_training_for for cell in cells)
    print(f"PRISM recovery | {len(cells)} evaluation cells | {to_train} eligible for training "
          f"| {len(references)} existing L3 checkpoints | {args.epochs} epochs | patience {args.patience} | best SAM")
    print(f"seeds={args.seeds}, microbatch={args.microbatch}, inference batch={args.eval_batch}")
    for dataset in args.datasets:
        print(f"{dataset}: effective batch {EFFECTIVE_BATCH[dataset]}, "
              f"{EFFECTIVE_BATCH[dataset] // args.microbatch} accumulation steps")
    if args.dry_run:
        for index, cell in enumerate(cells, 1):
            if cell in references:
                detail = f" (reuse {references[cell]})"
            elif cell.model == "prism-adapter":
                detail = " (frozen backbone from same-seed L3)"
            else:
                detail = ""
            print(f"{index:02d}/{len(cells):02d} {cell.name}{detail}")
        print(f"Evaluation: deterministic reconstruction, six latent sigmas, two dropout masks, "
              f"interpolation and P1–P5 ({args.probe_patches} probe patches)")
        if args.by_dataset:
            report_action = "evaluate and save ZIP" if args.defer_telegram else "evaluate and publish"
            for dataset in args.datasets:
                action = ("publish cached results" if args.publish_only else
                          report_action if args.evaluate_only or dataset in args.skip_training_for else
                          f"train, {report_action}")
                print(f"{dataset}: {action}")
            if args.defer_telegram:
                print("Save ZIPs per dataset; upload after the final dataset or on an interruption.")
        return 0

    from utils.notify import TelegramNotifier

    os.environ.setdefault("WANDB_CONSOLE", "off")
    os.environ["TQDM_DISABLE"] = "True"
    out = args.out_dir
    missing = [path for path in references.values() if not path.is_file() or not path.stat().st_size]
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing existing L3 checkpoints. Set --reference-ckpt-dir to their root.\n{paths}")
    if not (args.by_dataset or args.publish_only):
        preflight(args, args.datasets, evaluate_only=args.evaluate_only)
    manifest = {
        "protocol": 2, "datasets": list(args.datasets), "models": list(args.models), "seeds": list(args.seeds),
        "epochs": args.epochs, "patience": args.patience, "select": "sam", "loss": "physics",
        "effective_batch": {key: EFFECTIVE_BATCH[key] for key in args.datasets},
        "microbatch": args.microbatch, "eval_batch": args.eval_batch,
        "input_noise": args.input_noise, "packed_root": str(args.packed_root),
        "relative_noise": args.relative_noise,
        "probe_patches": args.probe_patches, "limit_train": args.limit_train, "limit_test": args.limit_test,
        "reference_checkpoints": {cell.name: {"path": str(path), "signature": checkpoint_signature(path)}
                                  for cell, path in references.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    markers = out / ".trained"
    markers.mkdir(exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{out} has a different grid manifest. Use a new --out-dir for changed settings.")
    elif args.publish_only or args.evaluate_only:
        raise ValueError(f"No grid manifest in {out}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    notifier = TelegramNotifier(enabled=not args.no_telegram)
    if args.by_dataset:
        return run_datasets(args, cells, references, notifier)
    return run_group(args, cells, references, notifier, args.datasets, out,
                     evaluate_only=args.evaluate_only)


def run_group(args, cells, references, notifier, datasets, report_root, *, evaluate_only, deferred=None):
    out = args.out_dir
    markers = out / ".trained"
    if args.by_dataset and not args.publish_only:
        preflight(args, datasets, evaluate_only=evaluate_only)
    group_name = datasets[0] if args.by_dataset else "grid"
    mode = "Publishing" if args.publish_only else "Evaluating" if evaluate_only else "Training"
    notifier.send(f"<b>PRISM recovery {group_name}</b> {mode} {len(cells)} cells | seeds {html.escape(str(args.seeds))}")
    if deferred:
        deferred.log("dataset_started", group_name)
    root = out / "checkpoints"
    status = [{**cell.__dict__, "training": "missing", "evaluation": "missing",
               "probes": "missing" if args.probe_patches else "disabled"} for cell in cells]
    if not (evaluate_only or args.publish_only):
        for cell, entry in zip(cells, status):
            if cell in references:
                continue
            ckpt, marker = cell.checkpoint(root), markers / cell.name
            if ready_checkpoint(ckpt, marker):
                continue
            before = checkpoint_signature(ckpt) if ckpt.is_file() else None
            if (do_train(args, cell, root, out / "logs" / f"{cell.name}-train.log") and
                    ckpt.is_file() and ckpt.stat().st_size > 0 and checkpoint_signature(ckpt) != before):
                marker.write_text(checkpoint_signature(ckpt), encoding="utf-8")
            else:
                entry["training"] = "failed"

    if deferred:
        deferred.log("evaluation_started", group_name)
        notifier.send(f"<b>PRISM recovery {group_name}</b> evaluating completed checkpoints")
    records, inference_files, probe_files = [], [], []
    for cell, entry in zip(cells, status):
        if cell in references:
            ckpt = references[cell]
            entry["training"] = "reused"
        else:
            ckpt = cell.checkpoint(root)
            if not ready_checkpoint(ckpt, markers / cell.name):
                continue
            entry["training"] = "complete"
        output = out / "inference" / f"{cell.name}.json"
        evaluated = markers / f"{cell.name}.evaluated"
        if not (output.is_file() and ready_checkpoint(ckpt, evaluated)):
            if args.publish_only:
                continue
            if not do_evaluate(args, cell, ckpt, output, out / "logs" / f"{cell.name}-inference.log"):
                entry["evaluation"] = "failed"
                continue
            evaluated.write_text(checkpoint_signature(ckpt), encoding="utf-8")
        records.append(json.loads(output.read_text(encoding="utf-8")))
        inference_files.append(output)
        entry["evaluation"] = "complete"
        if args.probe_patches:
            probe_file = out / "probes" / f"{cell.dataset}__{ckpt.stem}.json"
            probed = markers / f"{cell.name}.probed"
            if probe_file.is_file() and ready_checkpoint(ckpt, probed):
                entry["probes"] = "complete"
                probe_files.append(probe_file)
            elif not args.publish_only:
                if do_probes(args, cell, ckpt, out) and probe_file.is_file():
                    diagnostics = json.loads(probe_file.read_text(encoding="utf-8"))
                    missing_probe = any(isinstance(value, dict) and ("error" in value or value.get("skipped"))
                                        for key, value in diagnostics.items() if key.startswith(("P1_", "P5_")))
                    if not missing_probe:
                        probed.write_text(checkpoint_signature(ckpt), encoding="utf-8")
                    entry["probes"] = "partial" if missing_probe else "complete"
                    probe_files.append(probe_file)
                else:
                    entry["probes"] = "failed"

    probe_complete = sum(entry["probes"] == "complete" for entry in status)
    probe_ok = not args.probe_patches or probe_complete == len(cells)
    verdict_ok = True
    if probe_files:
        verdict_ok = run_stage([
            sys.executable, "-u", "-m", "inference.verdict",
            "--probes-dir", str(out / "probes"), "--out-dir", str(report_root / "tables"),
            *(argument for path in probe_files for argument in ("--probe-file", str(path))),
        ], out / "logs" / ("probe-verdict.log" if not args.by_dataset else f"{group_name}-probe-verdict.log"))
    bundle, tables = produce_report(out, records, status, datasets, args.seeds, args.models,
                                    inference_files, probe_files, verdict_ok, report_root=report_root)
    complete = len(records) == len(cells) and probe_ok and verdict_ok
    summary = f"PRISM recovery {group_name} {'complete' if complete else 'partial'}: {len(records)}/{len(cells)} evaluated"
    if args.probe_patches:
        summary += f", {probe_complete}/{len(cells)} probe sets complete"
    print(f"{summary} | {bundle}", flush=True)
    if deferred:
        deferred.stage(group_name, bundle, tables, summary, complete)
        notifier.send(f"<b>{summary}</b>. ZIP saved locally and queued for delivery.")
        return 0 if complete else 1
    attachment_sent = True
    if not args.no_telegram:
        notifier.send(f"<b>{summary}</b>")
        for table in tables:
            notifier.send(f"<pre>{html.escape(table)}</pre>")
        attachment_sent = notifier.send_document(bundle, caption=summary, fallback=False)
        if not attachment_sent:
            message = f"Telegram attachment unavailable; saved on disk: {bundle}"
            print(message, flush=True)
            notifier.send(html.escape(message))
    return 0 if complete and attachment_sent else 1


if __name__ == "__main__":
    raise SystemExit(main())
