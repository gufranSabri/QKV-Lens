#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config  # noqa: E402

DATASETS = ["triviaqa", "truthfulqa", "coqa"]
MODELS = ["llama3.1_8b", "qwen2.5_7b", "opt_6.7b"]
SEEDS = [42, 43, 44]
METRICS = ["auroc", "pr_auc"]


def run_dir_for(cfg, dataset: str, model: str, seed: int) -> Path:
    return Path(cfg.runs_root) / "seeds" / f"{model}_{dataset}_seed{seed}"


def predict(cfg, dataset: str, run_dir: Path, out_path: Path) -> None:
    import torch
    from torch.utils.data import DataLoader, Subset

    from src.data.dataset import collate
    from src.models.classifier import build_model
    from src.train import _unpack_batch, load_source
    from src.utils.metrics import compute_metrics
    from src.utils.seed import pick_device

    device = pick_device()
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    source = load_source(cfg, dataset, cfg.llm.alias)
    source.stats = ckpt["stats"]
    positions = ckpt["heldout_idx"]
    loader = DataLoader(
        Subset(source, positions), batch_size=cfg.train.batch_size, shuffle=False,
        collate_fn=collate, num_workers=cfg.train.num_workers,
    )
    model = build_model(cfg, field_shape=ckpt["field_shape"], in_ch=ckpt["in_ch"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    labels, scores = [], []
    with torch.no_grad():
        for batch in loader:
            model_args, y, _ = _unpack_batch(batch, device)
            scores += torch.sigmoid(model(*model_args)).flatten().tolist()
            labels += y.int().tolist()

    out = {
        "metrics": compute_metrics(labels, scores),
        "idx": [source.records[p]["idx"] for p in positions],
        "label": labels,
        "score": scores,
    }
    out_path.write_text(json.dumps(out))


def run_one(dataset: str, model: str, seed: int) -> None:
    from src.train import train
    from src.utils.logger import setup_logging

    cfg = load_config(REPO_ROOT / "configs" / dataset / f"{model}.yaml", {"train": {"seed": seed}})
    setup_logging()
    run_dir = run_dir_for(cfg, dataset, model, seed)
    train(cfg, dataset, run_name=f"seeds/{run_dir.name}")
    predict(cfg, dataset, run_dir, run_dir / "predictions.json")


def summarise(datasets: list[str], models: list[str], seeds: list[int]) -> None:
    rows = []
    for dataset in datasets:
        for model in models:
            cfg = load_config(REPO_ROOT / "configs" / dataset / f"{model}.yaml")
            paths = [run_dir_for(cfg, dataset, model, s) / "predictions.json" for s in seeds]
            found = [json.loads(p.read_text())["metrics"] for p in paths if p.exists()]
            if not found:
                continue
            row = {"dataset": dataset, "model": model, "seeds": len(found)}
            for m in METRICS:
                values = [100 * f[m] for f in found]
                row[f"{m}_mean"] = round(statistics.mean(values), 2)
                row[f"{m}_std"] = round(statistics.stdev(values), 2) if len(values) > 1 else ""
            rows.append(row)

    if not rows:
        return
    out = Path(load_config(REPO_ROOT / "configs" / "default.yaml").runs_root) / "seeds" / "summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(out.read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)

    if args.one:
        run_one(args.datasets[0], args.models[0], args.seeds[0])
        return 0

    failed = []
    for seed in args.seeds:
        for dataset in args.datasets:
            for model in args.models:
                cfg = load_config(REPO_ROOT / "configs" / dataset / f"{model}.yaml")
                run_dir = run_dir_for(cfg, dataset, model, seed)
                if (run_dir / "predictions.json").exists():
                    print(f"[skip] {run_dir.name}", flush=True)
                    continue
                print(f"[run] {run_dir.name}", flush=True)
                # One process per run so log files do not accumulate handlers.
                code = subprocess.run([
                    sys.executable, __file__, "--one", "--datasets", dataset,
                    "--models", model, "--seeds", str(seed),
                ]).returncode
                if code:
                    failed.append(run_dir.name)

    summarise(args.datasets, args.models, args.seeds)
    if failed:
        print("failed:", " ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
