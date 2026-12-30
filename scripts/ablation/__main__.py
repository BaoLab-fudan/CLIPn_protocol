"""Run from the repository root with python -m scripts.ablation."""
import argparse
from pathlib import Path

from .design import load_inputs, plan

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train", "score", "plot"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results/ablation")
    parser.add_argument("--runs", type=Path, help="Directory of fit archives (default OUT/fits)")
    parser.add_argument("--keys", nargs="+", help="Train only these design keys")
    parser.add_argument("--device", default="cuda:0", help="PyTorch training device")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run_dir = args.runs or args.out / "fits"
    if args.keys and args.command != "train":
        parser.error("--keys only applies to training. Scoring always uses the complete design.")
    if args.command == "plot":
        from .plot import render
        render(args.out)
        return

    study = load_inputs(args.data)
    jobs, masks = plan(study)
    if args.command == "plan":
        jobs.to_csv(args.out / "design.csv", index=False)
        print(f"Saved {len(jobs)} conditions to {args.out / 'design.csv'}")
    elif args.command == "train":
        import torch
        from .train import fit
        from .score import read_run
        if args.keys:
            unknown = set(args.keys) - set(jobs.key)
            if unknown:
                parser.error(f"Unknown design keys {sorted(unknown)}")
            jobs = jobs[jobs.key.isin(args.keys)]
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Select a GPU or explicitly supply --device cpu.")
        for job in jobs.itertuples(index=False):
            path = run_dir / (job.key + ".npz")
            if not path.exists():
                print("Training", job.key, flush=True)
                fit(study, job, masks[job.key], path, device=args.device)
            read_run(path, job, masks[job.key])
            print("Verified", job.key, flush=True)
    else:
        from .score import evaluate, summarize
        missing = [k for k in jobs.key if not (run_dir / (k + ".npz")).is_file()]
        if missing:
            parser.error(f"Missing {len(missing)} fit archives, including {missing[0]}. Finish training first.")
        scores, diagnostics = evaluate(study, jobs, masks, run_dir)
        summary = summarize(scores)
        for name, df in [("runs", scores), ("crossed", diagnostics), ("summary", summary)]:
            df.to_csv(args.out / f"{name}.csv", index=False)
        print(summary[["p", "arm", "n_seeds", "compound_pct_mean", "well_pct_mean"]].round(2))


if __name__ == "__main__":
    main()
