"""Run CASME II preparation and E0–E3 validation with the pinned local RCN-A."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Verify RCN-A v3 against the pinned local clone")
    commands.add_parser("audit", help="Check image pairs and export both manifests")
    commands.add_parser("split", help="Create subject-disjoint CASME II folds")
    prepare = commands.add_parser("prepare", help="Align the two frames and cache raw motion")
    prepare.add_argument("--dataset", default="casme2", choices=["casme2", "partb"])
    smoke = commands.add_parser("smoke", help="Train and reload E0–E3 on an inner validation split")
    smoke.add_argument("--models", nargs="+", choices=["E0", "E1", "E2", "E3"], default=["E0"])
    smoke.add_argument("--test-subject", default="sub01")
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    smoke.add_argument("--epochs", type=int)
    loso = commands.add_parser(
        "loso", help="Train all CASME II folds, then freeze choices and predict"
    )
    loso.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    loso.add_argument(
        "--resume", action="store_true", help="Resume compatible runs, or start if absent"
    )
    loso.add_argument(
        "--dry-run",
        action="store_true",
        help="Check inputs and count tasks without training, inference or output",
    )
    evaluate = commands.add_parser("evaluate", help="Recompute metrics from completed predictions")
    evaluate.add_argument("--protocol", choices=["loso", "transfer"], default="loso")
    refit = commands.add_parser("refit", help="Refit the twelve models using only CASME II")
    refit.add_argument("--resume", action="store_true")
    refit.add_argument("--dry-run", action="store_true")
    predict = commands.add_parser("predict", help="Frozen inference on unlabeled Part B inputs")
    predict.add_argument("--protocol", choices=["transfer"], default="transfer")
    analyze = commands.add_parser(
        "analyze", help="Inspect held-out regional evidence and perturbations"
    )
    analyze.add_argument("--protocol", choices=["loso"], default="loso")
    for cmd in [refit, predict, analyze]:
        cmd.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    commands.add_parser("compare", help="Plot paired P4 and P5 results from completed reports")
    args = parser.parse_args()
    if args.command == "build":
        from .baseline import verify_build

        verify_build()
    elif args.command in ("audit", "split"):
        from .data import audit, split

        (audit if args.command == "audit" else split)()
    elif args.command == "prepare":
        if args.dataset == "partb":
            from .partb import prepare as compute_motion
        else:
            from .motion import prepare as compute_motion

        compute_motion()
    elif args.command == "loso":
        from .loso import run_loso

        try:
            run_loso(device=args.device, resume=args.resume, dry_run=args.dry_run)
        except KeyboardInterrupt:
            parser.exit(130, "Stopped. Run the same command with --resume to continue.\n")
        except (ValueError, FileNotFoundError, PermissionError) as err:
            parser.error(str(err))
    elif args.command == "evaluate":
        if args.protocol == "transfer":
            from .partb import evaluate as evaluate_protocol
        else:
            from .evaluate import evaluate_loso as evaluate_protocol

        try:
            evaluate_protocol()
        except (ValueError, FileNotFoundError, PermissionError) as err:
            parser.error(str(err))
    elif args.command == "refit":
        from .transfer import refit as run_refit

        run_refit(args.device, args.resume, args.dry_run)
    elif args.command == "predict":
        from .partb import predict as run_predict

        run_predict(args.device)
    elif args.command == "analyze":
        from .analysis import analyze as run_analysis

        run_analysis(args.device)
    elif args.command == "compare":
        from .compare import compare

        compare()
    elif args.command == "smoke":
        from .train import smoke as run_smoke

        run_smoke(args.test_subject, args.seed, args.device, args.epochs, args.models)


if __name__ == "__main__":
    main()
