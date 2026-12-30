"""Command line for reproducing the pinned baseline in the local uv environment."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Verify RCN-A v3 against the pinned local clone")
    commands.add_parser("audit", help="Check image pairs and export both manifests")
    commands.add_parser("split", help="Create subject-disjoint CASME II folds")
    prepare = commands.add_parser("prepare", help="Align the two frames and cache raw motion")
    prepare.add_argument("--dataset", default="casme2", choices=["casme2"])
    smoke = commands.add_parser(
        "smoke", help="Train and reload E0 using the inner validation split"
    )
    smoke.add_argument("--models", choices=["E0"], default="E0")
    smoke.add_argument("--test-subject", default="sub01")
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    smoke.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if args.command == "build":
        from .baseline import verify_build

        verify_build()
    elif args.command in ("audit", "split"):
        from .data import audit, split

        (audit if args.command == "audit" else split)()
    elif args.command == "prepare":
        from .motion import prepare as compute_motion

        compute_motion()
    elif args.command == "smoke":
        from .train import smoke as train_e0

        train_e0(args.test_subject, args.seed, args.device, args.epochs)


if __name__ == "__main__":
    main()
