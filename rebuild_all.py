import argparse
import os
import subprocess
import sys
from pathlib import Path

"""
rebuild_all.py

One-command rebuild pipeline for your cTrader_bot project.

What it can do (in order):
    1) (optional) download_bars.py  -> pull/extend history into ./data
    2) build_features.py            -> write engineered features into ./features_out
    3) labels_and_train.py          -> label + train base long/short models into ./models + ./labeled_out
    4) walk_forward_backtest.py     -> regenerate ./logs/wfo_folds.csv and ./logs/wfo_trades.csv
    5) learn_from_wfo.py            -> train per-symbol/side filter models into ./models/*_filter.joblib
    6) (optional) signal_engine.py  -> run a dry signal pass to verify everything loads

Typical usage:
    python rebuild_all.py --wfo --learn --train --features
    python rebuild_all.py --all
    python rebuild_all.py --all --reset-logs
    python rebuild_all.py --download --features --train
"""


ROOT = Path(__file__).resolve().parent

SCRIPTS = {
        "download": "download_bars.py",
        "features": "build_features.py",
        "train": "labels_and_train.py",
        "wfo": "walk_forward_backtest.py",
        "learn": "learn_from_wfo.py",
        "signal": "signal_engine.py",
}

LOG_FILES = [
        ROOT / "logs" / "wfo_folds.csv",
        ROOT / "logs" / "wfo_trades.csv",
        ROOT / "logs" / "intents.json",
]

DIRS_TO_ENSURE = [
        ROOT / "data",
        ROOT / "logs",
        ROOT / "features_out",
        ROOT / "labeled_out",
        ROOT / "models",
]


def _py() -> str:
        """Use the current interpreter (important for venv)."""
        return sys.executable


def run_step(name: str, script: str, extra_args=None, check=True) -> int:
        extra_args = extra_args or []
        script_path = ROOT / script
        if not script_path.exists():
                print(f"[ERROR] Missing script: {script_path}")
                return 1

        cmd = [_py(), str(script_path), *extra_args]
        print("\n" + "=" * 90)
        print(f"[RUN] {name}: {' '.join(cmd)}")
        print("=" * 90)

        try:
                p = subprocess.run(cmd, cwd=str(ROOT), check=check)
                return int(p.returncode)
        except subprocess.CalledProcessError as e:
                print(f"[ERROR] Step failed: {name} (exit={e.returncode})")
                return int(e.returncode)
        except KeyboardInterrupt:
                print("[ABORT] KeyboardInterrupt")
                return 130


def ensure_dirs():
        for d in DIRS_TO_ENSURE:
                d.mkdir(parents=True, exist_ok=True)


def reset_logs(reset_intents: bool = False):
        (ROOT / "logs").mkdir(parents=True, exist_ok=True)

        for fp in [ROOT / "logs" / "wfo_folds.csv", ROOT / "logs" / "wfo_trades.csv"]:
                if fp.exists():
                        fp.unlink()
                        print(f"[RESET] deleted {fp}")
        # Optional intents reset
        if reset_intents:
                intents = ROOT / "logs" / "intents.json"
                if intents.exists():
                        intents.unlink()
                        print(f"[RESET] deleted {intents}")


def parse_args():
        ap = argparse.ArgumentParser(description="Rebuild pipeline runner for cTrader_bot")

        ap.add_argument("--download", action="store_true", help="Run download_bars.py")
        ap.add_argument("--features", action="store_true", help="Run build_features.py")
        ap.add_argument("--train", action="store_true", help="Run labels_and_train.py")
        ap.add_argument("--wfo", action="store_true", help="Run walk_forward_backtest.py")
        ap.add_argument("--learn", action="store_true", help="Run learn_from_wfo.py")
        ap.add_argument("--signal", action="store_true", help="Run signal_engine.py (verification run)")

        ap.add_argument(
                "--all",
                action="store_true",
                help="Run: download -> features -> train -> wfo -> learn -> signal",
        )

        ap.add_argument(
                "--reset-logs",
                action="store_true",
                help="Delete logs/wfo_folds.csv and logs/wfo_trades.csv before WFO",
        )
        ap.add_argument(
                "--reset-intents",
                action="store_true",
                help="Also delete logs/intents.json when --reset-logs is used",
        )

        # You can forward args to download_bars.py if you later add flags there.
        ap.add_argument(
                "--download-args",
                nargs="*",
                default=[],
                help="Extra args forwarded to download_bars.py (optional).",
        )

        # You can forward args to walk_forward_backtest.py if you later add flags there.
        ap.add_argument(
                "--wfo-args",
                nargs="*",
                default=[],
                help="Extra args forwarded to walk_forward_backtest.py (optional).",
        )

        return ap.parse_args()


def main():
        args = parse_args()
        ensure_dirs()

        # Expand --all
        if args.all:
                args.download = True
                args.features = True
                args.train = True
                args.wfo = True
                args.learn = True
                args.signal = True

        # If resetting logs, do it before WFO
        if args.reset_logs:
                reset_logs(reset_intents=args.reset_intents)

        # Determine step order (always safe order)
        steps = []
        if args.download:
                steps.append(("download", SCRIPTS["download"], args.download_args))
        if args.features:
                steps.append(("features", SCRIPTS["features"], []))
        if args.train:
                steps.append(("train", SCRIPTS["train"], []))
        if args.wfo:
                steps.append(("wfo", SCRIPTS["wfo"], args.wfo_args))
        if args.learn:
                steps.append(("learn", SCRIPTS["learn"], []))
        if args.signal:
                steps.append(("signal", SCRIPTS["signal"], []))

        if not steps:
                print("Nothing selected. Try one of:")
                print("  python rebuild_all.py --all")
                print("  python rebuild_all.py --features --train --wfo --learn")
                return 0

        # Run
        for name, script, extra in steps:
                rc = run_step(name, script, extra_args=extra, check=True)
                if rc != 0:
                        print(f"\n[STOP] Pipeline stopped at step '{name}' (rc={rc}).")
                        return rc

        print("\n" + "=" * 90)
        print("[OK] Rebuild pipeline complete.")
        print("=" * 90)
        return 0


if __name__ == "__main__":
        raise SystemExit(main())