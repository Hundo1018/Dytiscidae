"""Stage the #47 stable build in a new directory. Never install over live workers."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def stage(dest):
    dest = dest.resolve()
    if dest == ROOT or ROOT in dest.parents:
        raise ValueError("choose a new directory outside the checkout")
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("mojo/src", "mojo/tests", "dytiscidae"):
        shutil.copytree(ROOT / name, dest / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"))
    (dest / "mojo/build").mkdir()
    config = (ROOT / "mojo/pixi.toml").read_text()
    for old, new in [('max-nightly', 'max'), ('">=1.0.0b"', '"==1.2.0"'),
                     ('max = "*"', 'max = "==26.7.0"')]:
        if config.count(old) != 1:
            raise ValueError("review source manifest before staging: " + old)
        config = config.replace(old, new)
    (dest / "mojo/pixi.toml").write_text(config)
    return dest / "mojo"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    path = stage(args.destination)
    print(path)
    if args.build:
        for cmd in (["install"], ["run", "build-all"], ["run", "test"]):
            subprocess.run(["pixi", *cmd], cwd=path, check=True,
                           env=dict(os.environ, DYTISCIDAE_KERNEL_DIR=str(path / "build")))
        print("Candidate only. Validate with DYTISCIDAE_KERNEL_DIR=" + str(path / "build"))
