"""Fetch the course data repository at its pinned commit and materialise the locked files.

python -m scripts.fetch_data --public          # Task 1/3 public selections (internet + HF access)
python -m scripts.fetch_data --prefix-banks    # Task 3 teacher / original-draft banks (CUDA GPU)
python -m scripts.fetch_data --check           # course check_setup.py + validate_assets.py

The course repository is cloned to data/atml-pa4-datasets (git-ignored). Its setup script resolves
each Hugging Face repo to a commit SHA on first run (data/local_source_revisions.json); that lock is
copied to ids/local_source_revisions.json so it is committed with the results and used by
common.runtime.load_model/load_tokenizer.
"""
import argparse
import shutil
import subprocess
import sys

from common.io import load_yaml, repo_path


def ensure_clone(cfg):
    dest = repo_path(cfg["paths"]["course_repo"])
    url, commit = cfg["course_data_repo"]["url"], cfg["course_data_repo"]["commit"]
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", "-q", url, str(dest)])
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest).decode().strip()
    if head != commit:
        subprocess.check_call(["git", "fetch", "-q", "origin", commit], cwd=dest)
        subprocess.check_call(["git", "checkout", "-q", commit], cwd=dest)
    print(f"[fetch_data] course data repo at {commit}", flush=True)
    return dest


def copy_lock(dest):
    lock = dest / "data" / "local_source_revisions.json"
    if lock.exists():
        shutil.copy2(lock, repo_path("ids/local_source_revisions.json"))
        print("[fetch_data] copied revision lock -> ids/local_source_revisions.json", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--public", action="store_true")
    p.add_argument("--prefix-banks", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    dest = ensure_clone(cfg)
    # Re-use a committed lock (ids/) so a fresh clone resolves the same HF commits.
    committed = repo_path("ids/local_source_revisions.json")
    lock = dest / "data" / "local_source_revisions.json"
    if committed.exists() and not lock.exists():
        shutil.copy2(committed, lock)
    run = lambda *args: subprocess.check_call([sys.executable, *args], cwd=dest)
    if a.public:
        run("scripts/setup_data.py", "--public")
    if a.prefix_banks:
        run("scripts/setup_data.py", "--prefix-banks")
    copy_lock(dest)
    if a.check:
        run("scripts/validate_assets.py")
        run("scripts/check_setup.py")


if __name__ == "__main__":
    main()
