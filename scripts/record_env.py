"""Write the software/hardware record for the reported runs: python -m scripts.record_env [--tag modal]."""
import argparse
import subprocess
import sys

from common.io import write_json, repo_path
from common.runtime import env_record


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="run")
    a = p.parse_args(argv)
    rec = env_record()
    rec["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    write_json(repo_path(f"results/env_{a.tag}.json"), rec)
    print({k: v for k, v in rec.items() if k != "pip_freeze"})


if __name__ == "__main__":
    main()
