"""Run the PA4 pipelines on Modal (one RTX PRO 6000 Blackwell GPU, torch cu128).

    pip install modal && modal setup                               # once
    modal run --detach modal_app.py --task 0                       # course data + prefix banks (GPU)
    modal run --detach modal_app.py --task 1                       # compression
    modal run --detach modal_app.py --task 2                       # attention / KV
    modal run --detach modal_app.py --task 3                       # speculative decoding
    modal run modal_app.py --task 3 --only validate                # a single step
    modal run modal_app.py --smoke-test                            # unit tests on the GPU image (tiny models)
    modal volume get atml-pa4 results results                      # fetch results (repeat for ids/)

One function call runs a task's steps (scripts/pipeline.py) in order inside ONE container; finished steps
are skipped. State (data/, outputs/, results/, ids/, HF cache) lives on the v2 Volume `atml-pa4`, so a
retry after preemption resumes from the last finished step (and resumable steps from their last record).
Run one task at a time. Follow progress with `modal app logs atml-pa4`.
"""
import os

import modal

APP = "atml-pa4"
VOL = "/vol"
REPO = "/root/ATML_PA4"
SEED = "/root/seed"                              # committed ids/ and results/ from the repo
STATE = ("data", "outputs", "results", "ids")    # live on the volume, symlinked into the repo
GPU = "RTX-PRO-6000"                             # Blackwell (sm_120): needs a CUDA 12.8 PyTorch build

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements("requirements.txt")
    .env({"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(".", REPO, ignore=["data", "outputs", "results", "ids", ".git", ".venv", "venv",
                                      "**/__pycache__", "report"])
    .add_local_dir("ids", f"{SEED}/ids")
    .add_local_dir("results", f"{SEED}/results")
)
vol = modal.Volume.from_name("atml-pa4", create_if_missing=True, version=2)
app = modal.App(APP, image=image)
RETRIES = modal.Retries(initial_delay=0.0, max_retries=3)


def _setup():
    import shutil
    import sys
    for d in STATE:
        target = f"{VOL}/{d}"
        os.makedirs(target, exist_ok=True)
        if os.path.isdir(f"{SEED}/{d}"):
            for root, _, files in os.walk(f"{SEED}/{d}"):
                for f in files:
                    src = os.path.join(root, f)
                    dst = os.path.join(target, os.path.relpath(src, f"{SEED}/{d}"))
                    if not os.path.exists(dst):
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(src, dst)
        link = f"{REPO}/{d}"
        if not os.path.islink(link):
            shutil.rmtree(link, ignore_errors=True)
            os.symlink(target, link)
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=24 * 3600, volumes={VOL: vol}, retries=RETRIES,
              single_use_containers=True)
def run_task(task: int, force: bool = False, only: str = ""):
    _setup()
    if force:   # only the first attempt of a --force run starts over; a retry resumes
        marker = f"{VOL}/.force_{modal.current_function_call_id()}"
        if os.path.exists(marker):
            force = False
        else:
            open(marker, "w").close()
            vol.commit()
    from scripts.pipeline import call, pending
    for s in pending(task, force, only.split(",") if only else None):
        print(f"[step] {s.name}: {s.module} {' '.join(s.args(force))}", flush=True)
        try:
            call(s.module, s.args(force))
        finally:
            vol.commit()
    print(f"task {task}: all steps finished", flush=True)


@app.function(gpu=GPU, cpu=4, memory=32768, timeout=3600, volumes={VOL: vol})
def smoke():
    """Unit tests (tiny random models, no downloads) + environment record."""
    import subprocess
    import sys
    _setup()
    subprocess.check_call([sys.executable, "-m", "pytest", "-q", "tests"])
    subprocess.check_call([sys.executable, "-m", "scripts.record_env", "--tag", "smoke"])
    vol.commit()


@app.local_entrypoint()
def main(task: int = -1, force: bool = False, only: str = "", gpu: str = GPU, smoke_test: bool = False):
    if smoke_test or task < 0:
        smoke.remote()
        return
    run_task.with_options(gpu=gpu).spawn(task, force, only).get()
