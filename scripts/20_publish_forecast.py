"""Make the daily forecast on this computer and publish it for the app.

    python scripts/20_publish_forecast.py

OpenAQ refuses requests from GitHub's servers (HTTP 403), so this runs where
the API key already works. It keeps a small separate clone of the
forecast-data branch in data/interim/published, so the project folder, its
branch and any unfinished work are never touched. scripts/schedule_forecast.ps1
runs it every evening on Windows.
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = ROOT / "data" / "interim" / "published"
LOG = ROOT / "data" / "interim" / "publish_forecast.log"
LOCK = ROOT / "second_model" / "locked.json"
BRANCH = "forecast-data"
FILES = ("forecast_latest.json", "forecast_log.csv")
# Under pythonw each child would otherwise flash a console window.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run(args, cwd, ok=(0,)):
    p = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       creationflags=NO_WINDOW)
    if p.returncode not in ok:
        raise RuntimeError(f"{' '.join(map(str, args[:3]))} failed:\n"
                           f"{p.stdout[-1500:]}{p.stderr[-1500:]}")
    return p


def git(*args, cwd, ok=(0,)):
    return run(["git", *args], cwd, ok)


def prepare(root=ROOT, folder=PUBLISHED):
    """An up-to-date clone of the forecast branch, created on first use."""
    if (folder / ".git").exists():
        # A forecast whose push failed earlier is still committed here, so this
        # only moves forward and never resets.
        if git("ls-remote", "--exit-code", "--heads", "origin", BRANCH,
               cwd=folder, ok=(0, 2)).returncode == 0:
            git("fetch", "origin", BRANCH, cwd=folder)
            git("merge", "--ff-only", "FETCH_HEAD", cwd=folder)
        return folder

    url = git("remote", "get-url", "origin", cwd=root).stdout.strip()
    folder.parent.mkdir(parents=True, exist_ok=True)
    # 2 means the branch does not exist yet; any other error stops the run.
    if git("ls-remote", "--exit-code", "--heads", url, BRANCH,
           cwd=root, ok=(0, 2)).returncode == 0:
        git("clone", "--single-branch", "--branch", BRANCH, url, folder, cwd=root)
    else:
        git("init", folder, cwd=root)
        git("symbolic-ref", "HEAD", f"refs/heads/{BRANCH}", cwd=folder)
        git("remote", "add", "origin", url, cwd=folder)
    for key in ("user.name", "user.email"):
        value = git("config", key, cwd=root, ok=(0, 1)).stdout.strip()
        if value:
            git("config", key, value, cwd=folder)
    return folder


def make_forecast(folder, script="19_daily_forecast.py", *args):
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    print(run([python, ROOT / "scripts" / script, *args, "--out", folder], ROOT).stdout)


def publish(folder):
    git("add", *FILES, cwd=folder)
    if (folder / "second").exists():
        git("add", "second", cwd=folder)
    if git("diff", "--cached", "--quiet", cwd=folder, ok=(0, 1)).returncode:
        git("commit", "-m", f"Forecast issued {datetime.now():%Y-%m-%d %H:%M}",
            cwd=folder)
    git("push", "origin", BRANCH, cwd=folder)


def second_model(folder):
    """The contest's other forecast. The app's own forecast is already out, so
    a failure here is written down and nothing else."""
    if not LOCK.exists():
        return
    try:
        make_forecast(folder, "23_contest.py", "daily")
        publish(folder)
    except RuntimeError as e:
        print(f"Second model: {e}")


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None:             # pythonw has no console
        sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8")
    print(f"--- {datetime.now():%Y-%m-%d %H:%M}")
    try:
        folder = prepare()
        make_forecast(folder)
        publish(folder)
    except RuntimeError as e:
        print(e)
        sys.exit(1)
    second_model(folder)
    print("Published.")


if __name__ == "__main__":
    main()
