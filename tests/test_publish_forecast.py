"""Publishing touches only the forecast branch and never loses a forecast."""

import subprocess

import pytest


@pytest.fixture
def pub(script_module):
    return script_module("20_publish_forecast.py", "publish")


def sh(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A project clone with a remote, and unfinished work in it."""
    remote, work = tmp_path / "remote.git", tmp_path / "my project"
    sh("init", "--bare", str(remote), cwd=tmp_path)
    sh("init", str(work), cwd=tmp_path)
    for k, v in (("user.name", "T"), ("user.email", "t@example.com")):
        sh("config", k, v, cwd=work)
    (work / "app.py").write_text("x")
    sh("add", ".", cwd=work)
    sh("commit", "-m", "start", cwd=work)
    sh("remote", "add", "origin", str(remote), cwd=work)
    (work / "draft.txt").write_text("unfinished")
    return remote, work


def issue(folder, text):
    (folder / "forecast_latest.json").write_text(text)
    with open(folder / "forecast_log.csv", "a") as fh:
        fh.write(text + "\n")


def test_first_run_then_later_runs(pub, repo, tmp_path):
    remote, work = repo
    folder = tmp_path / "published"
    head = sh("rev-parse", "HEAD", cwd=work)
    for text in ("one", "two"):
        pub.prepare(work, folder)
        issue(folder, text)
        pub.publish(folder)
    assert sh("show", "forecast-data:forecast_log.csv", cwd=remote) == "one\ntwo"
    assert sh("ls-tree", "--name-only", "forecast-data", cwd=remote).split() == list(pub.FILES)
    assert sh("rev-parse", "HEAD", cwd=work) == head
    assert sh("status", "--porcelain", cwd=work) == "?? draft.txt"


def test_a_new_computer_continues_the_log(pub, repo, tmp_path):
    remote, work = repo
    for name, text in (("a", "one"), ("b", "two")):
        folder = pub.prepare(work, tmp_path / name)
        issue(folder, text)
        pub.publish(folder)
    assert sh("show", "forecast-data:forecast_log.csv", cwd=remote) == "one\ntwo"


def test_a_failed_push_is_sent_next_time(pub, repo, tmp_path):
    remote, work = repo
    folder = pub.prepare(work, tmp_path / "published")
    issue(folder, "one")
    pub.publish(folder)
    issue(folder, "two")
    sh("remote", "set-url", "origin", str(tmp_path / "offline"), cwd=folder)
    with pytest.raises(RuntimeError):
        pub.publish(folder)
    sh("remote", "set-url", "origin", str(remote), cwd=folder)
    pub.prepare(work, folder)
    pub.publish(folder)
    assert sh("show", "forecast-data:forecast_log.csv", cwd=remote) == "one\ntwo"
