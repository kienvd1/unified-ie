"""download.sh: what it would fetch from the repo's download.txt, and how it fetches, skips and repairs a
zip, against a web server on this machine. The Hugging Face model lines are only listed here (DRY=1)."""
import functools
import http.server
import os
import shutil
import stat
import subprocess
import sys
import threading
import zipfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASH = "/bin/bash" if os.path.exists("/bin/bash") else "bash"


def run(work, **env):
    tools = work.parent / "bin"
    tools.mkdir(exist_ok=True)
    python = tools / "python3"
    python.write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    clean = {k: v for k, v in os.environ.items() if k not in ("VENV", "DRY", "ONLY") and not k.lower().endswith("_proxy")}
    clean.update(PATH=f"{tools}:/bin:/usr/bin:/usr/sbin:/sbin", **env)
    out = subprocess.run([BASH, str(work / "download.sh")], env=clean, capture_output=True, text=True, timeout=120)
    out.text = out.stdout + out.stderr
    return out


@pytest.fixture
def listed(tmp_path):
    """download.sh next to the repo's own download.txt"""
    work = tmp_path / "work"
    work.mkdir()
    for name in ("download.sh", "download.txt"):
        shutil.copy(os.path.join(REPO, name), work)
    return work


@pytest.fixture
def site(tmp_path):
    """download.sh next to a download.txt that names one zip on a local web server: (folder, zip bytes, requests seen)"""
    served = tmp_path / "served"
    served.mkdir()
    with zipfile.ZipFile(served / "data.zip", "w") as z:
        z.writestr("data/rows.txt", "row\n" * 20000)
    seen = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(served)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(os.path.join(REPO, "download.sh"), work)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    (work / "download.txt").write_text(f"#datasets\n--url {url}/data.zip /mnt/local/@PROJECT@/unified-ie/sub/data.zip\n"
                                       f"--url {url}/missing.zip /mnt/local/@PROJECT@/unified-ie/missing.zip\n")
    yield work, (served / "data.zip").read_bytes(), seen
    server.shutdown()


def test_dry_run_lists_everything(listed):
    out = run(listed, DRY="1")
    assert out.returncode == 0, out.text
    lines = out.stdout.splitlines()
    assert [line.split(" -> ")[1] for line in lines if line.startswith("fetch ")] == [
        "processed_data.zip", "mt_v2.zip", "specific_domain.zip", "vietnamese.zip"]
    assert [line for line in lines if line.startswith("model ")] == [
        "model Qwen/Qwen3-0.6B -> models/Qwen3-0.6B",
        "model Qwen/Qwen3-4B-Instruct-2507 -> models/Qwen3-4B-Instruct-2507"]
    assert sorted(os.listdir(listed)) == ["download.sh", "download.txt"]


def test_only_filters(listed):
    out = run(listed, DRY="1", ONLY="vietnamese")
    assert out.stdout.splitlines() == [
        "fetch https://huggingface.co/datasets/datht/unified-ie/resolve/main/vietnamese.zip -> vietnamese.zip"]


def test_fetches_then_skips(site):
    work, content, seen = site
    out = run(work, ONLY="data.zip")
    assert out.returncode == 0, out.text
    assert (work / "sub" / "data.zip").read_bytes() == content
    assert seen == ["/data.zip"]
    again = run(work, ONLY="data.zip")
    assert again.returncode == 0 and "have sub/data.zip" in again.stdout
    assert seen == ["/data.zip"]


@pytest.mark.parametrize("left_behind", [lambda content: content[:100], lambda content: b"x" * len(content)],
                         ids=["cut off", "full size but broken"])
def test_a_bad_file_is_replaced(site, left_behind):
    work, content, _ = site
    (work / "sub").mkdir()
    (work / "sub" / "data.zip").write_bytes(left_behind(content))
    out = run(work, ONLY="data.zip")
    assert out.returncode == 0, out.text
    assert (work / "sub" / "data.zip").read_bytes() == content


def test_a_failed_download_is_reported_and_the_rest_goes_on(site):
    work, content, _ = site
    out = run(work)
    assert out.returncode == 1
    assert "FAILED" in out.text and "missing.zip" in out.text
    assert (work / "sub" / "data.zip").read_bytes() == content
    assert not (work / "missing.zip").exists()
