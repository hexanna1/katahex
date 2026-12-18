"""Planned selfplay stops and progress recorded by completed engine attempts."""

from contextlib import contextmanager, suppress
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile

from run_guard import request_lock


PAUSED = 75


class SelfplayDrain:
    def __init__(self, data_dir):
        self.path = data_dir / "selfplay-drain.json"

    def _read(self):
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}

    def state(self, info):
        slot = self._read()
        target = slot.get("target")
        if not target or any(target[key] != info.get(key) for key in ("pid", "started")):
            return {}
        return dict(target=target, requested=Path(slot["request"]).is_file())

    def request(self, target):
        with request_lock(self.path):
            slot = self._read()
            if not target or slot.get("target") != target:
                return False
            Path(slot["request"]).touch()
            return True

    @contextmanager
    def active(self, info, attempt):
        target = dict(pid=info["pid"], started=info["started"], attempt=attempt.name)
        with request_lock(self.path):
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(target=target, request=str(attempt / "drain"))))
            temporary.replace(self.path)
        try:
            yield
        finally:
            with request_lock(self.path):
                if self._read().get("target") == target:
                    self.path.unlink()


def pin_latest_model(source, destination):
    destination.mkdir()
    models = (path for path in source.rglob("*") if path.is_file()
              and path.name.endswith((".bin.gz", ".bin", "model.txt.gz", "model.txt")))
    latest = max(models, key=lambda path: path.stat().st_mtime_ns, default=None)
    if latest is None:
        return  # The engine uses its random evaluator when there are no models.
    pinned = destination / latest.relative_to(source)
    pinned.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(latest.resolve(), pinned)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(latest, pinned)


def save_plan(directory, models, config_files, plan):
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        pin_latest_model(models, staging / "models")
        for relative, contents in config_files.items():
            path = staging / "config" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        (staging / "plan.json").write_text(json.dumps(plan))
        staging.rename(directory)
    finally:
        with suppress(FileNotFoundError):
            shutil.rmtree(staging)


def publish_attempt(attempt, output):
    result_file = attempt / "result.json"
    if not result_file.is_file():
        return None

    result = json.loads(result_file.read_text())
    replay = attempt / "replay"
    # A retry moves only the files still in staging. Keep the result to credit the quota.
    for source in replay.rglob("*"):
        if not source.is_file():
            continue
        destination = output / source.relative_to(replay)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            source.replace(destination)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            temporary = destination.with_name(f".{destination.name}.{attempt.name}.tmp")
            shutil.copy2(source, temporary)
            temporary.replace(destination)
            source.unlink()
    return result
