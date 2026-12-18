"""Coordinate stop requests at shared training boundaries."""

import json

from run_guard import request_lock


def consume_round_stop(path, info):
    with request_lock(path):
        try:
            request = json.loads(path.read_text())
        except FileNotFoundError:
            return False
        if any(request.get(key) != info[key] for key in ("pid", "started")):
            return False
        path.unlink()
        return True


class LearnerStop:
    def __init__(self, directory):
        self.path = directory / "learner-stop.json"

    def read(self):
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}

    def _save(self, target, requested):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(target=target, requested=requested)) + "\n")
        temporary.replace(self.path)

    def begin(self, info, learner, round_start):
        target = dict(pid=info["pid"], started=info["started"], learner=learner, round_start=round_start)
        with request_lock(self.path):
            self._save(target, False)

    def request(self, target, requested):
        with request_lock(self.path):
            if self.read().get("target") != target:
                return False
            self._save(target, requested)
            return True

    def finish(self):
        with request_lock(self.path):
            requested = self.read()["requested"]
            self.path.unlink()
            return requested
