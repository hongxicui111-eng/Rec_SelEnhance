"""Durable action/observation records for one autonomous task.

State checkpoints are atomic; full observations live in artifacts rather than
being copied into the JSONL event stream or every subsequent prompt.
"""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid


def _json_safe(value):
    # Diverged runs are evidence, not valid numeric evaluations. Preserve them
    # explicitly without emitting non-standard JSON numeric literals.
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def json_text(value):
    return json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, allow_nan=False)


class RuntimeSession:
    def __init__(self, log_dir, session_id=None):
        self.session_id = session_id or "session_" + uuid.uuid4().hex
        if not isinstance(self.session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.session_id):
            raise ValueError("Invalid runtime session ID")
        self.path = Path(log_dir).expanduser().resolve() / "agent_sessions" / self.session_id
        self.directory = self.path
        self.path.mkdir(parents=True, exist_ok=True)
        self.artifact_dir = self.path / "artifacts"
        self.artifact_dir.mkdir(exist_ok=True)
        self.event_path = self.path / "events.jsonl"
        self.state_path = self.path / "state.json"
        self._lock = threading.RLock()

    @staticmethod
    def _atomic_write(path, value):
        encoded = json_text(value)
        fd, temporary = tempfile.mkstemp(prefix=".pending_", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def events(self):
        if not self.event_path.exists():
            return []
        lines = self.event_path.read_bytes().splitlines(keepends=True)
        events = []
        for index, line in enumerate(lines):
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                break
            try:
                event = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if index == len(lines) - 1 and not line.endswith(b"\n"):
                    break  # A torn final append is not evidence of a completed action.
                raise ValueError("Runtime event stream is corrupt") from None
            if not isinstance(event, dict) or event.get("session_id") != self.session_id:
                raise ValueError("Runtime event belongs to another session")
            events.append(event)
        return events

    def append(self, kind, payload):
        if not isinstance(kind, str) or not kind:
            raise ValueError("Event kind must be a non-empty string")
        event = {
            "event_id": "event_" + uuid.uuid4().hex,
            "session_id": self.session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kind": kind, "payload": payload,
        }
        line = (json_text(event) + "\n").encode("utf-8")
        with self._lock:
            if self.event_path.exists():
                previous = self.event_path.read_bytes()
                if previous and not previous.endswith(b"\n"):
                    cut = previous.rfind(b"\n") + 1
                    tail = previous[cut:]
                    # Preserve the interrupted bytes before repairing the append boundary.
                    (self.artifact_dir / ("interrupted_event_" + uuid.uuid4().hex + ".bin")).write_bytes(tail)
                    with self.event_path.open("r+b") as handle:
                        handle.truncate(cut)
                        handle.flush()
                        os.fsync(handle.fileno())
            with self.event_path.open("ab") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return event

    def write_artifact(self, kind, value):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", kind):
            raise ValueError("Invalid artifact kind")
        path = self.artifact_dir / f"{kind}_{uuid.uuid4().hex}.json"
        self._atomic_write(path, value)
        return str(path)

    def observe(self, result, action_id=None):
        if not isinstance(result, dict):
            raise ValueError("Observation result must be an object")
        content = json_text(result)
        observation = {
            "obs_id": "obs_" + uuid.uuid4().hex,
            "session_id": self.session_id,
            "action_id": action_id,
            "status": result.get("status", "UNKNOWN"),
            "terminal": result.get("terminal") is True,
            "artifact_path": self.write_artifact("observation", result),
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "size_chars": len(content),
        }
        self.append("observation", observation)
        return observation

    def read_observation(self, observation):
        if isinstance(observation, str):
            observation = next((event["payload"] for event in self.events()
                                if event["kind"] == "observation"
                                and event["payload"].get("obs_id") == observation), None)
        if not isinstance(observation, dict):
            raise ValueError("Unknown observation")
        path = Path(observation["artifact_path"]).resolve()
        if not path.is_relative_to(self.artifact_dir.resolve()):
            raise ValueError("Observation artifact is outside this session")
        result = json.loads(path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(json_text(result).encode("utf-8")).hexdigest()
        if digest != observation.get("content_sha256"):
            raise ValueError("Observation artifact checksum mismatch")
        return result

    def save_state(self, state):
        if not isinstance(state, dict):
            raise ValueError("Runtime state must be an object")
        state = {**state, "session_id": self.session_id}
        with self._lock:
            self._atomic_write(self.state_path, state)

    def load_state(self):
        if not self.state_path.exists():
            return {}
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("session_id") != self.session_id:
            raise ValueError("Invalid runtime state/session identity")
        return state
