"""Bounded runtime observations and explicit diagnostics for the agent tool loop.

The copy used by diagnostics keeps ordinary project writes away from the working
tree. It is NOT an OS security sandbox: Python code can still access the host
filesystem/network. These tools do not accept arbitrary shell commands.
"""
import ast
import fnmatch
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time


class _ToolFailure(Exception):
    def __init__(self, code, message, *, blocked=False, retryable=True):
        super().__init__(message)
        self.code, self.blocked, self.retryable = code, blocked, retryable


class RuntimeInspectionTools:
    MAX_SCAN_ENTRIES = 4000
    MAX_SCAN_DEPTH = 6
    MAX_SOURCE_BYTES = 1024 * 1024
    MAX_DATA_BYTES = 64 * 1024
    MAX_COPY_BYTES = 16 * 1024 * 1024
    MAX_DIAGNOSTIC_LOG_BYTES = 4 * 1024 * 1024
    MAX_JSON_BYTES = 8 * 1024 * 1024
    EXCLUDED_DIRS = {
        ".git", ".hg", ".svn", "__pycache__", ".cache", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", ".venv", "venv", "env", "node_modules",
        "site-packages", "logs", "log", "evolve_logs", ".agent_runs",
        "rollback_snapshots", "source_snapshots",
    }
    TEXT_SUFFIXES = {
        ".py", ".pyi", ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".log",
        ".toml", ".yaml", ".yml", ".ini", ".cfg", ".sh", ".bash", ".js", ".jsx",
        ".ts", ".tsx", ".html", ".css", ".sql", ".xml", ".rst",
    }

    def __init__(self, project_root, data_roots=(), log_roots=(),
                 max_output_chars=12000, command_timeout=30, *,
                 data_inspector=None, blocked_read_paths=(), blocked_read_globs=(),
                 artifact_dir=None):
        self.project_root = Path(project_root).resolve()
        self.data_roots = tuple(Path(p).resolve() for p in data_roots)
        self.log_roots = tuple(Path(p).resolve() for p in log_roots)
        self.allowed_roots = (self.project_root, *self.data_roots, *self.log_roots)
        self.artifact_dir = Path(artifact_dir).resolve() if artifact_dir is not None else None
        self._artifact_roots = [self.artifact_dir] if self.artifact_dir is not None else []
        self.blocked_read_paths = tuple(
            (Path(p) if Path(p).is_absolute() else self.project_root / p).resolve()
            for p in blocked_read_paths
        )
        self.blocked_read_globs = tuple(blocked_read_globs)
        if any(not isinstance(pattern, str) or len(pattern) > 256 for pattern in self.blocked_read_globs):
            raise ValueError("blocked_read_globs must contain short filename patterns")
        self.max_output_chars = max(512, int(max_output_chars))
        self.command_timeout = max(0.1, min(float(command_timeout), 120.0))
        self.data_inspector = data_inspector

    def describe(self):
        integer = {"type": "integer", "minimum": 1}
        return [
            self._schema("list_files", "List one allowed directory with pagination; hidden caches/logs require an explicit path.",
                         {"path": {"type": "string", "default": "."}, "limit": integer,
                          "cursor": {"type": "integer", "minimum": 0}}),
            self._schema("find_files", "Find filenames of any type within one allowed root; bounded recursive scan, including data directories.",
                         {"pattern": {"type": "string"}, "root": {"type": "string"},
                          "limit": integer, "cursor": {"type": "integer", "minimum": 0}}, ["pattern"]),
            self._schema("read_file", "Read a bounded line range. Data/log files are sampled, not loaded in full; hashes state their scope.",
                         {"path": {"type": "string"}, "start_line": integer,
                          "end_line": integer, "limit": integer}, ["path"]),
            self._schema("read_json", "Read a JSON observation by RFC6901 pointer, e.g. /data/content for a saved source observation. "
                         "Objects/arrays return field indexes. Strings use whole-line pages, with explicit character offsets for long lines. "
                         "Use next_offset to continue; JSON excerpts do not replace read_file source evidence.",
                         {"path": {"type": "string"}, "pointer": {"type": "string", "default": ""},
                          "start_line": integer, "limit": integer,
                          "offset": {"type": "integer", "minimum": 0}}, ["path"]),
            self._schema("read_log", "Read a bounded .log/.jsonl byte window, defaulting to the tail. "
                         "Use next_offset with direction=backward for earlier evidence, or direction=forward from a chosen offset. "
                         "Partial lines/UTF-8 boundaries are explicit; log fragments are not source patch evidence.",
                         {"path": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
                          "limit": {"type": "integer", "minimum": 1, "maximum": 65536, "default": 8192},
                          "direction": {"type": "string", "enum": ["backward", "forward"], "default": "backward"}},
                         ["path"]),
            self._schema("search_code", "Search allowed text files, including explicit data/log paths. Results include exact file/line evidence.",
                         {"pattern": {"type": "string"}, "path": {"type": "string", "default": "."},
                          "literal": {"type": "boolean", "default": True}, "limit": integer}, ["pattern"]),
            self._schema("get_outline", "Return bounded Python class/function definitions with line numbers.",
                         {"path": {"type": "string"}, "limit": integer}, ["path"]),
            self._schema("inspect_environment", "Report interpreter, working directory, dependency availability and selected device settings; never API keys.",
                         {"modules": {"type": "array", "items": {"type": "string"}, "maxItems": 30}}),
            self._schema("inspect_data", "Stat declared train/validation inputs; test is only inspected when explicitly selected. Does not choose or change configuration.",
                         {"data_dir": {"type": "string"}, "data_name": {"type": "string"},
                          "eval_split": {"type": "string", "enum": ["validation", "val", "valid", "test"]}},
                         ["data_dir", "data_name"]),
            self._schema("run_diagnostic",
                         "Run compile/import or an explicit test_*.py script in a limited source copy with GPUs disabled. "
                         "This is NOT an OS sandbox, and a passing diagnostic is NOT a successful training evaluation.",
                         {"kind": {"type": "string", "enum": ["compile", "import", "test"]},
                          "path": {"type": "string"},
                          "argv": {"type": "array", "items": {"type": "string"}, "maxItems": 16}},
                         ["kind", "path"], mutating=True),
        ]

    @staticmethod
    def _schema(name, description, properties, required=(), mutating=False):
        return {"name": name, "description": description, "mutating": mutating,
                "parameters": {"type": "object", "properties": properties,
                               "required": list(required), "additionalProperties": False}}

    def execute(self, action, arguments=None):
        handlers = {
            "list_files": self._list_files, "find_files": self._find_files,
            "read_file": self._read_file, "read_json": self._read_json, "read_log": self._read_log,
            "search_code": self._search_code,
            "get_outline": self._get_outline, "inspect_environment": self._inspect_environment,
            "inspect_data": self._inspect_data, "run_diagnostic": self._run_diagnostic,
        }
        try:
            if action not in handlers:
                raise _ToolFailure("unknown_action", f"Unsupported inspection action: {action}")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise _ToolFailure("invalid_arguments", "Tool arguments must be an object")
            observation = handlers[action](**arguments)
        except _ToolFailure as exc:
            observation = self._observation(
                {"code": exc.code, "message": str(exc)},
                status="BLOCKED" if exc.blocked else "ERROR", retryable=exc.retryable)
        except (OSError, ValueError, TypeError, SyntaxError) as exc:
            observation = self._observation(
                {"code": type(exc).__name__, "message": str(exc)}, status="ERROR", retryable=True)
        except Exception as exc:
            observation = self._observation(
                {"code": type(exc).__name__, "message": str(exc)}, status="ERROR", retryable=False)
        return self._fit_output(observation)

    @staticmethod
    def _observation(data, evidence_refs=(), status="OK", retryable=False):
        return {"status": status, "data": data, "evidence_refs": list(evidence_refs),
                "retryable": retryable}

    def _fits(self, observation):
        return len(json.dumps(observation, ensure_ascii=False)) <= self.max_output_chars

    def _fit_output(self, observation):
        if self._fits(observation):
            return observation
        # Preserve structured JSON rather than slicing serialized evidence.
        data = observation["data"]
        if "stdout" in data:
            data["stdout_truncated"] = True
            while data["stdout"] and not self._fits(observation):
                data["stdout"] = data["stdout"][:len(data["stdout"]) // 2]
            if self._fits(observation):
                return observation
            compact = {key: data[key] for key in (
                "returncode", "log_path", "timed_out", "log_truncated", "is_os_sandbox") if key in data}
            compact.update(stdout="", stdout_truncated=True)
            smaller = self._observation(compact, status=observation["status"], retryable=observation["retryable"])
            if self._fits(smaller):
                return smaller
        for key in ("entries", "matches", "symbols", "inputs"):
            if isinstance(data.get(key), list):
                data["truncated"] = True
                while data[key] and not self._fits(observation):
                    data[key].pop()
                    if key == "entries":
                        data["next_cursor"] = data.get("cursor", 0) + len(data[key])
                    if key in ("matches", "symbols"):
                        observation["evidence_refs"] = observation["evidence_refs"][:len(data[key])]
                if self._fits(observation):
                    if key == "entries" and not data[key] and data.get("next_cursor") == data.get("cursor", 0):
                        break
                    return observation
        return self._observation(
            {"code": "output_budget_exceeded",
             "message": "Observation exceeds the output budget; request a narrower path/range or fewer results.",
             "truncated": True},
            status="ERROR", retryable=True)

    @staticmethod
    def _inside(path, root):
        return path == root or root in path.parents

    def _blocked_read(self, path):
        return (any(self._inside(path, blocked) for blocked in self.blocked_read_paths)
                or any(fnmatch.fnmatchcase(path.name, pattern) for pattern in self.blocked_read_globs))

    def _resolve(self, value=".", *, read=False, project_only=False):
        if not isinstance(value, str) or not value or "\x00" in value:
            raise _ToolFailure("invalid_path", "Path must be a non-empty string")
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        try:
            path = candidate.resolve()
        except (RuntimeError, OSError) as exc:
            raise _ToolFailure("invalid_path", f"Cannot resolve path: {exc}", blocked=True, retryable=False)
        roots = (self.project_root,) if project_only else (*self.allowed_roots, *self._artifact_roots)
        if not any(self._inside(path, root) for root in roots):
            raise _ToolFailure("path_outside_roots", "Resolved path is outside the allowed roots",
                               blocked=True, retryable=False)
        if read and (self._blocked_read(candidate) or self._blocked_read(path)):
            raise _ToolFailure("protected_read", "This file/directory is protected from content inspection",
                               blocked=True, retryable=False)
        return path

    @staticmethod
    def _integer(value, default, maximum, *, allow_zero=False):
        if value is None:
            return default
        minimum = 0 if allow_zero else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise _ToolFailure("invalid_limit", f"Expected an integer >= {minimum}")
        return min(value, maximum)

    def _is_data_or_log(self, path):
        if any(self._inside(path, root) for root in (*self.data_roots, *self.log_roots, *self._artifact_roots)):
            return True
        return any(part.lower() in {"data", "datasets", "logs", "log", ".agent_runs"}
                   for part in path.relative_to(self.project_root).parts[:-1]) if self._inside(path, self.project_root) else True

    def _file_info(self, path):
        try:
            resolved = self._resolve(str(path))
        except _ToolFailure:
            return {"name": path.name, "path": str(path), "kind": "symlink", "readable": False}
        info = resolved.stat()
        return {"name": path.name, "path": str(path),
                "kind": "directory" if stat.S_ISDIR(info.st_mode) else "file",
                "size_bytes": info.st_size,
                "readable": not (self._blocked_read(path) or self._blocked_read(resolved))}

    def _list_files(self, path=".", limit=50, cursor=0):
        directory = self._resolve(path)
        if not directory.is_dir():
            raise _ToolFailure("not_directory", f"Directory not found: {directory}")
        limit = self._integer(limit, 50, 200)
        cursor = self._integer(cursor, 0, self.MAX_SCAN_ENTRIES, allow_zero=True)
        items, scan_truncated = [], False
        with os.scandir(directory) as entries:
            for index, entry in enumerate(entries):
                if index >= self.MAX_SCAN_ENTRIES:
                    scan_truncated = True
                    break
                if entry.name in self.EXCLUDED_DIRS:
                    continue
                items.append(Path(entry.path))
        items.sort(key=lambda p: p.name)
        page = [self._file_info(p) for p in items[cursor:cursor + limit]]
        end = cursor + len(page)
        data = {"path": str(directory), "entries": page, "cursor": cursor,
                "next_cursor": end if end < len(items) else None,
                "truncated": end < len(items) or scan_truncated, "scan_truncated": scan_truncated}
        return self._observation(data, [{"path": str(directory), "kind": "directory"}])

    def _walk_files(self, root):
        files, visited, truncated = [], 0, False
        if root.is_file():
            return [root], False
        if not root.is_dir():
            raise _ToolFailure("not_found", f"Path not found: {root}")
        pending = [(root, 0)]
        while pending:
            current, depth = pending.pop()
            children = []
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        visited += 1
                        if visited > self.MAX_SCAN_ENTRIES:
                            return sorted(set(files)), True
                        candidate = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name in self.EXCLUDED_DIRS:
                                continue
                            if depth >= self.MAX_SCAN_DEPTH:
                                truncated = True
                            else:
                                children.append(candidate)
                            continue
                        try:
                            resolved = self._resolve(str(candidate))
                            if resolved.is_file():
                                files.append(candidate)
                        except (_ToolFailure, OSError):
                            continue
            except OSError:
                truncated = True
            pending.extend((child, depth + 1) for child in sorted(children, reverse=True))
        return sorted(set(files)), truncated

    def _find_files(self, pattern, root=None, limit=50, cursor=0):
        if not isinstance(pattern, str) or not pattern or len(pattern) > 256:
            raise _ToolFailure("invalid_pattern", "A non-empty filename pattern of at most 256 characters is required")
        directory = self._resolve(root or ".")
        limit = self._integer(limit, 50, 200)
        cursor = self._integer(cursor, 0, self.MAX_SCAN_ENTRIES, allow_zero=True)
        files, scan_truncated = self._walk_files(directory)
        matching = []
        for path in files:
            relative = str(path.relative_to(directory)) if self._inside(path, directory) else path.name
            patterns = [pattern, pattern[3:]] if pattern.startswith("**/") else [pattern]
            if any(fnmatch.fnmatchcase(relative, p) or fnmatch.fnmatchcase(path.name, p) for p in patterns):
                matching.append(path)
        page = [self._file_info(p) for p in matching[cursor:cursor + limit]]
        end = cursor + len(page)
        return self._observation(
            {"root": str(directory), "pattern": pattern, "entries": page, "cursor": cursor,
             "next_cursor": end if end < len(matching) else None,
             "truncated": end < len(matching) or scan_truncated, "scan_truncated": scan_truncated},
            [{"path": str(directory), "kind": "directory"}])

    def _read_prefix(self, path):
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise _ToolFailure("not_regular_file", "Only regular text files may be read", blocked=True)
        limit = self.MAX_DATA_BYTES if self._is_data_or_log(path) else self.MAX_SOURCE_BYTES
        with path.open("rb") as handle:
            raw = handle.read(limit + 1)
        full = len(raw) <= limit
        raw = raw[:limit]
        if b"\x00" in raw:
            raise _ToolFailure("binary_file", "Binary files are not returned as text")
        return raw, full, info

    def _read_file(self, path, start_line=1, end_line=None, limit=80):
        target = self._resolve(path, read=True)
        start = self._integer(start_line, 1, 1000000)
        max_lines = 50 if self._is_data_or_log(target) else 300
        count = self._integer(limit, min(80, max_lines), max_lines)
        end = self._integer(end_line, start + count - 1, 1000000)
        if end < start:
            raise _ToolFailure("invalid_range", "end_line must be >= start_line")
        end = min(end, start + count - 1)
        raw, full, info = self._read_prefix(target)
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        if not full and lines and not lines[-1].endswith(("\n", "\r")):
            lines.pop()
        if start > len(lines) and not full:
            raise _ToolFailure("range_scan_limit", "Requested range lies beyond the bounded file prefix; narrow the data input")
        if start > len(lines) + 1 and full:
            raise _ToolFailure("line_out_of_range", f"File contains only {len(lines)} lines")
        selected = lines[start - 1:end]
        while True:
            content = "".join(selected)
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            last_line = start + len(selected) - 1
            has_more = last_line < len(lines) or not full
            data = {
                "path": str(target), "start_line": start, "end_line": last_line,
                "content": content, "sha256": sha, "hash_scope": "returned_range",
                "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                "truncated": has_more, "next_line": last_line + 1 if has_more else None,
                "scan_truncated": not full,
            }
            if full and not self._is_data_or_log(target):
                data["file_sha256"] = hashlib.sha256(raw).hexdigest()
            ref = {"path": str(target), "sha256": sha, "hash_scope": "returned_range",
                   "start_line": start, "end_line": last_line}
            observation = self._observation(data, [ref])
            if self._fits(observation):
                return observation
            if not selected:
                raise _ToolFailure("output_budget_exceeded", "Path/range metadata exceeds the output budget")
            if len(selected) == 1:
                raise _ToolFailure("line_too_long", "One complete line exceeds the output budget; raw content was not truncated")
            selected.pop()

    def _read_log(self, path, offset=None, limit=8192, direction="backward"):
        target = self._resolve(path, read=True)
        if target.suffix.lower() not in (".log", ".jsonl"):
            raise _ToolFailure("unsupported_log", "Byte-window reads are limited to .log and .jsonl evidence")
        if direction not in ("backward", "forward"):
            raise _ToolFailure("invalid_direction", "Select backward or forward log pagination")
        count = self._integer(limit, 8192, self.MAX_DATA_BYTES)
        if not target.is_file():
            raise _ToolFailure("not_regular_file", "Select an existing regular log file")
        with target.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise _ToolFailure("not_regular_file", "Only regular log files may be read", blocked=True)
            size = info.st_size
            cursor = (size if direction == "backward" else 0) if offset is None else offset
            if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= size:
                raise _ToolFailure("invalid_offset", "Log offset must be a byte position within the file")
            start = max(0, cursor - count) if direction == "backward" else cursor
            end = cursor if direction == "backward" else min(size, cursor + count)
            before = b""
            if start:
                handle.seek(start - 1)
                before = handle.read(1)
            handle.seek(start)
            raw = handle.read(end - start)
        end = start + len(raw)
        if b"\x00" in raw:
            raise _ToolFailure("binary_file", "Selected log window contains binary data")

        def observation(length):
            if direction == "backward":
                skipped = len(raw) - length
                chunk = raw[skipped:]
                first, last = start + skipped, end
                preceding = raw[skipped - 1:skipped] if skipped else before
                next_offset = first if first > 0 else None
            else:
                chunk = raw[:length]
                first, last, preceding = start, start + length, before
                next_offset = last if last < size else None
            start_partial = bool(chunk) and first > 0 and preceding not in (b"\n", b"\r")
            end_partial = bool(chunk) and last < size and chunk[-1:] not in (b"\n", b"\r")
            digest = hashlib.sha256(chunk).hexdigest()
            data = {
                "path": str(target), "content": chunk.decode("utf-8", errors="replace"),
                "start_byte": first, "end_byte": last, "offset_unit": "byte",
                "direction": direction, "next_offset": next_offset,
                "file_size_bytes": size, "truncated": first > 0 or last < size,
                "partial_line": start_partial or end_partial,
                "start_partial_line": start_partial, "end_partial_line": end_partial,
                "encoding": "utf-8", "decode_errors": "replace", "patch_evidence": False,
                "sha256": digest, "hash_scope": "returned_byte_range",
            }
            return self._observation(data, [{
                "path": str(target), "start_byte": first, "end_byte": last,
                "sha256": digest, "hash_scope": "returned_byte_range",
            }])

        result = observation(len(raw))
        if self._fits(result):
            return result
        # A smaller response still covers a contiguous byte window. Tail reads
        # retain the newest bytes, and the cursor includes all omitted bytes in
        # the next page rather than silently skipping them.
        low, high, best = 1, len(raw), None
        while low <= high:
            middle = (low + high) // 2
            result = observation(middle)
            if self._fits(result):
                best = result
                low = middle + 1
            else:
                high = middle - 1
        if best is None:
            raise _ToolFailure("output_budget_exceeded", "Log-window metadata exceeds the output budget")
        return best

    @staticmethod
    def _json_pointer(value, pointer):
        if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
            raise _ToolFailure("invalid_pointer", "Use an empty pointer or RFC6901 /field/path")
        if not pointer:
            return value
        for encoded in pointer[1:].split("/"):
            if re.search(r"~(?![01])", encoded):
                raise _ToolFailure("invalid_pointer", "RFC6901 escapes must be ~0 or ~1")
            token = encoded.replace("~1", "/").replace("~0", "~")
            if isinstance(value, dict):
                if token not in value:
                    raise _ToolFailure("pointer_not_found", f"JSON field not found: {token}")
                value = value[token]
            elif isinstance(value, list):
                if not re.fullmatch(r"0|[1-9][0-9]*", token) or int(token) >= len(value):
                    raise _ToolFailure("pointer_not_found", "JSON array index is out of range")
                value = value[int(token)]
            else:
                raise _ToolFailure("pointer_not_found", "Cannot descend into a scalar JSON value")
        return value

    @staticmethod
    def _json_kind(value):
        if isinstance(value, dict):
            return "object"
        if isinstance(value, list):
            return "array"
        if isinstance(value, str):
            return "string"
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        return "number"

    def _read_json(self, path, pointer="", start_line=1, limit=80, offset=None):
        target = self._resolve(path, read=True)
        if not target.is_file():
            raise _ToolFailure("not_regular_file", "Select a regular JSON observation file")
        is_data = any(self._inside(target, root) for root in self.data_roots)
        if self._inside(target, self.project_root):
            is_data = is_data or any(
                part.lower() in {"data", "datasets"}
                for part in target.relative_to(self.project_root).parts[:-1])
        byte_limit = self.MAX_DATA_BYTES if is_data else self.MAX_JSON_BYTES
        with target.open("rb") as handle:
            raw = handle.read(byte_limit + 1)
        if len(raw) > byte_limit:
            raise _ToolFailure(
                "json_size_limit",
                f"JSON exceeds the {byte_limit}-byte parsing budget; use the original bounded log/source evidence instead")
        document = json.loads(raw.decode("utf-8"))
        value = self._json_pointer(document, pointer)
        count = self._integer(limit, 80, 300)
        start_line = self._integer(start_line, 1, 1000000)
        if offset is not None:
            offset = self._integer(offset, 0, self.MAX_JSON_BYTES, allow_zero=True)
        file_hash = hashlib.sha256(raw).hexdigest()
        base = {"path": str(target), "pointer": pointer, "field_type": self._json_kind(value),
                "file_sha256": file_hash, "patch_evidence": False}
        if isinstance(value, str):
            return self._json_string_page(value, base, start_line, count, offset)
        if start_line != 1:
            raise _ToolFailure("invalid_range", "start_line only applies to JSON string fields")
        if isinstance(value, (dict, list)):
            pairs = list(value.items()) if isinstance(value, dict) else list(enumerate(value))
            cursor = offset or 0
            if cursor > len(pairs):
                raise _ToolFailure("invalid_offset", "Offset is beyond the selected JSON field")
            entries = []
            for key, child in pairs[cursor:cursor + count]:
                encoded = str(key).replace("~", "~0").replace("/", "~1")
                entry = {"key": key, "pointer": pointer + "/" + encoded, "type": self._json_kind(child)}
                if isinstance(child, (dict, list, str)):
                    entry["length"] = len(child)
                if not isinstance(child, (dict, list, str)) or (isinstance(child, str) and len(child) <= 120):
                    entry["value"] = child
                entries.append(entry)
            while True:
                end = cursor + len(entries)
                data = {**base, "entries": entries, "offset": cursor,
                        "offset_unit": "entry", "next_offset": end if end < len(pairs) else None,
                        "truncated": end < len(pairs), "field_length": len(pairs)}
                observation = self._observation(data, [{"path": base["path"], "pointer": pointer,
                                                        "sha256": file_hash, "hash_scope": "file"}])
                if self._fits(observation):
                    return observation
                if not entries:
                    raise _ToolFailure("output_budget_exceeded", "JSON field metadata exceeds the output budget")
                if len(entries) == 1:
                    raise _ToolFailure("output_budget_exceeded", "One JSON field index exceeds the output budget")
                entries.pop()
        if offset not in (None, 0):
            raise _ToolFailure("invalid_offset", "Scalar JSON fields do not have an offset")
        return self._observation({**base, "value": value, "truncated": False, "next_offset": None},
                                 [{"path": base["path"], "pointer": pointer,
                                   "sha256": file_hash, "hash_scope": "file"}])

    def _json_string_page(self, value, base, start_line, limit, offset):
        if offset is not None and start_line != 1:
            raise _ToolFailure("invalid_range", "Choose start_line or character offset, not both")
        lines = value.splitlines(keepends=True)
        if offset is None:
            if start_line > len(lines) + 1:
                raise _ToolFailure("line_out_of_range", f"JSON string contains only {len(lines)} lines")
            start = sum(len(line) for line in lines[:start_line - 1])
        else:
            start = offset
        if start > len(value):
            raise _ToolFailure("invalid_offset", "Offset is beyond the JSON string")
        first_line = value.count("\n", 0, start) + 1
        ends, position = [], start
        for line in value[start:].splitlines(keepends=True)[:limit]:
            position += len(line)
            ends.append(position)
        if not ends:
            ends = [start]

        def observation(end):
            content = value[start:end]
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            partial = ((start > 0 and value[start - 1:start] not in ("\n", "\r"))
                       or (end < len(value) and value[end - 1:end] not in ("\n", "\r")))
            data = {**base, "content": content, "offset": start, "offset_unit": "character",
                    "next_offset": end if end < len(value) else None,
                    "start_line": first_line,
                    "end_line": first_line + content.count("\n") - (1 if content.endswith("\n") else 0),
                    "field_length": len(value), "truncated": end < len(value),
                    "partial_line": partial, "sha256": digest, "hash_scope": "returned_field_range"}
            return self._observation(data, [{"path": base["path"], "pointer": base["pointer"],
                                            "offset": start, "end_offset": end,
                                            "sha256": digest, "hash_scope": "returned_field_range"}])

        first, last, whole_lines = 0, len(ends) - 1, None
        while first <= last:
            middle = (first + last) // 2
            result = observation(ends[middle])
            if self._fits(result):
                whole_lines = result
                first = middle + 1
            else:
                last = middle - 1
        if whole_lines is not None:
            return whole_lines
        # JSON log/string fields may contain one enormous escaped line. Unlike
        # source read_file, these use explicit character offsets for continuation.
        low, high, best = start + 1, ends[0], None
        while low <= high:
            middle = (low + high) // 2
            result = observation(middle)
            if self._fits(result):
                best = result
                low = middle + 1
            else:
                high = middle - 1
        if best is None:
            raise _ToolFailure("output_budget_exceeded", "JSON field metadata exceeds the output budget")
        return best

    def _search_code(self, pattern, path=".", literal=True, limit=30):
        if not isinstance(pattern, str) or not pattern or len(pattern) > 256:
            raise _ToolFailure("invalid_pattern", "Search pattern must contain 1–256 characters")
        if not isinstance(literal, bool):
            raise _ToolFailure("invalid_arguments", "literal must be boolean")
        root = self._resolve(path, read=True)
        limit = self._integer(limit, 30, 100)
        files, scan_truncated = self._walk_files(root)
        protected_targets = {p.resolve() for p in files if self._blocked_read(p)}
        eligible = [p for p in files if not self._blocked_read(p) and not self._blocked_read(p.resolve())
                    and p.resolve() not in protected_targets
                    and (p.suffix.lower() in self.TEXT_SUFFIXES or not p.suffix)]
        if not literal:
            return self._regex_search(pattern, root, eligible, limit, scan_truncated)
        matches, refs, scanned, bytes_read = [], [], 0, 0
        for target in eligible:
            if bytes_read >= 2 * self.MAX_SOURCE_BYTES:
                scan_truncated = True
                break
            try:
                raw, full, _ = self._read_prefix(target)
            except (_ToolFailure, OSError):
                continue
            bytes_read += len(raw)
            scanned += 1
            scan_truncated = scan_truncated or not full
            for number, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                if pattern in line:
                    content = line[:1000]
                    sha = hashlib.sha256(content.encode()).hexdigest()
                    matches.append({"path": str(target), "line": number, "text": content,
                                    "line_truncated": len(line) > len(content)})
                    refs.append({"path": str(target), "start_line": number, "end_line": number,
                                 "sha256": sha, "hash_scope": "returned_range"})
                    if len(matches) >= limit:
                        return self._observation(
                            {"matches": matches, "truncated": True, "scan_truncated": scan_truncated,
                             "scanned_files": scanned}, refs)
        return self._observation({"matches": matches, "truncated": scan_truncated,
                                  "scan_truncated": scan_truncated, "scanned_files": scanned}, refs)

    def _regex_search(self, pattern, root, files, limit, scan_truncated):
        # Python's regex engine has no timeout; run user patterns in a bounded
        # subprocess so pathological expressions cannot stall the controller.
        try:
            re.compile(pattern)
        except re.error as exc:
            raise _ToolFailure("invalid_pattern", str(exc))
        payload = {"pattern": pattern, "files": [
            {"path": str(p), "max_bytes": self.MAX_DATA_BYTES if self._is_data_or_log(p) else self.MAX_SOURCE_BYTES}
            for p in files], "limit": limit}
        code = (
            "import json,re,sys\n"
            "q=json.load(sys.stdin); rx=re.compile(q['pattern']); matches=[]; scanned=0; total=0; truncated=False\n"
            "for f in q['files']:\n"
            " if total>=2097152 or len(matches)>=q['limit']: truncated=True; break\n"
            " try:\n"
            "  with open(f['path'],'rb') as h: raw=h.read(f['max_bytes']+1)\n"
            " except OSError: continue\n"
            " if b'\\x00' in raw: continue\n"
            " truncated=truncated or len(raw)>f['max_bytes']; raw=raw[:f['max_bytes']]\n"
            " scanned+=1; total+=len(raw)\n"
            " for n,line in enumerate(raw.decode('utf-8','replace').splitlines(),1):\n"
            "  if rx.search(line):\n"
            "   matches.append({'path':f['path'],'line':n,'text':line[:1000],'line_truncated':len(line)>1000})\n"
            "   if len(matches)>=q['limit']: truncated=True; break\n"
            "print(json.dumps({'matches':matches,'scanned_files':scanned,'truncated':truncated}))\n"
        )
        try:
            result = subprocess.run([sys.executable, "-I", "-c", code], input=json.dumps(payload),
                                    text=True, capture_output=True, timeout=min(self.command_timeout, 3),
                                    env=self._diagnostic_env())
        except subprocess.TimeoutExpired:
            raise _ToolFailure("regex_timeout", "Regex search exceeded its bounded runtime; use a simpler/literal pattern")
        if result.returncode:
            raise _ToolFailure("regex_error", result.stderr[-1000:])
        data = json.loads(result.stdout)
        data["scan_truncated"] = scan_truncated or data["truncated"]
        data["truncated"] = data["scan_truncated"]
        refs = [{"path": m["path"], "start_line": m["line"], "end_line": m["line"],
                 "sha256": hashlib.sha256(m["text"].encode()).hexdigest(), "hash_scope": "returned_range"}
                for m in data["matches"]]
        return self._observation(data, refs)

    def _get_outline(self, path, limit=50):
        target = self._resolve(path, read=True)
        if target.suffix != ".py":
            raise _ToolFailure("unsupported_outline", "Python outlines require a .py file")
        raw, full, _ = self._read_prefix(target)
        if not full:
            raise _ToolFailure("source_too_large", "Source exceeds the AST parse budget")
        tree = ast.parse(raw.decode("utf-8"), filename=str(target))
        limit = self._integer(limit, 50, 200)
        symbols = []
        def visit(body, parent=""):
            for node in body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{parent}.{node.name}" if parent else node.name
                    symbols.append({"name": name, "kind": type(node).__name__,
                                    "start_line": node.lineno, "end_line": node.end_lineno})
                    visit(node.body, name)
        visit(tree.body)
        sha = hashlib.sha256(raw).hexdigest()
        return self._observation({"path": str(target), "symbols": symbols[:limit],
                                  "truncated": len(symbols) > limit, "file_sha256": sha},
                                 [{"path": str(target), "sha256": sha, "hash_scope": "file"}])

    def _inspect_environment(self, modules=None):
        modules = modules if modules is not None else ["torch", "numpy", "scipy", "pandas", "openai", "requests", "pytest"]
        if not isinstance(modules, list) or len(modules) > 30:
            raise _ToolFailure("invalid_modules", "Provide at most 30 top-level module names")
        found = {}
        for name in modules:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise _ToolFailure("invalid_modules", "Only top-level Python module names are allowed")
            try:
                spec = importlib.util.find_spec(name)
                found[name] = {"available": spec is not None}
            except (ImportError, ValueError, AttributeError):
                found[name] = {"available": False}
        devices = {key: os.environ[key][:256] for key in (
            "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING"
        ) if key in os.environ}
        return self._observation({
            "python_executable": sys.executable, "python_version": sys.version.split()[0],
            "working_directory": os.getcwd(), "project_root": str(self.project_root),
            "allowed_roots": [str(p) for p in (*self.allowed_roots, *self._artifact_roots)],
            "modules": found, "device_environment": devices,
            "proxy_configured": any(os.environ.get(k) for k in (
                "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")),
        })

    def _inspect_data(self, data_dir, data_name, eval_split="validation"):
        directory = self._resolve(data_dir)
        if not isinstance(data_name, str) or not data_name or Path(data_name).name != data_name:
            raise _ToolFailure("invalid_dataset", "data_name must be a dataset name, not a path")
        if eval_split not in ("validation", "val", "valid", "test"):
            raise _ToolFailure("invalid_split", "Select validation or explicit test")
        split = "validation" if eval_split in ("val", "valid") else eval_split
        config = {"data_dir": str(directory), "data_name": data_name, "eval_split": split}
        suffixes = [("train", "_train.txt"), ("validation", "_val.txt")]
        if split == "test":
            suffixes.append(("test", "_test.txt"))
        expected = {name: str(self._resolve(str(directory / (data_name + suffix))))
                    for name, suffix in suffixes}
        if self.data_inspector is not None:
            data = self.data_inspector({"cwd": str(self.project_root), "effective_config": config})
            if not isinstance(data, dict):
                raise _ToolFailure("invalid_callback", "Data inspector must return an object")
        else:
            inputs = []
            for name, path in expected.items():
                file = Path(path)
                exists, is_file = file.exists(), file.is_file()
                size = file.stat().st_size if is_file else None
                issue = "missing_file" if not exists else "not_a_file" if not is_file else "empty_file" if not size else None
                inputs.append({"split": name, "path": path, "exists": exists,
                               "is_file": is_file, "size_bytes": size, "issue": issue})
            data = {"ok": directory.is_dir() and all(entry["issue"] is None for entry in inputs),
                    "data_dir": str(directory), "data_name": data_name, "evaluation_split": split,
                    "expected_paths": expected, "inputs": inputs,
                    "directory_exists": directory.exists(), "is_directory": directory.is_dir()}
        # Missing data is an observation, not a final request for human input:
        # the controller can discover another explicitly allowed directory.
        return self._observation(data, [{"path": path, "kind": "input_stat"} for path in expected.values()])

    @staticmethod
    def _diagnostic_env():
        allowed = {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP",
                   "VIRTUAL_ENV", "CONDA_PREFIX"}
        env = {key: value for key, value in os.environ.items() if key in allowed}
        env.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                   PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false")
        return env

    @staticmethod
    def _unsafe_import(tree):
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                return True
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if node.value and any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
                    return True
            if isinstance(node, (ast.For, ast.While, ast.With, ast.Try)):
                return True
            if isinstance(node, ast.If):
                test = node.test
                guarded = (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                           and test.left.id == "__name__" and len(test.ops) == 1
                           and isinstance(test.ops[0], ast.Eq) and len(test.comparators) == 1
                           and isinstance(test.comparators[0], ast.Constant)
                           and test.comparators[0].value == "__main__" and not node.orelse)
                if not guarded and any(isinstance(n, ast.Call) for n in ast.walk(node)):
                    return True
        return False

    @staticmethod
    def _test_arguments(argv):
        if argv is None:
            return []
        if not isinstance(argv, list) or len(argv) > 16 or not all(isinstance(a, str) and len(a) <= 256 for a in argv):
            raise _ToolFailure("invalid_argv", "Provide at most 16 short test arguments")
        flags = {"-v", "--verbose", "-q", "--quiet", "-f", "--failfast", "-b", "--buffer"}
        expect_pattern = False
        for value in argv:
            if "/" in value or "\\" in value:
                raise _ToolFailure("unsupported_test_argument", "Diagnostic argv cannot name external file paths", blocked=True)
            if expect_pattern:
                if not re.fullmatch(r"[A-Za-z0-9_.*?: -]+", value):
                    raise _ToolFailure("unsupported_test_argument", "Unsupported test-selection pattern", blocked=True)
                expect_pattern = False
                continue
            if value == "-k":
                expect_pattern = True
            elif value not in flags and not re.fullmatch(r"[A-Za-z_][\w.*?:-]*", value):
                raise _ToolFailure("unsupported_test_argument", f"Unsupported diagnostic test argument: {value}",
                                   blocked=True)
        if expect_pattern:
            raise _ToolFailure("invalid_argv", "-k requires a test pattern")
        return list(argv)

    def _copy_diagnostic_sources(self, destination, target):
        files, scan_truncated = self._walk_files(self.project_root)
        if scan_truncated:
            raise _ToolFailure("copy_scan_limit", "Project exceeds bounded source-copy scan; narrow the diagnostic project")
        total, copied = 0, []
        for source in files:
            if not self._inside(source, self.project_root) or self._blocked_read(source):
                continue
            try:
                self._resolve(str(source), read=True, project_only=True)
            except _ToolFailure:
                continue
            relative = source.relative_to(self.project_root)
            small_config = relative.name in {"pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}
            if source.suffix not in (".py", ".pyi") and not small_config:
                continue
            size = source.stat().st_size
            if size > self.MAX_SOURCE_BYTES or (small_config and size > 65536):
                raise _ToolFailure("copy_size_limit", f"Source exceeds diagnostic copy budget: {relative}")
            total += size
            if total > self.MAX_COPY_BYTES:
                raise _ToolFailure("copy_size_limit", "Project exceeds the diagnostic source-copy budget")
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, output)
            copied.append(str(relative))
        copied_target = destination / target.relative_to(self.project_root)
        if not copied_target.is_file():
            raise _ToolFailure("diagnostic_target_excluded", "Target was excluded from the bounded source copy")
        return copied_target, len(copied), total

    def _run_diagnostic(self, kind, path=None, argv=None):
        if kind not in {"compile", "import", "test"}:
            raise _ToolFailure("unsupported_diagnostic", "Only compile, import and test diagnostics are supported", blocked=True)
        if path is None:
            raise _ToolFailure("missing_path", "Select an explicit project Python file")
        target = self._resolve(path, read=True, project_only=True)
        if not target.is_file() or target.suffix != ".py":
            raise _ToolFailure("invalid_diagnostic_target", "Diagnostics require an existing project .py file")
        arguments = self._test_arguments(argv) if kind == "test" else []
        if kind != "test" and argv:
            raise _ToolFailure("unsupported_argv", "Only explicit test scripts accept diagnostic arguments", blocked=True)
        if kind == "test" and not target.name.startswith("test_"):
            raise _ToolFailure("invalid_test_target", "Test execution requires a test_*.py script", blocked=True)
        if kind == "import":
            raw, full, _ = self._read_prefix(target)
            if not full:
                raise _ToolFailure("source_too_large", "Source exceeds the import-check budget")
            try:
                tree = ast.parse(raw.decode("utf-8"), filename=str(target))
            except SyntaxError:
                tree = None  # Let the real import subprocess report the syntax failure.
            if tree is not None and self._unsafe_import(tree):
                raise _ToolFailure("unsafe_import_entrypoint", "Unguarded top-level execution detected; use compile or an explicit test",
                                   blocked=True)
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_dir = Path(tempfile.mkdtemp(prefix="diagnostic_", dir=self.artifact_dir)).resolve()
        else:
            artifact_dir = Path(tempfile.mkdtemp(prefix="agent-diagnostic-")).resolve()
        workspace = artifact_dir / "workspace"
        workspace.mkdir()
        log_path = artifact_dir / "output.log"
        try:
            copied_target, copied_count, copied_bytes = self._copy_diagnostic_sources(workspace, target)
            self._artifact_roots.append(artifact_dir)
            relative = str(target.relative_to(self.project_root))
            if kind == "compile":
                command = [sys.executable, "-I", "-c",
                           "import pathlib,sys; p=pathlib.Path(sys.argv[1]); compile(p.read_bytes(),str(p),'exec'); print('Compile passed')",
                           str(copied_target)]
            elif kind == "import":
                command = [sys.executable, "-I", "-c",
                           "import importlib.util,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
                           "sys.path[:0]=[str(p.parent),sys.argv[2]]; "
                           "parts=list(p.relative_to(sys.argv[2]).with_suffix('').parts); "
                           "parts=parts[:-1] if parts[-1]=='__init__' else parts; "
                           "name='.'.join(parts) or '_agent_diagnostic_'; "
                           "spec=importlib.util.spec_from_file_location(name,p); "
                           "m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; "
                           "spec.loader.exec_module(m); print('Import passed')",
                           str(copied_target), str(workspace)]
            else:
                command = [sys.executable, "-s", str(copied_target), *arguments]
            result = self._execute_diagnostic_process(command, workspace, log_path)
            result.update(kind=kind, path=str(target), copied_source_files=copied_count,
                          copied_source_bytes=copied_bytes, isolation="temporary_source_copy",
                          is_os_sandbox=False,
                          warning="A source copy is not an OS sandbox; Python code can still access host resources.",
                          source_relative_path=relative)
            log_sha = hashlib.sha256(log_path.read_bytes()).hexdigest()
            (artifact_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            return self._observation(result, [{"path": str(log_path), "sha256": log_sha, "hash_scope": "file"}],
                                     status="OK" if result["returncode"] == 0 and not result["timed_out"] and not result["log_truncated"] else "ERROR",
                                     retryable=not result["timed_out"] and not result["log_truncated"])
        except Exception:
            if not log_path.exists():
                shutil.rmtree(artifact_dir, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    def _execute_diagnostic_process(self, command, cwd, log_path):
        process = subprocess.Popen(command, cwd=str(cwd), env=self._diagnostic_env(),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=os.name == "posix")
        prefix = bytearray()
        output_limit = threading.Event()
        def drain():
            written = 0
            with log_path.open("wb") as output:
                while True:
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        return
                    remaining = self.MAX_DIAGNOSTIC_LOG_BYTES - written
                    if remaining > 0:
                        output.write(chunk[:remaining])
                        output.flush()
                        written += min(remaining, len(chunk))
                    if len(prefix) < self.max_output_chars * 2:
                        prefix.extend(chunk[:self.max_output_chars * 2 - len(prefix)])
                    if len(chunk) > remaining:
                        output_limit.set()
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        deadline = time.monotonic() + self.command_timeout
        timed_out = False
        try:
            while process.poll() is None or reader.is_alive():
                if output_limit.is_set():
                    self._terminate_group(process)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    self._terminate_group(process)
                    break
                time.sleep(0.02)
            reader.join(timeout=1)
            process.wait(timeout=2)
        finally:
            if process.poll() is None:
                self._terminate_group(process)
            process.stdout.close()
        stdout = prefix.decode("utf-8", errors="replace")
        return {"returncode": process.returncode, "stdout": stdout[:self.max_output_chars // 2],
                "stdout_truncated": len(stdout) > self.max_output_chars // 2 or log_path.stat().st_size > len(prefix),
                "log_path": str(log_path), "timed_out": timed_out,
                "log_truncated": output_limit.is_set(), "timeout_seconds": self.command_timeout}

    @staticmethod
    def _terminate_group(process):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()
        process.wait(timeout=3)
