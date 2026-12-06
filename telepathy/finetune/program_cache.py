"""Share a task input's feature table and program evaluations across runs."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


CACHE_VERSION = 1


def atomic_trace(path, trace):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(trace, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ProgramCache:
    def __init__(self, root, problem_identity, evaluator):
        # Keep the serialized key so existing cache directories remain reusable.
        packed = json.dumps(
            dict(version=CACHE_VERSION, statement=problem_identity, evaluator=evaluator), sort_keys=True,
        )
        key = hashlib.sha256(packed.encode("utf-8")).hexdigest()
        self.identity = json.loads(packed)
        self.directory = root / key
        self.feature_table = self.directory / "features.npz"
        self.data = self.directory / "evaluations.json"
        self.functions = self.directory / "functions.json"

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def read(self, *, verify_table=False):
        if not self.data.exists():
            return None
        state = json.loads(self.data.read_text(encoding="utf-8"))
        if state["identity"] != self.identity or not self.feature_table.is_file():
            raise ValueError(f"Inconsistent program cache at {self.directory}")
        if verify_table and file_digest(self.feature_table) != state["feature_digest"]:
            raise ValueError(f"Feature table changed in program cache at {self.directory}")
        return state

    def initialize(self, baseline, feature_table):
        """Publish the table first, then its metadata. Caller holds the cache lock."""
        if self.data.exists():
            raise FileExistsError(self.data)
        shutil.copyfile(feature_table, self.feature_table)
        state = dict(identity=self.identity, feature_digest=file_digest(self.feature_table),
                     baseline=baseline, individuals={})
        atomic_trace(self.data, state)

    def matches(self, feature_table):
        return file_digest(self.feature_table) == file_digest(feature_table)

    def materialize_table(self, destination, build):
        """Reuse a table whose identity is independent of program evaluation settings."""
        with self.locked():
            hit = self.feature_table.is_file()
            if not hit:
                build(self.feature_table)
            shutil.copyfile(self.feature_table, destination)
            return hit

    def publish(self, individuals):
        additions = {entry["source"]: entry for entry in individuals if not entry["error"]}
        if not additions:
            return
        with self.locked():
            state = self.read()
            archive = state["individuals"]
            fresh = {source: entry for source, entry in additions.items() if source not in archive}
            if fresh:
                archive.update(fresh)
                atomic_trace(self.data, state)

    def read_functions(self):
        if not self.functions.exists():
            return {}
        return json.loads(self.functions.read_text(encoding="utf-8"))

    def annotate_functions(self, fields):
        """Set fields, such as test results, on functions already in the library."""
        with self.locked():
            functions = self.read_functions()
            changed = False
            for name, values in fields.items():
                if name in functions and any(functions[name].get(key) != value for key, value in values.items()):
                    functions[name].update(values)
                    changed = True
            if changed:
                atomic_trace(self.functions, functions)

    def publish_functions(self, definitions, notes=()):
        if not definitions and not notes:
            return
        with self.locked():
            functions = self.read_functions()
            changed = False
            for name, definition in definitions.items():
                if name in functions:
                    if functions[name]["source"] != definition["source"]:
                        raise ValueError(f"Conflicting definition for {name}")
                    continue
                functions[name] = dict(definition)
                changed = True
            for note in notes:
                name = note["function"]
                if name not in functions:
                    continue
                hints = functions[name].setdefault("notes", [])
                hint = {key: value for key, value in note.items() if key != "function"}
                if hint not in hints and len(hints) < 4:
                    hints.append(hint)
                    changed = True
            if changed:
                atomic_trace(self.functions, functions)
