"""Standard-library bootstrap logging, including failures before torch imports."""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
import traceback


class _NotebookTee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, text):
        self.original.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.original.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


def _notebook_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows indexers/antivirus can briefly hold an existing JSON file open.
    # Keep atomic replacement and retry that transient sharing violation.
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt==4:
                raise
            time.sleep(.05 * 2**attempt)


@contextmanager
def notebook_logging(output, phase, *, settings=None):
    """Tee console/errors to disk and re-raise failures; no secret environment dump."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state = {"phase": phase, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
             "settings": settings or {}}
    environment = {"python": platform.python_version(), "platform": platform.platform(), "packages": {}}
    for package in ("torch", "torchvision", "timm", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "matplotlib"):
        try:
            environment["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            environment["packages"][package] = None
    _notebook_json(output / "environment.json", environment)
    def event(value):
        _notebook_json(output / "notebook_status.json", value)
        with (output / "notebook_events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    event(state)
    with (output / "notebook.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(_NotebookTee(sys.stdout, log)), redirect_stderr(_NotebookTee(sys.stderr, log)):
            print(f"Notebook phase={phase}; output={output}", flush=True)
            try:
                yield
            except BaseException as error:
                traceback.print_exc()
                state.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                             error_type=type(error).__name__, message=str(error),
                             checkpoint_files=[p.relative_to(output).as_posix() for p in sorted(output.rglob("*.pt"))])
                raise
            else:
                state["status"] = "completed"
            finally:
                state["finished_utc"] = datetime.now(timezone.utc).isoformat()
                event(state)
