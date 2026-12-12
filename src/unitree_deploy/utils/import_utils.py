from __future__ import annotations

import importlib
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType


@contextmanager
def search_path(path: Path):
    """Temporarily add *path* to the front of ``sys.path``."""
    path_str = str(path)
    added = path_str not in sys.path
    if added:
        sys.path.insert(0, path_str)
    try:
        yield
    finally:
        if added:
            try:
                sys.path.remove(path_str)
            except ValueError:
                pass


def import_module(module_name: str, search_dir: Path) -> ModuleType:
    """Give checkpoint-local Python files distinct identities across deployments."""
    path = search_dir / f"{module_name}.py"
    with search_path(search_dir):
        if not path.is_file():
            return importlib.import_module(module_name)

        # Key by resolved path so symlinks to a shared policy reuse its class.
        key = f"_unitree_plugin_{path.resolve()}"
        if key in sys.modules:
            return sys.modules[key]

        # Support bare sibling imports such as "from biped_stand_policy import ...".
        # Remove their temporary names before loading the next checkpoint.
        siblings = {
            p.stem: f"_unitree_plugin_{p.resolve()}"
            for p in search_dir.glob("*.py") if p.stem not in sys.modules
        }
        for name, sibling in siblings.items():
            if sibling in sys.modules:
                sys.modules[name] = sys.modules[sibling]

        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[key]
            raise
        finally:
            for name, sibling in siblings.items():
                if name in sys.modules:
                    sys.modules[sibling] = sys.modules.pop(name)
        return module


def import_symbol(spec: str, search_dir: Path):
    """Import a symbol from ``<module>:<symbol>`` spec.

    Example: ``"my_policy:MyPolicy"`` → ``MyPolicy`` class.
    """
    module_name, separator, symbol_name = spec.partition(":")
    if not separator or not module_name or not symbol_name:
        raise ValueError(f"import spec must be '<module>:<symbol>', got {spec!r}")

    module = import_module(module_name, search_dir)
    try:
        return getattr(module, symbol_name)
    except AttributeError as exc:
        raise AttributeError(
            f"module {module_name!r} has no symbol {symbol_name!r}"
        ) from exc