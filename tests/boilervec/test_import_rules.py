import ast
import sys
from pathlib import Path

import boilervec

ALLOWED_NON_STDLIB = frozenset({"numpy", "boilervec"})


def engine_imports() -> set[str]:
    """Return the top-level names of every absolute import in the engine."""
    module_names: set[str] = set()
    for pyfile in Path(boilervec.__file__).parent.rglob("*.py"):
        tree = ast.parse(pyfile.read_text(encoding="utf-8"), filename=pyfile)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                module_names.update(
                    alias.name.partition(".")[0] for alias in node.names
                )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module is not None
            ):
                module_names.add(node.module.partition(".")[0])
    return module_names


def test_engine_only_imports_stdlib_and_numpy():
    disallowed = engine_imports() - sys.stdlib_module_names - ALLOWED_NON_STDLIB
    assert not disallowed
