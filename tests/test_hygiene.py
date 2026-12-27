# Depends on: __future__, ast, pathlib, re, unittest.
# Provides: Static AST, regex, header, line-limit, version-parity, and test-discovery hygiene gate for `rogueweights/scry`.
"""Static AST and regex hygiene gate for the `rogueweights/scry` public repository."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_SCRY = _REPO_ROOT / "src" / "scry"
_TESTS_DIR = _REPO_ROOT / "tests"


def _imported_top_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


class TestScryRepoHygiene(unittest.TestCase):
    def test_all_python_files_under_400_lines_with_headers(self) -> None:
        py_files = sorted([*_SRC_SCRY.rglob("*.py"), *_TESTS_DIR.rglob("*.py")])
        self.assertGreaterEqual(len(py_files), 40)
        for py in py_files:
            lines = py.read_text(encoding="utf-8").splitlines()
            rel = py.relative_to(_REPO_ROOT)
            self.assertLess(len(lines), 400, f"{rel} has {len(lines)} lines (limit < 400)")
            self.assertGreaterEqual(len(lines), 2, f"{rel} too short for header")
            self.assertTrue(lines[0].startswith("# Depends on:"), f"{rel} missing '# Depends on:' line 1")
            self.assertTrue(lines[1].startswith("# Provides:"), f"{rel} missing '# Provides:' line 2")

    def test_zero_hardcoded_machine_paths_or_legacy_leaks(self) -> None:
        bad_paths = ("/Users/", "/home/", "/Volumes/", "ExtremePro", "Projects/worktrees")
        bad_legacy = re.compile(
            r"\b(xray|x-ray|exp4_audits|exp4|stretch_radar|arch_law|round3a_retrieval|semantic_mixt|vo_precond)\b",
            re.IGNORECASE,
        )
        targets = [
            *_SRC_SCRY.rglob("*.py"),
            *_SRC_SCRY.rglob("*.html"),
            *(p for p in _TESTS_DIR.rglob("*.py") if p.name != "test_hygiene.py"),
            _REPO_ROOT / "README.md",
            _REPO_ROOT / "llms.txt",
            _REPO_ROOT / "CHANGELOG.md",
            _REPO_ROOT / "pyproject.toml",
            _REPO_ROOT / "CITATION.cff",
            *(_REPO_ROOT / "docs").rglob("*.md"),
        ]
        for fp in targets:
            if not fp.is_file():
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            rel = fp.relative_to(_REPO_ROOT)
            for needle in bad_paths:
                self.assertNotIn(needle, txt, f"Hardcoded path {needle!r} in {rel}")
            if fp.name != "CHANGELOG.md":
                m = bad_legacy.search(txt)
                if m is not None:
                    self.fail(f"Legacy research token {m.group(0)!r} in {rel}")

    def test_pure_cpu_core_has_no_gpu_imports(self) -> None:
        optional_mlx = {"inkling_trace.py", "loop_trace.py", "functional_compare.py"}
        gpu_mods = {"mlx", "mlx_lm", "torch"}
        for py in sorted(_SRC_SCRY.rglob("*.py")):
            if py.name in optional_mlx:
                continue
            mods = _imported_top_modules(py)
            self.assertEqual(mods & gpu_mods, set(), f"Pure-CPU module {py.name} imports {mods & gpu_mods}")

    def test_version_parity_across_package_files(self) -> None:
        import scry

        ver = scry.__version__
        pyproj = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        cff = (_REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
        changelog = (_REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f'version = "{ver}"', pyproj)
        self.assertIn(f'version: "{ver}"', cff)
        self.assertIn(f"v{ver}", readme)
        self.assertIn(f"[{ver}]", changelog)

    def test_every_test_file_defines_unittest_testcase(self) -> None:
        for py in sorted(_TESTS_DIR.glob("test_*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            has_case = any(
                isinstance(n, ast.ClassDef)
                and any(
                    (isinstance(b, ast.Attribute) and b.attr == "TestCase")
                    or (isinstance(b, ast.Name) and b.id == "TestCase")
                    for b in n.bases
                )
                for n in tree.body
            )
            self.assertTrue(has_case, f"{py.name} has no unittest.TestCase subclass (uncollected by unittest discover)")


if __name__ == "__main__":
    unittest.main()
