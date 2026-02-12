"""
DevAgent — Project Context Engine
===================================

Auto-scans the project directory to build a rich context that gets injected
into the system prompt.  This makes DevAgent **project-aware** — it knows
the language, framework, file structure, and conventions before it starts
reasoning.

Usage
-----
    from core.context import ProjectContext

    ctx = ProjectContext(".")
    print(ctx.summary())      # Human-readable summary
    print(ctx.as_prompt())    # Formatted for injection into system prompt
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# ── Config-file → framework detection map ────────────────────────────────

_FRAMEWORK_SIGNALS: dict[str, dict[str, str]] = {
    "package.json":     {"language": "JavaScript/TypeScript", "build_tool": "npm"},
    "tsconfig.json":    {"language": "TypeScript",            "framework": "TypeScript"},
    "pyproject.toml":   {"language": "Python",                "build_tool": "pyproject"},
    "setup.py":         {"language": "Python",                "build_tool": "setuptools"},
    "requirements.txt": {"language": "Python",                "build_tool": "pip"},
    "Cargo.toml":       {"language": "Rust",                  "build_tool": "cargo"},
    "go.mod":           {"language": "Go",                    "build_tool": "go modules"},
    "pom.xml":          {"language": "Java",                  "build_tool": "Maven"},
    "build.gradle":     {"language": "Java/Kotlin",           "build_tool": "Gradle"},
    "Gemfile":          {"language": "Ruby",                  "build_tool": "Bundler"},
    "composer.json":    {"language": "PHP",                   "build_tool": "Composer"},
    "Makefile":         {"build_tool": "Make"},
    "Dockerfile":       {"has_docker": "true"},
    "docker-compose.yml": {"has_docker": "true"},
    ".eslintrc.json":   {"linter": "ESLint"},
    ".eslintrc.js":     {"linter": "ESLint"},
    "ruff.toml":        {"linter": "Ruff"},
    ".flake8":          {"linter": "Flake8"},
    "pytest.ini":       {"test_framework": "pytest"},
    "jest.config.js":   {"test_framework": "Jest"},
    "jest.config.ts":   {"test_framework": "Jest"},
    "vitest.config.ts": {"test_framework": "Vitest"},
    ".github":          {"ci": "GitHub Actions"},
    ".gitlab-ci.yml":   {"ci": "GitLab CI"},
}

_GITIGNORE_DEFAULTS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".tox", ".mypy_cache", ".pytest_cache", "dist", "build",
    ".next", ".nuxt", "target", ".devagent",
}


# ── Models ───────────────────────────────────────────────────────────────

class ProjectInfo(BaseModel):
    """Structured project metadata."""

    root: str = ""
    language: str = "Unknown"
    framework: str = ""
    build_tool: str = ""
    test_framework: str = ""
    linter: str = ""
    has_docker: bool = False
    ci: str = ""
    readme_excerpt: str = ""
    file_tree: str = ""
    total_files: int = 0
    key_directories: list[str] = Field(default_factory=list)


# ── Context Engine ───────────────────────────────────────────────────────

class ProjectContext:
    """Scans a project directory and builds a structured context object."""

    def __init__(self, root: str, max_depth: int = 3, max_files: int = 200) -> None:
        self.root = Path(root).resolve()
        self.max_depth = max_depth
        self.max_files = max_files
        self.info = self._scan()

    # ── Public API ───────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable summary of the project."""
        lines = [f"📁 Project: {self.info.root}"]
        if self.info.language != "Unknown":
            lines.append(f"🔤 Language: {self.info.language}")
        if self.info.framework:
            lines.append(f"🏗  Framework: {self.info.framework}")
        if self.info.build_tool:
            lines.append(f"📦 Build tool: {self.info.build_tool}")
        if self.info.test_framework:
            lines.append(f"🧪 Tests: {self.info.test_framework}")
        if self.info.linter:
            lines.append(f"🔍 Linter: {self.info.linter}")
        if self.info.has_docker:
            lines.append("🐳 Docker: yes")
        if self.info.ci:
            lines.append(f"⚙️  CI: {self.info.ci}")
        lines.append(f"📄 Files: {self.info.total_files}")
        return "\n".join(lines)

    def as_prompt(self) -> str:
        """Return a formatted string suitable for injection into a system prompt."""
        sections = [
            "## Project Context (auto-detected)",
            "",
            f"- **Root:** `{self.info.root}`",
            f"- **Language:** {self.info.language}",
        ]
        if self.info.framework:
            sections.append(f"- **Framework:** {self.info.framework}")
        if self.info.build_tool:
            sections.append(f"- **Build tool:** {self.info.build_tool}")
        if self.info.test_framework:
            sections.append(f"- **Test framework:** {self.info.test_framework}")
        if self.info.linter:
            sections.append(f"- **Linter:** {self.info.linter}")
        if self.info.has_docker:
            sections.append("- **Docker:** yes")
        if self.info.ci:
            sections.append(f"- **CI:** {self.info.ci}")

        sections.append(f"\n### File tree ({self.info.total_files} files)")
        sections.append(f"```\n{self.info.file_tree}\n```")

        if self.info.readme_excerpt:
            sections.append("\n### README (excerpt)")
            sections.append(self.info.readme_excerpt)

        return "\n".join(sections)

    # ── Internals ────────────────────────────────────────────────────

    def _scan(self) -> ProjectInfo:
        info = ProjectInfo(root=str(self.root))

        # Detect frameworks from config files
        self._detect_frameworks(info)

        # Read README excerpt
        info.readme_excerpt = self._read_readme()

        # Build file tree
        tree_lines, file_count, key_dirs = self._build_tree()
        info.file_tree = "\n".join(tree_lines)
        info.total_files = file_count
        info.key_directories = key_dirs

        return info

    def _detect_frameworks(self, info: ProjectInfo) -> None:
        """Walk the root directory (shallow) looking for known config files."""
        for name, signals in _FRAMEWORK_SIGNALS.items():
            path = self.root / name
            if path.exists():
                for key, value in signals.items():
                    if key == "has_docker":
                        info.has_docker = True
                    elif not getattr(info, key, None) or key == "framework":
                        setattr(info, key, value)

        # Extra: detect framework from package.json
        pkg_json = self.root / "package.json"
        if pkg_json.exists():
            self._detect_js_framework(info, pkg_json)

        # Extra: detect framework from pyproject.toml
        pyproject = self.root / "pyproject.toml"
        if pyproject.exists():
            self._detect_python_framework(info, pyproject)

    def _detect_js_framework(self, info: ProjectInfo, pkg_path: Path) -> None:
        try:
            import json
            data = json.loads(pkg_path.read_text(encoding="utf-8"))
            deps = {
                **data.get("dependencies", {}),
                **data.get("devDependencies", {}),
            }
            if "next" in deps:
                info.framework = "Next.js"
            elif "nuxt" in deps:
                info.framework = "Nuxt"
            elif "react" in deps:
                info.framework = "React"
            elif "vue" in deps:
                info.framework = "Vue"
            elif "express" in deps:
                info.framework = "Express"
            elif "fastify" in deps:
                info.framework = "Fastify"

            if "jest" in deps:
                info.test_framework = info.test_framework or "Jest"
            if "vitest" in deps:
                info.test_framework = info.test_framework or "Vitest"
        except Exception:
            pass

    def _detect_python_framework(self, info: ProjectInfo, pyproject_path: Path) -> None:
        try:
            content = pyproject_path.read_text(encoding="utf-8").lower()
            if "django" in content:
                info.framework = "Django"
            elif "fastapi" in content:
                info.framework = "FastAPI"
            elif "flask" in content:
                info.framework = "Flask"

            if "pytest" in content:
                info.test_framework = info.test_framework or "pytest"
        except Exception:
            pass

    def _read_readme(self) -> str:
        """Read the first ~500 chars of README.md if it exists."""
        for name in ("README.md", "readme.md", "README.rst", "README"):
            readme = self.root / name
            if readme.exists():
                try:
                    text = readme.read_text(encoding="utf-8")
                    excerpt = text[:500]
                    if len(text) > 500:
                        excerpt += "\n…(truncated)"
                    return excerpt
                except Exception:
                    pass
        return ""

    def _build_tree(self) -> tuple[list[str], int, list[str]]:
        """Build a visual file tree, respecting .gitignore-like exclusions."""
        lines: list[str] = []
        file_count = 0
        key_dirs: list[str] = []

        gitignore_patterns = self._load_gitignore()
        skip_dirs = _GITIGNORE_DEFAULTS | gitignore_patterns

        def _walk(directory: Path, prefix: str, depth: int) -> None:
            nonlocal file_count
            if depth > self.max_depth or file_count > self.max_files:
                return

            try:
                entries = sorted(directory.iterdir(), key=lambda e: (not e.is_dir(), e.name))
            except PermissionError:
                return

            # Filter out hidden/ignored entries
            entries = [
                e for e in entries
                if e.name not in skip_dirs and not e.name.startswith(".")
            ]

            for i, entry in enumerate(entries):
                if file_count > self.max_files:
                    lines.append(f"{prefix}└── …({file_count}+ files)")
                    return

                is_last = i == len(entries) - 1
                connector = "└── " if is_last else "├── "
                child_prefix = prefix + ("    " if is_last else "│   ")

                if entry.is_dir():
                    lines.append(f"{prefix}{connector}📁 {entry.name}/")
                    if depth == 1:
                        key_dirs.append(entry.name)
                    _walk(entry, child_prefix, depth + 1)
                else:
                    lines.append(f"{prefix}{connector}{entry.name}")
                    file_count += 1

        lines.append(f"📁 {self.root.name}/")
        _walk(self.root, "", 1)

        return lines, file_count, key_dirs

    def _load_gitignore(self) -> set[str]:
        """Load simple directory-name patterns from .gitignore."""
        gitignore = self.root / ".gitignore"
        patterns: set[str] = set()
        if gitignore.exists():
            try:
                for line in gitignore.read_text(encoding="utf-8").splitlines():
                    line = line.strip().rstrip("/")
                    if line and not line.startswith("#"):
                        # Only use simple name-based patterns
                        if "/" not in line and "*" not in line:
                            patterns.add(line)
            except Exception:
                pass
        return patterns
