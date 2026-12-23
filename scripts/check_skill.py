"""Checks the parts of this repository that no test runs: the skill, the rules, the docs.

- SKILL.md has frontmatter with a valid name that matches the folder, and a description
  of 1 to 1024 characters.
- Only fields that every Agent Skills host accepts are used.
- SKILL.md stays under 500 lines and links to every file in references/.
- The two rules files say the same thing.
- Every slash command has a description.
- Every version number is the same one. Users get an update only when it changes.
- Every relative markdown link points at a file that exists.
- No em dashes, curly quotes or other typographic characters in any markdown file.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "ai-evals"
PORTABLE = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
errors = []


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def frontmatter(text):
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    return (match.group(1), text[match.end():]) if match else (None, text)


def misread(value):
    """YAML reads "word: word" in an unquoted value as a nested key, and a host may then drop the whole file."""
    return value[0] not in "\"'" and re.search(r":\s|\s#", value)


# The skill.
text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
front, _ = frontmatter(text)
if front is None:
    errors.append("SKILL.md: missing frontmatter")
    front = ""
else:
    keys = {line.split(":", 1)[0] for line in front.splitlines() if line and not line.startswith(" ")}
    if keys - PORTABLE:
        errors.append(f"SKILL.md: non-portable frontmatter keys {sorted(keys - PORTABLE)}")
    name = re.search(r"^name:\s*(\S+)\s*$", front, re.M)
    if not name or name.group(1) != SKILL_DIR.name:
        errors.append("SKILL.md: name must match the folder name")
    elif not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name.group(1)) or len(name.group(1)) > 64:
        errors.append("SKILL.md: name must be lowercase letters, digits and single hyphens, at most 64 chars")
    for key, limit in (("description", 1024), ("compatibility", 500)):
        value = re.search(rf"^{key}:\s*(.+)$", front, re.M)
        if value is None and key == "description" or value and not 1 <= len(value.group(1).strip()) <= limit:
            errors.append(f"SKILL.md: {key} must be 1 to {limit} characters")
        if value and misread(value.group(1)):
            errors.append(f"SKILL.md: {key} has a colon or a # that YAML would misread; reword it")
if len(text.splitlines()) >= 500:
    errors.append("SKILL.md: keep it under 500 lines")
for path in sorted((SKILL_DIR / "references").glob("*.md")):
    if f"(references/{path.name})" not in text:
        errors.append(f"SKILL.md: no link to references/{path.name}, so no agent will open it")

# The rules: one text in two files.
_, cursor = frontmatter(read("rules/cursor/ai-evals.mdc"))
agents = re.sub(r"\A<!--.*?-->\n", "", read("rules/agents/AGENTS.md"), flags=re.S)
if cursor.strip() != agents.strip():
    errors.append("rules/: ai-evals.mdc and AGENTS.md differ; make the same edit in both")

# The slash commands.
for path in sorted((ROOT / "commands").glob("*.md")):
    front_command, _ = frontmatter(path.read_text(encoding="utf-8"))
    if not re.search(r"^description: \S", front_command or "", re.M):
        errors.append(f"commands/{path.name}: needs a description in its frontmatter")
    for key, value in re.findall(r"^([\w-]+):\s*(.+)$", front_command or "", re.M):
        if misread(value):
            errors.append(f"commands/{path.name}: {key} has a colon or a # that YAML would misread; reword it")

# The version.
found = {}
for path, pattern in ((".claude-plugin/plugin.json", r'"version": "([^"]+)"'),
                      ("plugin.json", r'"version": "([^"]+)"'),
                      ("skills/ai-evals/SKILL.md", r'^  version: "([^"]+)"'),
                      ("skills/ai-evals/scripts/ai_evals_cli/__init__.py", r'^__version__ = "([^"]+)"'),
                      ("CHANGELOG.md", r"^## (\d+\.\d+\.\d+)")):
    match = re.search(pattern, read(path), re.M)
    found[path] = match.group(1) if match else "none"
if len(set(found.values())) > 1:
    errors.append("the versions differ: " + ", ".join(f"{path} {version}" for path, version in found.items()))

# Every markdown file git knows or would add, so a local venv or node_modules never trips the check.
# Outside a git checkout (a zip or tarball), walk the tree and skip those folders.
try:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md", "*.mdc"],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    files = sorted({ROOT / line for line in listed.stdout.splitlines() if line and (ROOT / line).is_file()})
except (OSError, subprocess.CalledProcessError):
    skip = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "runs"}
    files = sorted(p for p in ROOT.rglob("*") if p.suffix in (".md", ".mdc") and p.is_file()
                   and not skip & set(p.relative_to(ROOT).parts))
BANNED = {0x2014: "em dash", 0x2013: "en dash", 0x201C: "curly quote", 0x201D: "curly quote",
          0x2018: "curly apostrophe", 0x2019: "curly apostrophe", 0x2026: "ellipsis character",
          0x00A0: "non-breaking space"}
for path in files:
    body = path.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", body) + re.findall(r'<img[^>]* src="([^"]+)"', body):
        if not target.startswith(("http://", "https://", "mailto:")) and not (path.parent / target).resolve().exists():
            errors.append(f"{path.relative_to(ROOT)}: broken link {target}")
    for code, label in BANNED.items():
        if chr(code) in body:
            errors.append(f"{path.relative_to(ROOT)}: contains an {label}")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print(f"ok: {len(files)} files checked, version {found['.claude-plugin/plugin.json']}")
