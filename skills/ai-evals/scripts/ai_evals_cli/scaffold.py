"""init: put a working eval harness into a project.

The harness is the starter in this repository's starters/ folder. A plugin
install and the uvx package carry a copy. A plain skill install doesn't, so
there it is downloaded from GitHub, once, and the command says so.
"""
from __future__ import annotations

import argparse
import io
import json
import keyword
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Dict, List

from . import __version__
from .scan import list_files
from .term import REPO, UVX, bold, dim, on_path, program
from .traces import InputError, plural

Files = Dict[str, bytes]

ARCHIVE = "https://codeload.github.com/ombharatiya/ai-evals-skills/tar.gz/refs/"
MAX_BYTES = 20_000_000
WORKFLOW = ".github/workflows/evals.yml"
ENTRY = {"python": "evals/run_eval.py", "typescript": "src/run-eval.ts"}  # tells a starter from another folder of that name
# Traces, labels and notes can be there first: collecting them comes before building anything.
DATA = re.compile(r"(data|rubrics|runs|traces)/|.*\.(jsonl|csv|tsv|md)$|(.*/)?\.(gitignore|gitkeep|DS_Store)$")
ANT = "ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart"


# ---- where the starter comes from

def _read_folder(folder: Path) -> Files:
    skip = {"node_modules", "runs", "tests", "__pycache__", ".venv"}
    paths = (p for p in sorted(folder.rglob("*")) if p.is_file() and not skip & set(p.relative_to(folder).parts))
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in paths}


def _read_archive(data: bytes, lang: str) -> Files:
    """The starter's files from GitHub's tarball. Nothing is extracted to disk by the archive's own paths."""
    files: Files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if member.isfile() and parts[1:3] == ("starters", lang) and ".." not in parts and "tests" not in parts and member.size < 1_000_000:
                content = tar.extractfile(member)
                if content:
                    files["/".join(parts[3:])] = content.read()
    return files


def _download(lang: str) -> Files:
    problem = "not found"
    for ref in (f"tags/v{__version__}", "heads/main"):
        print(dim(f"Downloading the starter from {REPO} ({ref.split('/')[1]})"), file=sys.stderr)
        try:
            with urllib.request.urlopen(ARCHIVE + ref, timeout=30) as response:
                data = response.read(MAX_BYTES + 1)
            files = _read_archive(data, lang) if len(data) <= MAX_BYTES else {}
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue  # this version has no tag yet
            problem = f"HTTP {exc.code}"
            break
        except (OSError, tarfile.TarError, EOFError) as exc:
            problem = str(exc)
            break
        if ENTRY[lang] in files and "ci/evals.yml" in files:
            return files
        problem = "the download has no starter in it"
    raise InputError(f"couldn't download the starter ({problem}). With git: git clone {REPO}, then run this command from that copy:\n"
                     f"  python3 <that folder>/skills/ai-evals/scripts/evals.py init {lang}")


def _starter(lang: str) -> Files:
    here = Path(__file__).resolve()
    for folder in (here.parent / "starters" / lang, here.parents[4] / "starters" / lang):
        if (folder / ENTRY[lang]).is_file():
            return _read_folder(folder)
    return _download(lang)


# ---- how it is laid out in the project

def _python(starter: Files, where: PurePosixPath) -> Files:
    """The package files sit in the folder itself, so `python -m evals.run_eval` works from the project's root."""
    files = {name[len("evals/"):]: data for name, data in starter.items() if name.startswith("evals/")}
    files.update({name: data for name, data in starter.items() if name.startswith(("data/", "rubrics/"))})
    needs = re.search(r"^dependencies = \[(.*?)\]", starter["pyproject.toml"].decode(), re.M | re.S)
    packages = re.findall(r'"([^"]+)"', needs.group(1)) if needs else []
    files["requirements.txt"] = "".join(["# Only the Claude judge needs these.\n", *(p + "\n" for p in packages)]).encode()
    files[".gitignore"] = b"runs/\n__pycache__/\n"
    return files


def _typescript(starter: Files, where: PurePosixPath) -> Files:
    """An npm package of its own, so its dependencies stay out of yours."""
    files = {name: data for name, data in starter.items() if name.startswith(("src/", "data/", "rubrics/"))}
    package = json.loads(starter["package.json"])
    package["name"] = re.sub(r"[^a-z0-9-]+", "-", where.name.lower()).strip("-") or "evals"
    package.get("scripts", {}).pop("test", None)
    package.get("devDependencies", {}).pop("vitest", None)
    files["package.json"] = (json.dumps(package, indent=2) + "\n").encode()
    tsconfig = json.loads(starter["tsconfig.json"])
    tsconfig["include"] = ["src"]
    files["tsconfig.json"] = (json.dumps(tsconfig, indent=2) + "\n").encode()
    files[".gitignore"] = b"runs/\nnode_modules/\n"
    return files


def _workflow(starter: Files, where: PurePosixPath, branch: str) -> bytes:
    """The CI template, with this project's folder and branch in it."""
    text = starter["ci/evals.yml"].decode()
    text = re.sub(r"\bevals\.(?=generate|run_eval|example_app)", ".".join(where.parts) + ".", text)
    text = re.sub(r"\bevals/", f"{where}/", text)
    text = text.replace("working-directory: evals", f"working-directory: {where}").replace("src prompts evals", f"src prompts {where}")
    text = re.sub(r"^#   1\. Save this file as .*\n#      .*\n|^#   1\. Save this file as .*\n", "#   1. Edit the env block.\n", text, flags=re.M)
    return text.replace("branches: [main]", f"branches: [{branch}]").encode()


def _default_branch(root: Path) -> str:
    def git(*args: str) -> str:
        try:
            done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return ""
        return done.stdout.strip() if done.returncode == 0 else ""
    branch = git("symbolic-ref", "--short", "refs/remotes/origin/HEAD").partition("/")[2]
    if not branch and not git("rev-parse", "--verify", "--quiet", "refs/heads/main") and git("rev-parse", "--verify", "--quiet", "refs/heads/master"):
        branch = "master"
    return branch if re.fullmatch(r"[\w./-]+", branch) else "main"


# ---- the README it leaves behind

README = """\
# Evals

A small eval harness from [ai-evals]({repo}). The code is yours: read it,
change it, delete what you don't need. The example data is a support bot for a
made-up store, checked for one failure: getting the refund policy wrong.

## Try it on the example, no API key needed

```bash
{setup}{generate}
{checks}
```

All ten answers pass. Now break the app on purpose: in `{example}`, change `30 days`
to `60 days` in the last answer, and run the same commands again. The verdict turns to BLOCK, the
exit code to 1, and `report.md` in the run's folder names the answer that broke. That's what
stops a pull request.

## Make it yours

1. **Connect your app.** Point `--app` at a function that takes a question and returns the
   answer: `--app {app}`. For an app in any other language, use `--cmd "{cmd}"`.
2. **Collect real inputs** in `{data}/inputs.jsonl`, one `{{"id": "...", "query": "..."}}` per
   line. Questions your users really asked beat questions you make up.
3. **Read the answers and label them.** Most of what you learn comes from this step.

   ```bash
   {view}
   ```

4. **Turn each failure into a code check**, if code can decide it: add `must_include`,
   `must_not_include`, `max_words`, `must_call` or `must_not_call` to that input. Once you fix a
   failure, keep it in `{data}/regression.jsonl` with `"must_pass": true`.
5. **Use a judge only for what code can't decide.** Write a rubric for that one failure, like
   `{rubric}`. Then label the answers for that failure alone, which starts from
   the labels you have, and check the judge against them:

   ```bash
   {view_one}
   {ant}
{install}   {calibrate}
   ```

   To see it run before you have labels, use `{example_labels}`.
   Aim for 100 to 200 labels per failure. When dev clears the bar, run it once more with
   `--split test`, and save that run's `summary.json` as `{dir}/calibration.json`. Any model works:
   see `--base-url` in `--help`.
6. **Gate releases.** Score a new version against the results of the one in production:

   ```bash
   {gate}
   ```

   The first run has no baseline. Leave that flag out, and save its `results.jsonl` as
   `{dir}/baseline.jsonl`.

{ci}

Every command explains its options with `--help`. The method behind each step:
https://www.aievals.co
"""

CI_ON = """\
`{workflow}` runs the code checks on every push. It also runs the release gate on
pull requests, once `{dir}/calibration.json` is committed."""
CI_OFF = "To run this on every pull request: `{init} --ci`."


def _commands(lang: str, where: PurePosixPath, root: Path) -> Dict[str, str]:
    if lang == "python":
        python = "python" if on_path("python") else "python3"
        run = f"{python} -m {'.'.join(where.parts)}."
        base = f"{where}/"
        generate, score, calibrate, app = f"{run}generate", f"{run}run_eval", f"{run}calibrate", f"{'.'.join(where.parts)}.example_app:answer"
        setup, install = "", f"   {python} -m pip install -r {where}/requirements.txt\n"
        yours, other, example = "my_app.bot:answer", "node bot.js", f"{where}/example_app.py"
    else:
        generate, score, calibrate, app = "npm run generate --", "npm run eval --", "npm run calibrate --", "src/example-app.ts:answer"
        base, setup, install = "", f"cd {where} && npm install\n", ""
        yours, other, example = "../" * len(where.parts) + "src/bot.ts:answer", "python bot.py", f"{where}/src/example-app.ts"
    answers, rubric = f"{base}runs/answers.jsonl", f"{base}rubrics/refund_policy.md"
    # Labels go next to the data, not next to the answers: git ignores runs/, and labels can't be regenerated.
    labels, labeled = f"{base}data/labeled.jsonl", f"{base}data/labeled.refund-policy.jsonl"
    return {
        "setup": setup, "install": install, "app": yours, "cmd": other, "example": example, "data": f"{where}/data", "dir": str(where),
        "rubric": f"{where}/rubrics/refund_policy.md", "example_labels": f"{where}/data/labeled.example.jsonl",
        "view": f"view {answers} -o {labels}", "view_one": f'view {answers} --mode "refund policy" -o {labeled}',
        "generate": f"{generate} --inputs {base}data/inputs.example.jsonl --app {app} --out {answers}",
        "checks": f"{score} --data {answers} --checks-only",
        "calibrate": f"{calibrate} --data {labeled} --rubric {rubric}",
        "gate": f"{score} --data {answers} --rubric {rubric} \\\n     --labeled {labeled} --calibration {base}calibration.json --baseline {base}baseline.jsonl",
    }


def _language(root: Path) -> str:
    python = any((root / name).exists() for name in ("pyproject.toml", "requirements.txt", "setup.py", "setup.cfg", "Pipfile", "uv.lock")) or any(root.glob("*.py"))
    node = any((root / name).exists() for name in ("package.json", "tsconfig.json"))
    if not python and not node:  # nothing here at the root, so go by the code further down
        suffixes = {PurePosixPath(name).suffix for name in list_files(root)}
        python, node = ".py" in suffixes, bool(suffixes & {".ts", ".tsx", ".js", ".jsx", ".mjs"})
    if python != node:
        return "python" if python else "typescript"
    reason = "this project has both Python and JavaScript or TypeScript files" if python else "this folder doesn't say which language the project uses"
    raise InputError(f"{reason}. Pick one: `{program()} init python` or `{program()} init typescript`")


def _folder(raw: str, lang: str) -> PurePosixPath:
    where = PurePosixPath(raw.replace("\\", "/").rstrip("/"))
    if where.is_absolute() or not where.parts or ".." in where.parts or ":" in raw or not re.fullmatch(r"[\w./-]+", str(where)):
        raise InputError(f"--dir takes a folder inside this project, such as evals or tools/evals; got {raw!r}")
    if lang == "python" and not all(part.isidentifier() and not keyword.iskeyword(part) for part in where.parts):
        raise InputError(f"--dir {raw}: Python imports this folder, so its name can hold only letters, digits and underscores")
    return where


def _own_code(target: Path) -> List[str]:
    """A few files in this folder that aren't data. With code of the user's own there, init stays out."""
    if target.exists() and not target.is_dir():
        raise InputError(f"{target.name} is a file, not a folder. Pick another folder with --dir")
    names = (p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    return list(islice((name for name in names if not DATA.match(name)), 3))


def cmd_init(args: argparse.Namespace) -> int:
    root = Path.cwd()
    lang = args.language or _language(root)
    where = _folder(args.dir, lang)
    target = root / where
    own = _own_code(target)
    ours = (target / ("run_eval.py" if lang == "python" else "src/run-eval.ts")).is_file()
    if own and not (ours and args.ci):
        raise InputError(f"{where}/ already has this harness in it. Add --ci to add only the GitHub Actions workflow" if ours else
                         f"{where}/ already has code in it ({', '.join(own)}), and init won't mix its files with yours. Pick another folder with --dir")
    if args.ci and (root / WORKFLOW).exists():
        raise InputError(f"{WORKFLOW} exists, and init never overwrites. Leave out --ci, or move that file first")

    starter = _starter(lang)
    commands = _commands(lang, where, root)
    init = f"{UVX} init {lang}" + ("" if str(where) == "evals" else f" --dir {where}")
    files: Files = {}
    if not ours:
        layout = _python if lang == "python" else _typescript
        files = {f"{where}/{name}": data for name, data in layout(starter, where).items()}
        ci = (CI_ON if args.ci else CI_OFF).format(workflow=WORKFLOW, dir=where, init=init)
        tools = {name: f"{UVX} {commands[name]}" for name in ("view", "view_one")}
        readme = README.format(**{**commands, **tools, "repo": REPO, "ant": ANT, "ci": ci})
        files[f"{where}/README.md"] = readme.encode()
        license_file = next((p for p in (Path(__file__).parent / "LICENSE", Path(__file__).parents[1] / "LICENSE") if p.is_file()), None)
        if license_file:
            files[f"{where}/LICENSE"] = license_file.read_bytes()
    if args.ci:
        files[WORKFLOW] = _workflow(starter, where, _default_branch(root))
    kept = [name for name in files if (root / name).exists()]
    added = target.exists()
    files = {name: data for name, data in files.items() if name not in kept}
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    if not ours:
        what = f"a working {'Python' if lang == 'python' else 'TypeScript'} eval harness"
        print((f"Added {what} to {bold(str(where) + '/')}" if added else f"Created {bold(str(where) + '/')} with {what}")
              + f" ({plural(len(files) - args.ci, 'file')}).")
        if kept:
            print(f"Kept your own {', '.join(kept)}.")
        print()
        print("Try it on the example data, no API key needed:")
        for line in (commands["setup"] + commands["generate"] + "\n" + commands["checks"]).splitlines():
            print(f"  {line}")
        print(f"\nThen read the answers and label them:\n  {program()} {commands['view']}\n")
        guide = f"{REPO}/tree/main/starters/{lang}" if f"{where}/README.md" in kept else f"{where}/README.md"
        print(f"{guide} shows how to connect your own app, calibrate a judge and gate releases.")
    if args.ci:
        print(f"{'' if ours else chr(10)}Created {bold(WORKFLOW)}: code checks on every push. The release gate stays off until you commit\n"
              f"{where}/calibration.json. Edit the env block at the top to point it at your app.")
        if not (root / ".git").exists():
            print(f"GitHub only reads {WORKFLOW} at the root of the repository, and this folder isn't one: move it there.")
    return 0
