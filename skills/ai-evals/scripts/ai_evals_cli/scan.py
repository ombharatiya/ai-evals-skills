"""Read a repo and collect the facts the audit needs. Read-only, offline.

Which files hold evals, which strings are judge prompts, which data files carry
pass/fail labels, what CI runs. Python is read through its syntax tree, so
comments and docstrings don't count as evidence; other languages by pattern.
"""
from __future__ import annotations

import ast
import io
import json
import os
import re
import subprocess
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Pattern, Set, Tuple

from .traces import InputError, as_verdict, dig, normalize, read_records, to_traces

CODE = {".py", ".ipynb", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".go", ".java", ".kt", ".rb", ".cs", ".php", ".rs", ".swift", ".scala", ".ex"}
PROMPTS = {".md", ".mdx", ".txt", ".yaml", ".yml", ".j2", ".jinja", ".jinja2", ".prompt", ".toml", ".hbs", ".mustache"}
DATA = {".jsonl", ".ndjson", ".json", ".csv", ".tsv"}
SKIP_DIRS = {"node_modules", ".git", ".venv", "venv", "env", "__pycache__", "dist", "build", ".next", "site-packages", "vendor", "target", ".tox", "coverage"}
PROSE = {".md", ".mdx", ".txt"}  # prompts only when the path says so; most of these are documentation
PAGE = re.compile(r"\A---\r?\n(?:(?!---).*\r?\n)*?title\s*:")  # a page of a website that writes about judges, not a judge
SCREENS = {".tsx", ".jsx"}  # a chart of eval results isn't an eval
NOT_PROMPTS = re.compile(r"(^|/)(readme|changelog|contributing|license|history|requirements|package-lock|pnpm-lock|yarn)|(^|/)docs?/", re.I)
MAX_CODE, MAX_DATA = 1_000_000, 30_000_000

EVAL_WORDS = {"eval", "evals", "evaluate", "evaluation", "evaluations", "evaluator", "evaluators", "judge", "judges", "judging", "grader",
              "graders", "grading", "scorer", "scorers", "promptfoo", "promptfooconfig", "evalite", "deepeval", "ragas"}
OUTPUT_WORDS = {"log", "logs", "trace", "traces", "export", "exports", "conversation", "conversations", "chat", "chats", "transcript", "transcripts",
                "session", "sessions", "output", "outputs", "response", "responses"}
PROMPT_WORDS = {"prompt", "prompts", "rubric", "rubrics", "judge", "judges", "grader", "graders"}
LLM_WORDS = re.compile(r"\b(?:llms?|gpt|chatgpt|claude|gemini|openai|anthropic|llama|mistral|prompts?|completions?|judge|chatbot|rag|agent)\b", re.I)
FRAMEWORKS = re.compile(r"\b(deepeval|ragas|promptfoo|autoevals|evalite|inspect_ai|braintrust|langsmith|trulens|opik|giskard|lm_eval)\b", re.I)
HOSTED = {"LangSmith": "langsmith", "Braintrust": "braintrust", "Langfuse": "langfuse", "Phoenix": "phoenix", "Opik": "opik", "Humanloop": "humanloop",
          "Patronus": "patronus", "Confident AI": "confident", "Weights & Biases": "(?:wandb|weave)"}
KEYS = {"LangSmith": "(?:langsmith|langchain)"}  # LangChain apps switch LangSmith on with LANGCHAIN_API_KEY
# Imported, or given a key. A name in a sentence or a list isn't use.
USES = {title: re.compile(rf"^\s*(?:import|from)\s+{name}\b|\b(?:from|require\(|import\(?)\s*[\"']@?(?:[\w-]+/)?{name}\b|\b{KEYS.get(title, name)}_\w*key\b", re.I | re.M)
        for title, name in HOSTED.items()}
LLM_CALL = re.compile(
    r"\.messages\.(?:create|stream|parse)\(|\.chat\.completions\.(?:create|parse|stream)\(|\bresponses\.(?:create|parse|stream)\("
    r"|\blitellm\.a?completion\(|\ba?completion\(\s*model\s*=|\.generate_content(?:_async|_stream)?\(|\.generateContent(?:Stream)?\("
    r"|\b(?:generateText|streamText|generateObject|streamObject)\(|\bChat(?:OpenAI|Anthropic|Google\w+|Groq|Ollama|Bedrock\w*|Mistral\w*)\("
    r"|\binit_chat_model\(|\bollama\.(?:chat|generate)\(|\.converse(?:_stream)?\(|\.invoke_model(?:_with_response_stream)?\(")
JUDGE_PROMPT = re.compile(
    r"\byou are (?:an?|the) [^.\n]{0,70}\b(?:judge|evaluator|grader|rater|assessor)\b"
    r"|\byou (?:are (?:evaluating|grading|judging|scoring|rating|assessing|comparing)|(?:grade|judge|evaluate|score))\b"
    r"|\btasked with (?:evaluating|grading|judging|scoring|assessing)\b"
    r"|\bcompare the\b[^.\n]{0,70}\b(?:ground truth|reference|expected|gold(?:en)?|correct) (?:answer|response|output)\b", re.I)
JUDGE = re.compile(
    JUDGE_PROMPT.pattern +
    r"|\b(?:grade|evaluate|rate|score|assess|judge) (?:the|this|whether the|how well the)(?: [\w']+){0,3} (?:answer|response|output|reply|summary|report|submission|translation)s?\b"
    r"|\bG-?Eval\(|\bllm-rubric\b|\bLLMClassifier\b|\bLLMTestCase\b|\bmodel-graded|\bAnswerRelevancy|\bFaithfulness(?:Metric)?\(|\bllm[_-]judge\b|\bjudge[_-]?(?:model|prompt|llm)\b", re.I)

JUDGE_WORDS = {"judge", "judges", "judging", "grade", "grader", "graders", "grading", "scorer", "scorers", "evaluator", "evaluators"}
FUNCTION = re.compile(r"\b(?:function|const|let|var|func|fn|def)\s+(\w+)")


@dataclass(frozen=True)
class Spot:
    """A line in a file, as evidence."""
    path: str
    line: int
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}" if self.line else self.path


@dataclass
class Source:
    path: str
    lines: List[str]
    code: str  # the text without comments and docstrings, line numbers kept
    strings: List[Tuple[int, str]]  # (first line, text) of each string that could be a prompt
    tree: Optional[ast.AST] = None

    def find(self, pattern: Pattern[str], prompts_only: bool = False, limit: int = 20) -> List[Spot]:
        spots, seen = [], set()
        for first, text in self.strings if prompts_only else [(1, self.code)]:
            for match in pattern.finditer(text):
                line = first + text.count("\n", 0, match.start())
                if line not in seen:
                    seen.add(line)
                    spots.append(self.spot(line))
                if len(spots) >= limit:
                    return spots
        return spots

    def spot(self, line: int) -> Spot:
        text = self.lines[line - 1].strip() if 0 < line <= len(self.lines) else ""
        return Spot(self.path, 0 if self.path.endswith(".ipynb") else line, text)


@dataclass
class Dataset:
    path: str
    rows: List[Dict[str, Any]]
    label_field: str
    labels: List[Optional[bool]]

    @property
    def passes(self) -> int:
        return sum(1 for v in self.labels if v is True)

    @property
    def fails(self) -> int:
        return sum(1 for v in self.labels if v is False)


@dataclass
class Repo:
    files: int = 0
    evals: List[Source] = field(default_factory=list)
    judges: List[Spot] = field(default_factory=list)
    calls: List[Spot] = field(default_factory=list)
    labeled: List[Dataset] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)  # labeled files that came with a harness
    unlabeled: List[str] = field(default_factory=list)  # eval data files without pass/fail labels
    outputs: List[Tuple[str, int]] = field(default_factory=list)  # files of questions and answers nobody has labeled, and their rows
    workflows: List[Source] = field(default_factory=list)
    hosted: List[str] = field(default_factory=list)

    def find(self, pattern: Pattern[str], prompts_only: bool = False) -> List[Spot]:
        """Matches in the eval files. Prose (a prompt in Markdown) counts only when looking at prompts."""
        return [spot for source in self.evals if prompts_only or Path(source.path).suffix not in PROSE for spot in source.find(pattern, prompts_only)]


def words(path: str) -> Set[str]:
    return {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", path)}


def _agent_folders(names: List[str]) -> Tuple[str, ...]:
    """Folders with a SKILL.md hold instructions for a coding agent, this tool's own included. They aren't the app."""
    return tuple(n[:-len("SKILL.md")] for n in names if n.endswith("/SKILL.md"))


def list_files(root: Path) -> List[str]:
    """Files git tracks, plus new ones it doesn't ignore. Every file when this isn't a git repo."""
    try:
        done = subprocess.run(["git", "-C", str(root), "-c", "core.fsmonitor=false", "ls-files", "-co", "--exclude-standard", "-z"],
                              capture_output=True, check=True, timeout=60)
        names = sorted({n for n in done.stdout.decode("utf-8", "replace").split("\0") if n})
    except (OSError, subprocess.SubprocessError):
        names = []
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            names += [os.path.relpath(os.path.join(folder, f), root) for f in sorted(files)]
    names = [n.replace(os.sep, "/") for n in names]
    skip = _agent_folders(names)
    return [n for n in names if not SKIP_DIRS & set(n.split("/")[:-1]) and not n.startswith(skip + (".claude/", ".cursor/", ".agents/", ".codex/"))]


def _read(root: Path, name: str, limit: int) -> Optional[str]:
    path = root / name
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            return None
        return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    except OSError:
        return None


# --- one file ---------------------------------------------------------------


def _blank(lines: List[str], start: Tuple[int, int], end: Tuple[int, int]) -> None:
    for row in range(start[0], end[0] + 1):
        line = lines[row - 1]
        a = start[1] if row == start[0] else 0
        b = end[1] if row == end[0] else len(line)
        lines[row - 1] = line[:a] + " " * (min(b, len(line)) - a) + line[b:]


def parse_python(path: str, text: str) -> Source:
    lines = text.split("\n")
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return Source(path, lines, text, [(1, text)])
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    kept = lines[:]
    strings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                for row in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    kept[row - 1] = ""
            elif len(node.value) > 8:
                strings.append((node.lineno, node.value))
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                _blank(kept, token.start, token.end)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return Source(path, lines, "\n".join(kept), strings, tree)


def parse_file(path: str, text: str) -> Source:
    suffix = Path(path).suffix.lower()
    if suffix == ".ipynb":
        try:
            cells = json.loads(text).get("cells", [])
        except (ValueError, AttributeError):
            cells = []
        code = "\n".join("".join(c.get("source") or []) for c in cells if isinstance(c, dict) and c.get("cell_type") == "code")
        code = re.sub(r"(?m)^\s*[%!].*$", "", code)  # notebook magics aren't Python
        return parse_python(path, code)
    if suffix == ".py":
        return parse_python(path, text)
    lines = text.split("\n")
    code = text
    if suffix in CODE and suffix != ".rb":
        code = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), code, flags=re.S)
        code = re.sub(r"(?m)(^|[\s;{}(),])//.*$", r"\1", code)
    elif suffix in (".yaml", ".yml", ".toml", ".rb", ""):  # "" is a Jenkinsfile
        code = re.sub(r"(?m)^[ \t]*#.*$", "", code)
    return Source(path, lines, code, [(1, code)])


# --- the repo ------------------------------------------------------------------


def _dataset(root: Path, name: str) -> Optional[Dataset]:
    if (root / name).stat().st_size > MAX_DATA:
        return None
    try:
        rows = read_records(str(root / name))
    except (InputError, RecursionError):
        return None
    fields: Dict[str, None] = {}
    for row in rows[:200]:
        for key in row:
            fields[key] = None
    for key in fields:
        if not re.search(r"label|human|gold|annotat|verdict|pass_fail|ground_truth|is_correct", key, re.I) or re.search(r"judge|model|pred", key, re.I):
            continue
        values = [dig(r, key) for r in rows]
        verdicts = [as_verdict(v) if not isinstance(v, (dict, list)) else None for v in values]
        filled = sum(1 for v in values if v not in (None, ""))
        if filled and sum(1 for v in verdicts if v is not None) >= 0.8 * filled:
            return Dataset(name, rows, key, verdicts)
    return Dataset(name, rows, "", [])


def _answered(dataset: Dataset) -> bool:
    """Whether most rows hold a question and an answer, so that a person can read and label them."""
    rows = dataset.rows[:200]
    try:
        traces, _ = to_traces(rows, dataset.path)
    except (InputError, RecursionError):
        return False
    return sum(1 for t in traces if t.query.strip() and t.response.strip()) >= 0.5 * len(rows)


def _calls_that_judge(source: Source) -> List[Spot]:
    """LLM calls in a file or function named after judging, for a judge whose prompt uses none of the usual phrases."""
    calls = source.find(LLM_CALL) if Path(source.path).suffix.lower() in CODE else []
    if not calls or JUDGE_WORDS & words(source.path):
        return calls
    if source.tree is not None:
        spans = [(n.lineno, n.end_lineno or n.lineno) for n in ast.walk(source.tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and JUDGE_WORDS & words(n.name)]
    else:  # without a syntax tree, a function is the 40 lines after its name
        starts = [1 + source.code.count("\n", 0, m.start()) for m in FUNCTION.finditer(source.code) if JUDGE_WORDS & words(m.group(1))]
        spans = [(line, line + 40) for line in starts]
    return [call for call in calls if any(first <= call.line <= last for first, last in spans)]


def scan(root: Path) -> Repo:
    names = list_files(root)
    if not names:
        raise InputError(f"{root}: no files to read")
    repo = Repo(files=len(names))
    hosted: Dict[str, None] = {}
    logs_left = 30  # enough to find something to read, without going through a folder of a thousand logs
    for name in names:
        suffix = Path(name).suffix.lower()
        is_ci = bool(re.match(r"(\.github/workflows/.+\.ya?ml|\.gitlab-ci\.ya?ml|\.circleci/config\.ya?ml|azure-pipelines\.ya?ml|bitbucket-pipelines\.ya?ml|Jenkinsfile)$", name))
        about = words(name)
        named = bool(EVAL_WORDS & about)
        is_code = suffix in CODE
        is_prompt = suffix in PROMPTS and named and not NOT_PROMPTS.search(name)
        if suffix in PROSE:
            is_prompt = is_prompt and bool(about & PROMPT_WORDS) and not about & {"out", "log", "logs"}  # judge.out.txt is what one printed
        if suffix in DATA:
            if re.search(r"package|lock|tsconfig|schema|config", name, re.I):
                continue
            data_name = named or re.search(r"golden|label|annotat|test[_-]?(set|cases?)|cases\.|dataset", name, re.I)
            logs_left -= bool(OUTPUT_WORDS & about)
            from_app = bool(OUTPUT_WORDS & about) and logs_left >= 0 and ".example." not in name
            dataset = _dataset(root, name) if data_name or from_app else None
            if not dataset:
                continue
            if data_name and dataset.label_field:
                repo.labeled.append(dataset)
            elif data_name and len(dataset.rows) > 1:
                repo.unlabeled.append(name)
            if from_app and not dataset.label_field and len(dataset.rows) >= 5 and _answered(dataset):
                repo.outputs.append((name, len(dataset.rows)))
            continue
        if not (is_ci or is_code or is_prompt):
            continue
        text = _read(root, name, MAX_CODE)
        if text is None or suffix in PROSE and PAGE.match(text):
            continue
        if is_ci:
            repo.workflows.append(parse_file(name, text))
            continue
        call = LLM_CALL.search(text) if is_code else None
        benchmark = bool(about & {"benchmark", "benchmarks"})
        in_tests = benchmark or bool(about & {"test", "tests", "testing"})
        if not (call or named or in_tests):
            continue
        is_eval = named and (LLM_WORDS.search(text) or FRAMEWORKS.search(text))
        if suffix in SCREENS:
            is_eval = is_eval and (call or FRAMEWORKS.search(text) or JUDGE_PROMPT.search(text))
        if benchmark and is_code and not is_eval:  # LLM benchmarks, not speed tests
            is_eval = bool(LLM_WORDS.search(text) and re.search(r"pass_rate|accuracy|\bsolved\b|\bcorrect\b|win_rate|num_passed", text))
        if in_tests and not is_eval:  # a judge prompt can sit in tests/prompts.py
            is_eval = bool(JUDGE_PROMPT.search(text)) and bool(parse_file(name, text).find(JUDGE_PROMPT, prompts_only=True, limit=1))
        if not (call or is_eval):
            continue
        source = parse_file(name, text)
        if is_eval or not in_tests:
            hosted.update({title: None for title, uses in USES.items() if uses.search(source.code)})
        if is_eval:
            repo.evals.append(source)
        elif call:
            for spot in source.find(LLM_CALL, limit=3):
                if ".messages." in spot.text and not re.search(r"anthropic|claude", text, re.I):
                    continue  # Twilio and others have messages.create() too
                repo.calls.append(spot)
    # Example data that came with a harness, ours included, says nothing about this app.
    repo.examples = [d.path for d in repo.labeled if ".example." in d.path]
    repo.labeled = [d for d in repo.labeled if ".example." not in d.path]
    repo.hosted = list(hosted)
    repo.judges = repo.find(JUDGE_PROMPT, prompts_only=True) or repo.find(JUDGE) or [s for source in repo.evals for s in _calls_that_judge(source)]
    return repo


def text_key(row: Dict[str, Any]) -> str:
    """The question in a row, normalized, for spotting the same row in two files."""
    return " ".join(normalize(row).query.lower().split())


def prompts_text(repo: Repo) -> Iterator[Tuple[str, str]]:
    for source in repo.evals:
        yield source.path, " ".join(" ".join(text for _, text in source.strings).lower().split())
