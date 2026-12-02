# AGENTS.md

Guidance for coding agents working in this repository. See README.md for what the project is and how to run it.

## File formatting

- **Line length.** Write code files with lines of at most 80 characters: Python, shell, Dockerfiles and TOML. When a line would be longer, wrap it by grouping arguments, splitting a string into adjacent literals, or naming an intermediate value. A string split this way must stay identical, which matters most for text the agent or the model reads (prompts, tool descriptions).
- **Final newline.** End every non-empty file with exactly one newline: no missing newline at the end, and no blank line after the last line. Empty files, such as `__init__.py`, stay empty.

Exceptions to the line length:

- Markdown files (README.md, this file) put each paragraph on one line.
- Data files (`shapes.json`, `hidden_shapes.json`) keep one shape per line.
- Upstream diffs (`ref.patch`) are kept as they are.
- Agent configs (`agents/*/config.yaml`) keep their templates' exact content, even where a line is longer.

To check:

```bash
git ls-files '*.py' '*.sh' '*.toml' '*Dockerfile' | xargs awk 'length > 80 {print FILENAME ":" FNR}'
git ls-files | while read f; do [ -s "$f" ] && { [ "$(tail -c1 "$f" | xxd -p)" = 0a ] && [ "$(tail -c2 "$f" | xxd -p)" != 0a0a ] || echo "$f"; }; done
```

## No hardcoding

Define every name, path or setting in one place and refer to it everywhere else. Task-specific values (commits, tests, shapes, commands) belong in the task's `task.toml`; project-wide values belong in a class attribute of what they describe in `benchmark/core.py` (paths inside containers in `Container`, used as `Container.NAME` so they read apart from host paths; the docker binary in `LocalHost`; GPU lock files in `Gpu`; the task's files as properties of `Task`), the one project-wide name prefix in `core.PREFIX`, or values specific to one module in that module. task.toml's fields are defined once, by the `TaskConfig` dataclass in `benchmark/core.py`; read them only through `task.config`. Other code, comments and docstrings use that constant or field instead of repeating its value, so changing it takes one edit.

## Adding a task

Follow [docs/adding-a-task.md](docs/adding-a-task.md). When a change alters what it describes (a task.toml field, bench_task.py's interface, the paths evaluation discards), update that guide too.
