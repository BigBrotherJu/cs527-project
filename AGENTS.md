# AGENTS.md

Guidance for coding agents working in this repository. See README.md for what the project is and how to run it.

## File formatting

- **Line length.** Write code files with lines of at most 80 characters: Python, shell, Dockerfiles and TOML. When a line would be longer, wrap it by grouping arguments, splitting a string into adjacent literals, or naming an intermediate value. A string split this way must stay identical, which matters most for text the agent or the model reads (prompts, tool descriptions).
- **Final newline.** End every non-empty file with exactly one newline: no missing newline at the end, and no blank line after the last line. Empty files, such as `__init__.py`, stay empty.

Exceptions to the line length:

- Markdown files (README.md, this file) put each paragraph on one line.
- Data files (`shapes.json`, `hidden_shapes.json`) keep one shape per line.
- Upstream diffs (`ref.patch`) are kept as they are.
- Prompt templates (`agent/prompt.yaml`) keep their exact content, even where a line is longer.

To check:

```bash
git ls-files '*.py' '*.sh' '*.toml' '*Dockerfile' | xargs awk 'length > 80 {print FILENAME ":" FNR}'
git ls-files | while read f; do [ -s "$f" ] && { [ "$(tail -c1 "$f" | xxd -p)" = 0a ] && [ "$(tail -c2 "$f" | xxd -p)" != 0a0a ] || echo "$f"; }; done
```

## No hardcoding

Define every name, path or setting in one place and refer to it everywhere else. Task-specific values (commits, tests, shapes, commands) belong in the task's `task.toml`; project-wide values (image names, directories, the GPU lock) belong in a constant in `benchmark/task.py` or the module that owns them. Other code, comments and docstrings use that constant or field instead of repeating its value, so changing it takes one edit.
