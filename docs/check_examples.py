#!/usr/bin/env python3
"""Compare the tables and examples of README.md and docs/ with the source files.

Standard library only: the sources are read as an AST, the package is not imported.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_ww_plugin_wakeforge"
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]

errors = []


def check(ok, message):
    if not ok:
        errors.append(message)


def tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def assigned(module, name):
    for node in ast.walk(module):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return node.value
    raise KeyError(name)


def config_reads(module):
    """Keys read from the config, with the literal default of ``config.get`` (or None)."""
    keys = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" \
                and ast.unparse(node.func.value) == "self.config" and node.args:
            default = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
            key = node.args[0].value
            keys[key] = keys.get(key) if default is None else default
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in ("self.config", "cfg") \
                and isinstance(node.slice, ast.Constant):
            keys.setdefault(node.slice.value, None)
    return keys


def tables(path):
    """Every markdown table of a page as a list of rows; the first row is the header."""
    found, rows = [], []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        line = line.strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(set(c) <= set(":- ") for c in cells):
                rows.append(cells)
        elif rows:
            found.append(rows)
            rows = []
    return found


def table(path, *header):
    for rows in tables(path):
        if rows[0] == list(header):
            return rows[1:]
    errors.append(f"{path.name}: no table with the header {header}")
    return []


def names(cell):
    return re.findall(r"`([^`]+)`", cell)


def shown(value):
    return f"`{str(value).lower() if isinstance(value, bool) else value}`"


def fences(path, language):
    return re.findall(rf"^ *```{language}\n(.*?)^ *```", path.read_text(encoding="utf-8"), re.S | re.M)


plugin = tree(PKG / "__init__.py")
zeroshot = tree(PKG / "zeroshot.py")
pretrained = tree(PKG / "pretrained.py")
demo = tree(PKG / "demo.py")
models_test = tree(ROOT / "test" / "test_models.py")
docs = ROOT / "docs"

# Entry points and JSON blocks
entry_points = set(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["entry-points"]["opm.wake_word"])
used_modules = set()
json_blocks = 0
for page in PAGES:
    for block in fences(page, "json"):
        json_blocks += 1
        try:
            data = json.loads(block)
        except ValueError as e:
            errors.append(f"{page.name}: JSON block does not parse: {e}")
            continue
        for section in data.get("hotwords", {}).values():
            used_modules.add(section["module"])
            keys = config_reads(zeroshot if section["module"].endswith("zeroshot") else plugin)
            unknown = set(section) - set(keys) - {"module", "listen"}
            check(not unknown, f"{page.name}: unknown config keys {sorted(unknown)}")
check(used_modules == entry_points, f"modules in JSON blocks {used_modules} != entry points {entry_points}")
print(f"compared {json_blocks} JSON blocks and {len(entry_points)} entry points")

# Config keys and defaults of the trained-model engine
reads = config_reads(plugin)
page = docs / "configuration.md"
rows = [r for t in tables(page) if t[0][0] == "Key" for r in t[1:]]
listed = {names(r[0])[0] for r in rows}
check(listed == set(reads), f"configuration.md keys differ: only in page {listed - set(reads)}, "
                            f"only in source {set(reads) - listed}")
for row in [r for t in tables(page) if t[0][:2] == ["Key", "Default"] for r in t[1:]]:
    key = names(row[0])[0]
    if reads.get(key) is not None:
        check(row[1].startswith(shown(reads[key])), f"configuration.md: default of {key} is {reads[key]}")
    elif key == "streaming_features":
        check(row[1] == "`true` for a model trained on streamed features, else `false`",
              f"configuration.md: default of {key} follows the model")
    else:
        check(not row[1].startswith("`"), f"configuration.md: {key} has no literal default")

ready = ast.literal_eval(assigned(plugin, "ready_defaults"))
other = next(ast.literal_eval(n.value) for n in ast.walk(plugin)
             if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "cfg"
             and isinstance(n.value, ast.Dict) and "smoothing" in ast.unparse(n.value)
             and "**" not in ast.unparse(n.value))
for row in table(page, "Key", "Ready model or calibrated head", "Other head"):
    key = names(row[0])[0]
    if key in ready:
        check(row[1] == f"`{ready[key]}`", f"configuration.md: ready default of {key} is {ready[key]}")
    check(row[2] == f"`{other[key]}`", f"configuration.md: other default of {key} is {other[key]}")
for row in table(ROOT / "README.md", "Key", "Default", "Effect"):
    check(names(row[0])[0] in reads, f"README.md: unknown key {row[0]}")
readme = {names(r[0])[0]: r[1] for r in table(ROOT / "README.md", "Key", "Default", "Effect")}
for key, cell in (("threshold", f"from the model, else `{other['threshold']}`"),
                  ("debounce_sec", f"`{ready['debounce_sec']}` for a ready or calibrated model, "
                                   f"else `{other['debounce_sec']}`")):
    check(readme.get(key) == cell, f"README.md: default of {key} is {cell}")
print(f"compared {len(reads)} config keys of the trained-model engine")

# Keys, defaults and threshold rule of the zero-shot engine
reads = config_reads(zeroshot)
rows = table(docs / "zero-shot.md", "Key", "Default", "Effect")
listed = {names(r[0])[0] for r in rows}
check(listed == set(reads), f"zero-shot.md keys differ: {listed ^ set(reads)}")
for row in rows:
    key = names(row[0])[0]
    if reads.get(key) is not None:
        check(row[1] == shown(reads[key]), f"zero-shot.md: default of {key} is {reads[key]}")
    else:
        check("`" not in row[1], f"zero-shot.md: {key} has no literal default")
rule = next(n for n in zeroshot.body if isinstance(n, ast.FunctionDef) and n.name == "default_threshold")
expression = ast.unparse(rule.body[-1].value)
check(expression == "max(-0.05 * (n_phones - 3), -0.29)", f"zero-shot.md: threshold rule is {expression}")
for text in ("-0.05 for each phone above three", "-0.29 from nine phones"):
    check(text in (docs / "zero-shot.md").read_text(), f"zero-shot.md: missing '{text}'")
print(f"compared {len(reads)} config keys of the zero-shot engine")

# Ready models
entries = assigned(models_test, "_METADATA")
meta = {name.value: {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(entry.keys, entry.values)
                     if ast.literal_eval(k) == "wake_word"}
        for name, entry in zip(entries.keys, entries.values)}
for loop in (n for n in models_test.body if isinstance(n, ast.For)):
    for word in ast.literal_eval(loop.iter):
        meta[f"wakehubert_{word.replace(' ', '_')}_streaming"] = {"wake_word": word}
plain = {n for n in meta if not n.endswith("_streaming")}
page = (docs / "models.md").read_text()
rows = table(docs / "models.md", "Language", "Ready models")
listed = {n for r in rows for n in names(r[1])}
check(listed == plain, f"models.md models differ: {listed ^ plain}")
streaming = set(re.findall(r"`(wakehubert_\w+_streaming)`", page))
check(streaming == set(meta) - plain, f"models.md streaming models differ: {streaming ^ (set(meta) - plain)}")
words = {m["wake_word"] for m in meta.values()}
check(f"ready models for {len(words)} wake words" in (docs / "index.md").read_text(),
      f"index.md: the test lists {len(words)} wake words")
for path in PAGES:
    for name in re.findall(r"wakehubert_\w+", path.read_text()):
        if name in meta or name == "wakehubert_":
            continue
        errors.append(f"{path.name}: unknown model {name}")
confused = ast.literal_eval(assigned(models_test, "_CONFUSED_WITH"))
documented = {names(r[0])[0]: set(names(r[1])) for r in table(docs / "models.md", "Model word", "Also fires on")}
check(documented == confused, "models.md: the similar-words table differs from _CONFUSED_WITH")
print(f"compared {len(meta)} ready models and {len(confused)} similar-word rows")

# Featurizers
repos = {}
for key, value in zip(assigned(pretrained, "_REPOS").keys, assigned(pretrained, "_REPOS").values):
    licence, _, float32, int8 = value.elts
    repos[key.value] = (licence.id, float32.value is not None, int8.value is not None)
licences = {}
for node in pretrained.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
        licences = dict(zip((t.id for t in node.targets[0].elts), ast.literal_eval(node.value)))
expected = {name: [licences[l], "yes" if f else "no", "yes" if i else "no"] for name, (l, f, i) in repos.items()}
rows = table(docs / "own-models.md", "Name", "License", "float32 runs live", "int8 runs live")
documented = {names(r[0])[0]: r[1:] for r in rows}
check(documented == expected, f"own-models.md: featurizer table differs: "
                              f"{sorted(k for k in documented.keys() | expected.keys() if documented.get(k) != expected.get(k))}")
print(f"compared {len(expected)} featurizers")

# Demo options
options = {}
for node in ast.walk(demo):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
        default = next((k.value.value for k in node.keywords
                        if k.arg == "default" and isinstance(k.value, ast.Constant)), None)
        options[node.args[0].value] = default
rows = table(docs / "demo.md", "Option", "Default", "Effect")
documented = {names(r[0])[0]: r[1] for r in rows}
check(set(documented) == set(options), f"demo.md options differ: {set(documented) ^ set(options)}")
for option, default in options.items():
    cell = documented.get(option, "")
    check(cell == f"`{default}`" if default is not None else "`" not in cell,
          f"demo.md: default of {option} is {default}")
print(f"compared {len(options)} demo options")

# Python blocks compile and import names that the source defines
python_blocks = 0
for page in PAGES:
    for block in fences(page, "python"):
        python_blocks += 1
        module = ast.parse(block)
        for node in module.body:
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ovos_ww_plugin_wakeforge"):
                source = PKG / f"{node.module.partition('.')[2] or '__init__'}.py"
                defined = {n.name for n in tree(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                missing = {a.name for a in node.names} - defined
                check(not missing, f"{page.name}: {node.module} does not define {sorted(missing)}")
print(f"compiled {python_blocks} Python blocks")

# Classes, functions and members of python.md
classes = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["entry-points"]["opm.wake_word"]
rows = table(docs / "python.md", "Class", "Module")
documented = {f"{names(r[1])[0]}:{names(r[0])[0]}" for r in rows}
check(documented == set(classes.values()), f"python.md: classes differ: {documented ^ set(classes.values())}")
functions = {f"{n.name}({', '.join(a.arg for a in n.args.args)})" for n in plugin.body
             if isinstance(n, ast.FunctionDef)}
rows = table(docs / "python.md", "Function", "Result")
for row in rows:
    check(names(row[0])[0] in functions, f"python.md: no function {row[0]}")
members = {n.name for m in (plugin, zeroshot) for n in ast.walk(m) if isinstance(n, ast.FunctionDef)}
members |= {n.attr for m in (plugin, zeroshot) for n in ast.walk(m)
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)}
member_rows = table(docs / "python.md", "Member", "Use")
for row in member_rows:
    check(names(row[0])[0].partition("(")[0] in members, f"python.md: no member {row[0]}")
print(f"compared {len(classes)} classes, {len(rows)} functions and {len(member_rows)} members")

for error in errors:
    print("DIFF:", error)
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)
