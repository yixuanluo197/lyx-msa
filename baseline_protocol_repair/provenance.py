"""Source-only immutable execution snapshots and actual-import provenance.

Dataset archives, checkpoints and framework binaries are never copied here.
External frameworks can be catalogued and hashed without copying their files;
the separate environment manifest records their versions and extension hashes.
"""

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


LOCK_NAME = "SOURCE_LOCK.json"
EXCLUDED = {".git", ".omx", "__pycache__", ".pytest_cache", "experiments", "reports",
            "pytest-of-yangbin", ".venv", "venv", "site-packages"}
AUTO_METADATA = ("downstream_v2/protocol.json", "baseline_protocol_repair/protocol.json",
                 "experiments/baseline_retraining_20261211/phase1_audit/FEATURE_EVIDENCE.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def _git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo)


def _safe_source(repo, name):
    name = Path(name)
    if name.is_absolute() or ".." in name.parts or name.suffix not in {".py", ".json", ".md", ".txt", ".sh", ".yaml", ".yml"}:
        raise ValueError(f"Not an allowed relative source/metadata path: {name}")
    path = repo/name
    if path.is_symlink() or not path.resolve().is_relative_to(repo) or not path.is_file():
        raise ValueError(f"Missing, escaped or symlinked source: {name}")
    if path.stat().st_size > 2_000_000:
        raise ValueError(f"Refuse a large source/metadata file: {name}")
    # Source/metadata is textual; binary archives cannot masquerade as JSON.
    path.read_text(encoding="utf-8")
    return path


def _module_name(name):
    path = Path(name)
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def static_dependencies(source_bytes, entry_modules=None, known_project_roots=()):
    """Resolve project imports, including namespace packages and literal imports.

    All source files are copied, including unused helpers. Missing optional
    imports outside the selected entry closure are reported rather than treated
    as dependencies of the executed training entry point.
    """
    modules = {_module_name(name): name for name in source_bytes if name.endswith(".py")}
    project_roots = {name.split(".")[0] for name in modules} | set(known_project_roots)
    packages = {".".join(name.split(".")[:i]) for name in modules
                for i in range(1, len(name.split(".")))}
    graph, unresolved, external = {}, {}, set()
    for module, name in modules.items():
        tree = ast.parse(source_bytes[name], filename=name)
        package = module if Path(name).name == "__init__.py" else module.rpartition(".")[0]
        candidates = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                candidates.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package.split(".") if package else []
                    if node.level > len(base):
                        unresolved.setdefault(module, []).append("invalid relative import")
                        continue
                    base = base[:len(base)-node.level+1]
                    if node.module:
                        base += node.module.split(".")
                    target = ".".join(base)
                else:
                    target = node.module or ""
                if target:
                    candidates.append(target)
                # A from-import may name an attribute; only known modules or
                # namespaces are followed, not arbitrary classes/functions.
                for alias in node.names:
                    child = ".".join(filter(None, (target, alias.name)))
                    if child in modules or child in packages:
                        candidates.append(child)
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                function = node.func
                literal_import = ((isinstance(function, ast.Name) and function.id == "__import__")
                                  or (isinstance(function, ast.Attribute) and function.attr == "import_module"))
                if literal_import and isinstance(node.args[0].value, str):
                    candidates.append(node.args[0].value)
        dependencies = set()
        for target in candidates:
            if not target:
                continue
            if target in modules:
                dependencies.add(target)
            elif target in packages:
                initializer = target+".__init__"
                if initializer in modules:
                    dependencies.add(initializer)
            elif target.split(".")[0] in project_roots:
                unresolved.setdefault(module, []).append(target)
            else:
                external.add(target.split(".")[0])
        graph[module] = sorted(dependencies)
    entries = list(entry_modules or [m for m in modules if m.startswith("baseline_protocol_repair.")
                                    and not Path(modules[m]).name.startswith("test_")])
    if not entries:
        entries = sorted(modules)
    missing_entries = sorted(set(entries)-modules.keys())
    if missing_entries:
        raise ValueError(f"Missing execution entry modules: {missing_entries}")
    reachable, pending = set(), list(entries)
    while pending:
        current = pending.pop()
        if current in reachable:
            continue
        reachable.add(current)
        pending.extend(graph[current])
    missing_reachable = {m: sorted(set(unresolved[m])) for m in sorted(reachable) if m in unresolved}
    return {"entry_modules": entries, "reachable_project_modules": sorted(reachable),
            "resolved_project_imports": graph, "missing_reachable_project_imports": missing_reachable,
            "unavailable_imports_in_other_copied_sources": {m: sorted(set(v)) for m, v in sorted(unresolved.items()) if m not in reachable},
            "external_import_roots": sorted(external)}


def freeze_source(repo, private_snapshot, config, environment_manifest, *, extra_metadata=(), entry_modules=None):
    """Copy all checked-out project Python sources into a NEW immutable snapshot.

    The manifest captures HEAD, full scoped tracked diff and complete untracked
    source contents. Capture is valid even before a commit, though a clean
    implementation commit is preferable. Later source editing cannot pollute
    workers executed from this snapshot.
    """
    repo, destination = Path(repo).resolve(), Path(private_snapshot).resolve()
    if destination.exists():
        raise FileExistsError("Preserve the existing execution snapshot")
    if destination.is_relative_to(repo):
        raise ValueError("Execution snapshot must be outside the mutable code worktree")
    paths = []
    for path in repo.rglob("*.py"):
        relative = path.relative_to(repo)
        if not EXCLUDED.intersection(relative.parts):
            paths.append(_safe_source(repo, relative))
    for name in [*AUTO_METADATA, *extra_metadata]:
        if (repo/name).exists() or name in extra_metadata:
            paths.append(_safe_source(repo, name))
    paths = sorted(set(paths))
    source_bytes = {str(p.relative_to(repo)): p.read_bytes() for p in paths}
    if not source_bytes:
        raise ValueError("No project source files to freeze")
    tracked_names = _git(repo, "ls-tree", "-r", "--name-only", "HEAD").decode().splitlines()
    # A missing sparse-checkout package must not silently be labelled external.
    known_roots = {(_module_name(name).split(".")[0]) for name in tracked_names
                   if name.endswith(".py") and not EXCLUDED.intersection(Path(name).parts)}
    dependency_graph = static_dependencies(source_bytes, entry_modules, known_roots)
    if dependency_graph["missing_reachable_project_imports"]:
        raise ValueError(f"Incomplete static project import closure: {dependency_graph['missing_reachable_project_imports']}")
    if isinstance(environment_manifest, (str, Path)):
        environment_manifest = json.loads(Path(environment_manifest).read_bytes())
    config_raw, environment_raw = _json_bytes(config), _json_bytes(environment_manifest)
    selected = sorted(source_bytes)
    tracked_diff = _git(repo, "diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", *selected)
    untracked = set(_git(repo, "ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"))
    untracked_contents = {name: source_bytes[name].decode("utf-8") for name in selected if name in untracked}
    git_context = {"commit": _git(repo, "rev-parse", "HEAD").decode().strip(),
                   "branch": _git(repo, "branch", "--show-current").decode().strip(),
                   "status_porcelain_z": _git(repo, "status", "--porcelain=v1", "-z").decode(),
                   "tracked_source_diff": tracked_diff.decode("utf-8"),
                   "untracked_source_contents": untracked_contents,
                   "scope": "all selected Python and explicit metadata files; no dataset or weight diff"}
    generated = {"FROZEN_CONFIG.json": config_raw, "FROZEN_ENVIRONMENT.json": environment_raw,
                 "SOURCE_GIT_CONTEXT.json": _json_bytes(git_context)}
    if set(generated) & set(source_bytes):
        raise ValueError("Generated provenance filename collides with source")
    expected = {name: hashlib.sha256(raw).hexdigest() for name, raw in {**source_bytes, **generated}.items()}
    destination.mkdir(parents=True)
    for name, raw in {**source_bytes, **generated}.items():
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    for path in paths:
        name = str(path.relative_to(repo))
        if sha256(path) != expected[name]:
            raise ValueError(f"Mutable source changed while freezing: {name}")
    lock = {"schema": "phase2_source_execution_lock_v1", "snapshot": str(destination),
            "mutable_repository": str(repo), "git_commit": git_context["commit"],
            "git_branch": git_context["branch"], "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "files_sha256": expected, "code_sha256": {name: expected[name] for name in source_bytes if name.endswith(".py")},
            "config_sha256": expected["FROZEN_CONFIG.json"],
            "environment_sha256": expected["FROZEN_ENVIRONMENT.json"],
            "git_context_sha256": expected["SOURCE_GIT_CONTEXT.json"],
            "static_dependency_graph": dependency_graph,
            "large_binary_files_copied": False, "test_dataset_files_copied": False}
    (destination/LOCK_NAME).write_bytes(_json_bytes(lock))
    verify_source(destination)
    return lock


def verify_source(snapshot_or_lock):
    """Verify frozen file bytes and reject extra executable/source payloads."""
    if isinstance(snapshot_or_lock, dict):
        lock = snapshot_or_lock
        root = Path(lock["snapshot"]).resolve()
        on_disk = json.loads((root/LOCK_NAME).read_bytes())
        if on_disk != lock:
            raise ValueError("Provided execution lock differs from its snapshot")
    else:
        path = Path(snapshot_or_lock)
        path = path/LOCK_NAME if path.is_dir() else path
        lock = json.loads(path.read_bytes())
        root = path.parent.resolve()
        if root != Path(lock["snapshot"]).resolve():
            raise ValueError("Snapshot location differs from the frozen lock")
    for name, expected in lock["files_sha256"].items():
        path = root/name
        if ".." in Path(name).parts or Path(name).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe frozen source path")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual != set(lock["files_sha256"]) | {LOCK_NAME}:
        raise ValueError("Unexpected files in immutable source snapshot")
    return lock


def capture_runtime_modules(project_root, *, forbidden_project_roots=(), lock=None, include_external=False):
    """Bind the actual import closure and reject mutable-worktree imports."""
    root = Path(project_root).resolve()
    if lock is not None:
        verify_source(lock)
    forbidden = [Path(p).resolve() for p in forbidden_project_roots]
    if lock is not None and Path(lock["mutable_repository"]).resolve() != root:
        forbidden.append(Path(lock["mutable_repository"]).resolve())
    project, external, digest_cache = {}, {}, {}
    for name, module in sorted(sys.modules.copy().items()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix == ".pyc":
            try:
                path = Path(importlib.util.source_from_cache(str(path))).resolve()
            except ValueError:
                pass
        if path.is_relative_to(root):
            relative = str(path.relative_to(root))
            if not path.is_file():
                raise ValueError(f"Imported project source disappeared: {relative}")
            digest = sha256(path)
            if lock is not None and lock["files_sha256"].get(relative) != digest:
                raise ValueError(f"Runtime imported undeclared or changed project source: {relative}")
            project[name] = {"path": relative, "sha256": digest}
        elif any(path.is_relative_to(p) for p in forbidden):
            # Private execution snapshots may reside beneath the historical
            # data repository. Their exact active subtree is already allowed
            # above; imports from the historical source tree remain forbidden.
            raise ValueError(f"Runtime imported mutable/forbidden project module: {name}: {path}")
        elif include_external and path.is_file():
            if path not in digest_cache:
                digest_cache[path] = sha256(path)
            external[name] = {"path": str(path), "sha256": digest_cache[path]}
    return {"project_modules": project, "external_modules": external,
            "project_module_count": len(project), "test_data_accessed": False,
            "external_hash_authority": "separate frozen environment manifest"}
