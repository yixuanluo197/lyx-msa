"""Synthetic Git/source fixtures; no models, weights or dataset arrays."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from .provenance import (capture_runtime_modules, freeze_source, sha256,
                         static_dependencies, verify_source)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="phase2-provenance-")
        self.base = Path(self.temporary.name)
        self.repo = self.base/"repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo/"baseline_protocol_repair").mkdir()
        (self.repo/"baseline_protocol_repair/run.py").write_text("from . import data\nVALUE = data.VALUE\n")
        (self.repo/"baseline_protocol_repair/data.py").write_text("VALUE = 3\n")
        (self.repo/"downstream_v2").mkdir()
        (self.repo/"downstream_v2/protocol.json").write_text('{"batch_size":16}\n')
        self.git("add", "--", "baseline_protocol_repair/run.py", "baseline_protocol_repair/data.py",
                 "downstream_v2/protocol.json")
        self.git("-c", "user.name=Phase2 tests", "-c", "user.email=phase2@example.invalid", "commit", "-qm", "fixture")
        self.snapshot = self.base/"snapshot"

    def tearDown(self):
        self.temporary.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo)

    def freeze(self, **kwargs):
        return freeze_source(self.repo, self.snapshot, {"seed": 20261203}, {"torch": "fixture"}, **kwargs)

    def test_snapshot_preserves_code_config_git_and_train_metadata(self):
        metadata = self.repo/"experiments/baseline_retraining_20261211/phase1_audit/FEATURE_EVIDENCE.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text('{"test_label_reads":0}\n')
        lock = self.freeze()
        self.assertEqual(verify_source(self.snapshot), lock)
        self.assertEqual(lock["git_commit"], self.git("rev-parse", "HEAD").decode().strip())
        self.assertEqual((self.snapshot/metadata.relative_to(self.repo)).read_bytes(), metadata.read_bytes())
        self.assertEqual(json.loads((self.snapshot/"FROZEN_CONFIG.json").read_text()), {"seed": 20261203})
        self.assertFalse(lock["large_binary_files_copied"])
        self.assertIn("baseline_protocol_repair.data", lock["static_dependency_graph"]["reachable_project_modules"])

    def test_tracked_diff_and_full_untracked_source_are_frozen(self):
        (self.repo/"baseline_protocol_repair/data.py").write_text("VALUE = 4\n")
        (self.repo/"baseline_protocol_repair/new.py").write_text("NEW = 'entire new file'\n")
        self.freeze()
        context = json.loads((self.snapshot/"SOURCE_GIT_CONTEXT.json").read_text())
        self.assertIn("+VALUE = 4", context["tracked_source_diff"])
        self.assertEqual(context["untracked_source_contents"]["baseline_protocol_repair/new.py"], "NEW = 'entire new file'\n")

    def test_no_existing_snapshot_is_overwritten(self):
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_mutable_source_edits_do_not_change_snapshot(self):
        lock = self.freeze()
        (self.repo/"baseline_protocol_repair/data.py").write_text("VALUE = 999\n")
        verify_source(lock)
        self.assertEqual((self.snapshot/"baseline_protocol_repair/data.py").read_text(), "VALUE = 3\n")

    def test_modified_snapshot_or_extra_source_is_rejected(self):
        self.freeze()
        target = self.snapshot/"baseline_protocol_repair/data.py"
        target.write_text("VALUE = 99\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_source(self.snapshot)
        target.write_text("VALUE = 3\n")
        (self.snapshot/"extra.py").write_text("print('surprise')\n")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            verify_source(self.snapshot)

    def test_binary_weight_extra_or_symlink_is_rejected(self):
        (self.repo/"weight.pt").write_bytes(b"fake tensor")
        with self.assertRaisesRegex(ValueError, "allowed relative"):
            self.freeze(extra_metadata=("weight.pt",))
        (self.repo/"baseline_protocol_repair/link.py").symlink_to(self.repo/"baseline_protocol_repair/data.py")
        with self.assertRaisesRegex(ValueError, "symlinked"):
            self.freeze()

    def test_snapshot_cannot_be_nested_inside_mutable_repository(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            freeze_source(self.repo, self.repo/"snapshot", {}, {})

    def test_missing_reachable_project_import_fails(self):
        (self.repo/"baseline_protocol_repair/run.py").write_text("from baseline_protocol_repair.missing import X\n")
        with self.assertRaisesRegex(ValueError, "Incomplete static"):
            self.freeze()
        self.assertFalse(self.snapshot.exists())

    def test_namespace_and_relative_import_graph(self):
        sources = {"a/run.py": b"from . import data\nfrom a.data import VALUE\nimport json\n",
                   "a/data.py": b"VALUE = 1\n", "unused.py": b"import a.unavailable\n"}
        graph = static_dependencies(sources, ["a.run"])
        self.assertEqual(graph["reachable_project_modules"], ["a.data", "a.run"])
        self.assertFalse(graph["missing_reachable_project_imports"])
        self.assertIn("unused", graph["unavailable_imports_in_other_copied_sources"])
        self.assertIn("json", graph["external_import_roots"])

    def test_tracked_but_unavailable_sparse_module_is_not_external(self):
        (self.repo/"omitted_helper.py").write_text("HELPER = 1\n")
        self.git("add", "--", "omitted_helper.py")
        self.git("-c", "user.name=Phase2 tests", "-c", "user.email=phase2@example.invalid", "commit", "-qm", "helper")
        (self.repo/"omitted_helper.py").unlink()
        (self.repo/"baseline_protocol_repair/run.py").write_text("import omitted_helper\n")
        with self.assertRaisesRegex(ValueError, "Incomplete static"):
            self.freeze()

    def test_runtime_imported_sources_bind_to_manifest(self):
        lock = self.freeze()
        module = types.ModuleType("phase2_fixture")
        module.__file__ = str(self.snapshot/"baseline_protocol_repair/data.py")
        with patch.dict(sys.modules, {"phase2_fixture": module}):
            result = capture_runtime_modules(self.snapshot, lock=lock)
        self.assertEqual(result["project_modules"]["phase2_fixture"]["sha256"],
                         sha256(self.snapshot/"baseline_protocol_repair/data.py"))

    def test_runtime_import_from_mutable_or_original_root_fails(self):
        lock = self.freeze()
        module = types.ModuleType("phase2_bad_fixture")
        module.__file__ = str(self.repo/"baseline_protocol_repair/data.py")
        with patch.dict(sys.modules, {"phase2_bad_fixture": module}):
            with self.assertRaisesRegex(ValueError, "forbidden"):
                capture_runtime_modules(self.snapshot, lock=lock)
        original = self.base/"original"
        original.mkdir()
        module.__file__ = str(original/"model.py")
        with patch.dict(sys.modules, {"phase2_bad_fixture": module}):
            with self.assertRaisesRegex(ValueError, "forbidden"):
                capture_runtime_modules(self.snapshot, forbidden_project_roots=(original,))

    def test_manifest_path_escape_rejected(self):
        lock = self.freeze()
        path = self.snapshot/"SOURCE_LOCK.json"
        lock["files_sha256"]["../outside.py"] = "0"*64
        path.write_text(json.dumps(lock))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            verify_source(path)

    def test_external_modules_are_optional_read_only_hashes(self):
        external_path = self.base/"external_fixture.py"
        external_path.write_text("VERSION = 'fixture'\n")
        module = types.ModuleType("phase2_external_fixture")
        module.__file__ = str(external_path)
        # Scope the synthetic catalog to one external file, without opening any
        # framework binary or loading any actual package in this test.
        with patch.dict(sys.modules, {"phase2_external_fixture": module}, clear=True):
            omitted = capture_runtime_modules(self.repo)
            included = capture_runtime_modules(self.repo, include_external=True)
        self.assertEqual(omitted["external_modules"], {})
        self.assertEqual(included["external_modules"]["phase2_external_fixture"]["sha256"], sha256(external_path))

    def test_snapshot_subtree_allowed_beneath_historical_data_repository(self):
        historical = self.base/"historical_data_repo"
        self.snapshot = historical/"private/execution_source"
        lock = self.freeze()
        own = types.ModuleType("phase2_private_snapshot_fixture")
        own.__file__ = str(self.snapshot/"baseline_protocol_repair/data.py")
        with patch.dict(sys.modules, {"phase2_private_snapshot_fixture": own}):
            result = capture_runtime_modules(self.snapshot, lock=lock, forbidden_project_roots=(historical,))
        self.assertIn("phase2_private_snapshot_fixture", result["project_modules"])
        outside = types.ModuleType("phase2_historical_source_fixture")
        outside.__file__ = str(historical/"model.py")
        with patch.dict(sys.modules, {"phase2_historical_source_fixture": outside}):
            with self.assertRaisesRegex(ValueError, "forbidden"):
                capture_runtime_modules(self.snapshot, lock=lock, forbidden_project_roots=(historical,))


if __name__ == "__main__":
    unittest.main()
