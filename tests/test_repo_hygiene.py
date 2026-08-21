"""Package-level hygiene: importable, no W&B, no dissertation coupling, no leaked paths."""
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / 'src' / 'dear_highres'

# Attribution text (author name/email in LICENSE, NOTICE, CITATION.cff, README) is
# intentional and excluded from the leaked-path/personal-info scan below.
ATTRIBUTION_FILES = {'LICENSE', 'NOTICE', 'CITATION.cff', 'README.md', 'CHANGELOG.md'}


class PackageImportTest(unittest.TestCase):
    def test_package_imports_cleanly(self):
        result = subprocess.run(
            [sys.executable, '-c', 'import dear_highres; print(dear_highres.__version__)'],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_public_command_help(self):
        for module in (
            'dear_highres.train', 'dear_highres.evaluate', 'dear_highres.sample',
            'dear_highres.reconstruct', 'dear_highres.counterfactuals',
            'dear_highres.convert_checkpoint',
        ):
            result = subprocess.run(
                [sys.executable, '-m', module, '--help'],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)


class NoWandbTest(unittest.TestCase):
    def test_no_wandb_references_anywhere_in_the_package(self):
        hits = []
        for path in SRC_ROOT.rglob('*.py'):
            text = path.read_text(encoding='utf-8')
            if re.search(r'wandb', text, re.IGNORECASE):
                hits.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(hits, [])

    def test_no_wandb_references_in_configs_or_docs(self):
        hits = []
        for directory in ('configs', 'docs', 'examples'):
            for path in (REPO_ROOT / directory).rglob('*'):
                if path.is_file():
                    text = path.read_text(encoding='utf-8', errors='ignore')
                    if re.search(r'wandb', text, re.IGNORECASE):
                        hits.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(hits, [])


class NoDissertationCouplingTest(unittest.TestCase):
    def test_no_dissertation_namespaced_imports(self):
        hits = []
        pattern = re.compile(r'^\s*(from|import)\s+(src\.|experiments\.|src\b)')
        for path in SRC_ROOT.rglob('*.py'):
            for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
                if pattern.match(line):
                    hits.append('{}:{}: {}'.format(path.relative_to(REPO_ROOT), lineno, line.strip()))
        self.assertEqual(hits, [])


class NoLeakedPathsTest(unittest.TestCase):
    def test_no_absolute_local_paths_or_usernames(self):
        # Scans the shipped package and configs only: this test file itself
        # necessarily contains the detection pattern as a string literal.
        hits = []
        pattern = re.compile(r'/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|hallaei')
        config_files = [
            path for path in (REPO_ROOT / 'configs').rglob('*')
            if path.suffix.lower() in ('.json', '.yaml', '.yml')
        ]
        for path in list(SRC_ROOT.rglob('*.py')) + config_files:
            if path.name in ATTRIBUTION_FILES:
                continue
            text = path.read_text(encoding='utf-8', errors='ignore')
            if pattern.search(text):
                hits.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(hits, [])

    def test_no_data_or_checkpoint_files_are_committed(self):
        suspicious = []
        for path in REPO_ROOT.rglob('*'):
            if '.git' in path.parts:
                continue
            if path.suffix in ('.sav', '.pt', '.pth', '.ckpt'):
                suspicious.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(suspicious, [])


class ReleaseSurfaceTest(unittest.TestCase):
    def test_only_six_public_yaml_configs_are_shipped(self):
        configs = sorted((REPO_ROOT / 'configs').glob('*'))
        self.assertEqual(len(configs), 6)
        self.assertTrue(all(path.suffix == '.yaml' for path in configs))

    def test_result_assets_and_celeba_code_are_absent(self):
        self.assertFalse((SRC_ROOT / 'assets').exists())
        hits = []
        for path in SRC_ROOT.rglob('*.py'):
            if re.search(r'celeba', path.read_text(encoding='utf-8'), re.IGNORECASE):
                hits.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(hits, [])

    def test_release_manifest_covers_public_docs_configs_and_lineage(self):
        manifest = (REPO_ROOT / 'MANIFEST.in').read_text(encoding='utf-8')
        pyproject = (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
        for required in (
            'CHANGELOG.md', 'CITATION.cff', 'LICENSE', 'NOTICE', 'README.md',
            'UPSTREAM.md', 'configs', 'docs', 'examples',
        ):
            self.assertIn(required, manifest)
        self.assertIn('[tool.setuptools.data-files]', pyproject)
        self.assertIn('share/dear-highres/configs', pyproject)
        self.assertIn('share/dear-highres/docs', pyproject)


if __name__ == '__main__':
    unittest.main()
