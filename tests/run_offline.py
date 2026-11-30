"""Run the offline suite with no service access and no logs in the checkout."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


def main():
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory.parent))
    suite = unittest.TestSuite()
    # Live LLM/search tests are explicitly separate from local regression tests.
    for filename in sorted(directory.glob('test_*.py')):
        if filename.name in {'test_llm_integration.py', 'test_search.py'}:
            continue
        spec = importlib.util.spec_from_file_location(filename.stem, filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[filename.stem] = module
        spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    original_cwd = Path.cwd()
    try:
        with tempfile.TemporaryDirectory(prefix='rec-offline-') as workdir:
            os.chdir(workdir)
            with patch('socket.socket.connect', side_effect=AssertionError('Network disabled in offline tests')):
                result = unittest.TextTestRunner(verbosity=1).run(suite)
    finally:
        os.chdir(original_cwd)
    return 0 if result.wasSuccessful() and result.testsRun else 1


if __name__ == '__main__':
    raise SystemExit(main())
