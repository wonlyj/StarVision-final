"""Check the cutover boundaries without running systemd or loading any GPU."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('freeze_formal', Path(__file__).with_name('freeze_formal.py'))
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class CutoverTests(unittest.TestCase):
    def test_package_only_change_preserves_actual_launch_options(self):
        original = ['/env/python', '-B', '-m', 'competition_api', 'serve',
                    '--host', '127.0.0.1', '--port', '9001', '--package', '/data/dev',
                    '--config', '/project/configs/competition-api.yaml', '--timeout', '109']
        updated = tool.replace_package(original, '/data/formal')
        self.assertEqual(updated[:10], original[:10])
        self.assertEqual(updated[10], '/data/formal')
        self.assertEqual(updated[11:], original[11:])
        self.assertEqual(original[10], '/data/dev')

    def test_equals_argument_is_preserved(self):
        original = ['/env/python', '-m', 'competition_api', 'serve', '--package=/data/dev']
        self.assertEqual(tool.replace_package(original, '/data/formal')[-1], '--package=/data/formal')

    def test_ambiguous_or_missing_package_must_stop(self):
        for argv in (['python'], ['python', '--package'],
                     ['python', '--package', '/one', '--package=/two']):
            with self.assertRaises(ValueError):
                tool.replace_package(argv, '/formal')

    def test_systemd_preserves_literal_specifiers_and_variables(self):
        self.assertEqual(tool.systemd_word('/models/a %n $USER "q"'),
                         '"/models/a %%n $$USER \\"q\\""')
        with self.assertRaises(ValueError):
            tool.systemd_word('path\nExecStart=other')

    def test_nested_formal_package_and_ambiguity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / 'unpacked'
            (package / 'assets').mkdir(parents=True)
            (package / 'manifest.json').write_text(json.dumps({'dataset_id': tool.DATASET}), encoding='utf-8')
            self.assertEqual(tool.locate_package(str(root)), package.resolve())
            other = root / 'duplicate'
            (other / 'assets').mkdir(parents=True)
            (other / 'manifest.json').write_text(json.dumps({'dataset_id': tool.DATASET}), encoding='utf-8')
            with self.assertRaises(ValueError):
                tool.locate_package(str(root))


if __name__ == '__main__':
    unittest.main()
