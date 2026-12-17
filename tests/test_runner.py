import subprocess
import unittest
from pathlib import Path
from unittest.mock import call, patch

import runner


class EnsureDependenciesTests(unittest.TestCase):
    @patch("runner.subprocess.run")
    @patch("runner.importlib.util.find_spec")
    def test_installs_only_missing_packages_one_at_a_time(
        self, find_spec, run
    ):
        find_spec.side_effect = [
            None,
            None,
            object(),
            object(),
            object(),
        ]
        run.return_value = subprocess.CompletedProcess([], 0)

        result = runner.ensure_dependencies()

        self.assertEqual(result, 0)
        self.assertEqual(
            run.call_args_list,
            [
                call(
                    [runner.sys.executable, "-m", "pip", "install", "PyMuPDF"],
                    check=False,
                ),
                call(
                    [
                        runner.sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "opencv-python",
                    ],
                    check=False,
                ),
            ],
        )

    @patch("runner.subprocess.run")
    @patch("runner.importlib.util.find_spec")
    def test_stops_when_a_dependency_install_fails(self, find_spec, run):
        find_spec.side_effect = [None, None, None]
        run.return_value = subprocess.CompletedProcess([], 7)

        result = runner.ensure_dependencies()

        self.assertEqual(result, 7)
        run.assert_called_once()

    @patch("runner.subprocess.run", side_effect=OSError("pip unavailable"))
    @patch("runner.importlib.util.find_spec", return_value=None)
    def test_reports_when_pip_cannot_be_started(self, find_spec, run):
        result = runner.ensure_dependencies()

        self.assertEqual(result, 1)
        run.assert_called_once()

    @patch("runner.subprocess.run")
    @patch("runner.importlib.util.find_spec")
    def test_skips_installation_when_all_dependencies_are_available(
        self, find_spec, run
    ):
        find_spec.return_value = object()

        result = runner.ensure_dependencies()

        self.assertEqual(result, 0)
        run.assert_not_called()


class RunnerMainTests(unittest.TestCase):
    @patch("runner.subprocess.call", return_value=0)
    @patch("runner.ensure_dependencies", return_value=0)
    def test_starts_application_after_dependencies_are_ready(
        self, ensure_dependencies, call_application
    ):
        project_dir = Path(runner.__file__).resolve().parent

        result = runner.main()

        self.assertEqual(result, 0)
        ensure_dependencies.assert_called_once_with()
        call_application.assert_called_once_with(
            [runner.sys.executable, str(project_dir / "pdf_editor.py")],
            cwd=str(project_dir),
        )

    @patch("runner.subprocess.call")
    @patch("runner.ensure_dependencies", return_value=4)
    def test_does_not_start_application_when_setup_fails(
        self, ensure_dependencies, call_application
    ):
        result = runner.main()

        self.assertEqual(result, 4)
        call_application.assert_not_called()


if __name__ == "__main__":
    unittest.main()
