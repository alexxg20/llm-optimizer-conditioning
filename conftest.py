"""pytest at the repository's root: the pretraining tests need PyTorch, the analysis tests do not."""
import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("torch") else ["pretraining/tests/*.py"]


def pytest_report_header(config):
    if collect_ignore_glob:
        return "pretraining/tests not collected: PyTorch is not installed (see pretraining/README.md, Setup)"
