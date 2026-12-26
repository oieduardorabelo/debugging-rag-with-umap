"""Keep the saved walkthrough readable in static notebook viewers."""

import json
import unittest
from pathlib import Path


class NotebookTests(unittest.TestCase):
    def test_examples_have_portable_outputs(self):
        path = Path(__file__).resolve().parents[1] / "rag_comparison.ipynb"
        notebook = json.loads(path.read_text())
        examples = set()
        for cell in notebook["cells"]:
            outputs = cell.get("outputs", [])
            for output in outputs:
                self.assertNotIn(
                    "application/vnd.jupyter.widget-view+json", output.get("data", {})
                )
            source = "".join(cell["source"])
            for name in ("try_budget", "try_search", "split_example"):
                if f"def {name}(" in source:
                    examples.add(name)
                    self.assertTrue(
                        any(
                            output.get("name") == "stdout"
                            or "text/plain" in output.get("data", {})
                            for output in outputs
                        ),
                        name,
                    )
        self.assertEqual(examples, {"try_budget", "try_search", "split_example"})
