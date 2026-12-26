"""Keep the saved walkthrough readable in static notebook viewers."""

import base64
import json
import unittest
from pathlib import Path


class NotebookTests(unittest.TestCase):
    def test_umap_walkthrough_has_inline_images(self):
        path = Path(__file__).resolve().parents[1] / "rag_comparison.ipynb"
        cells = {cell["id"]: cell for cell in json.loads(path.read_text())["cells"]}
        for name in ("semantic-overview", "rerank-zoom", "two-facts-zoom"):
            with self.subTest(name=name):
                image = cells[name]["outputs"][0]["data"]["image/png"]
                self.assertTrue(base64.b64decode(image).startswith(b"\x89PNG\r\n\x1a\n"))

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
