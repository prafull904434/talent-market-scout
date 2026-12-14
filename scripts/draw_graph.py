"""Print the compiled graph as Mermaid (or save a PNG), straight from LangGraph.

    python scripts/draw_graph.py              # Mermaid source on stdout
    python scripts/draw_graph.py --png docs/graph.png

No API keys are needed: the graph is compiled but never run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from talent_scout.config import Settings  # noqa: E402
from talent_scout.deps import build_deps  # noqa: E402
from talent_scout.graph import build_graph  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the Talent Market Scout graph")
    parser.add_argument("--png", type=Path, help="write a PNG (rendered by mermaid.ink) instead of printing Mermaid")
    args = parser.parse_args(argv)
    graph = build_graph(build_deps(Settings()), checkpointer=InMemorySaver()).get_graph()
    if args.png:
        args.png.write_bytes(graph.draw_mermaid_png())
        print(f"wrote {args.png}")
    else:
        print(graph.draw_mermaid())
    return 0


if __name__ == "__main__":
    sys.exit(main())
