"""Build the vocabulary appendix from the topic list in terms.json."""

import argparse
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent


def render(topics):
    if not topics:
        raise ValueError("Expected at least one topic")
    ids = set()

    def check(entry, *fields):
        key = entry["id"]
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) or key in ids:
            raise ValueError(f"Invalid or duplicate id {key!r}")
        ids.add(key)
        for field in fields:
            if not entry[field].strip():
                raise ValueError(f"Empty {field} for {key}")

    lines = [
        "# Vocabulary appendix",
        "",
        "[Project](../README.md) · [Study dialogue](../conversations/README.md) · [Source data](terms.json)",
        "",
        "Choose a topic or use the alphabetical index. Each topic links back to the lesson where the terms appear.",
        "",
    ]
    index = []
    sections = []
    for topic in topics:
        check(topic, "title", "lesson")
        if not topic["terms"]:
            raise ValueError(f"Empty topic {topic['id']}")
        lines.append(f"- [{topic['title']}](#{topic['id']})")
        sections.extend([
            f'<a id="{topic["id"]}"></a>', "", f"## {topic['title']}", "",
            f"[Review the lesson](../{topic['lesson']})", "",
        ])
        for item in topic["terms"]:
            check(item, "term", "definition", "example")
            term = item["term"]
            index.append((term.casefold(), f"[{term}](#{item['id']})"))
            sections.extend([
                f'<a id="{item["id"]}"></a>', "", f"### {term}", "",
                item["definition"], "", f"**Example** — {item['example']}", "",
            ])

    lines.extend(["", "## Alphabetical index", ""])
    lines.extend(f"- {link}" for _, link in sorted(index))
    lines.extend(["", *sections, "## Maintaining the appendix", "",
                  "Edit [terms.json](terms.json) and keep existing IDs stable. Lesson paths are relative to the project root. "
                  "Run `python vocabulary/build.py` from the root to refresh this page. "
                  "Run `python vocabulary/build.py --check` to check it.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the page is out of date")
    args = parser.parse_args()
    topics = json.loads((HERE / "terms.json").read_text(encoding="utf-8"))
    page = render(topics)
    output = HERE / "README.md"
    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != page:
            raise SystemExit("Run python vocabulary/build.py to update vocabulary/README.md")
    else:
        output.write_bytes(page.encode("utf-8"))
    print(f"{sum(len(topic['terms']) for topic in topics)} terms across {len(topics)} topics")


if __name__ == "__main__":
    main()
