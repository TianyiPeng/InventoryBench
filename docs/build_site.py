"""
Build the leaderboard data and method pages from results/*/scores.json.

To list a submission: add its folder under results/, add its authors to
docs/entries.json, then run

    pip install markdown
    python docs/build_site.py

Folders not listed in entries.json are treated as baselines from the paper.
"""
import html
import json
import re
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
RESULTS = DOCS.parent / "results"
CELLS = [
    ("real_trajectory/lead_time_0", "Real demand, lead time 0"),
    ("real_trajectory/lead_time_4", "Real demand, lead time 4"),
    ("real_trajectory/lead_time_stochastic", "Real demand, stochastic lead time"),
    ("synthetic_trajectory/lead_time_0", "Synthetic demand, lead time 0"),
    ("synthetic_trajectory/lead_time_4", "Synthetic demand, lead time 4"),
    ("synthetic_trajectory/lead_time_stochastic", "Synthetic demand, stochastic lead time"),
]
UNSAFE = re.compile(r"<\s*/?\s*[a-z!]|javascript:|data:text", re.I)

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{name} · InventoryBench</title>
  <link rel="stylesheet" href="../assets/css/main.css">
</head>
<body>
  <header class="site-header">
    <div class="wrapper header-inner">
      <a class="site-title" href="../index.html">InventoryBench</a>
      <nav class="site-nav">
        <a href="../leaderboard.html">Leaderboard</a>
        <a href="../dataset.html">Dataset</a>
        <a href="https://arxiv.org/abs/2602.12631">Paper</a>
        <a href="https://github.com/TianyiPeng/InventoryBench">GitHub</a>
      </nav>
    </div>
  </header>
  <main class="wrapper">
    <h1>{name}</h1>
    <p class="byline">{authors} <span class="tag{tag_class}">{tag}</span></p>
{note}    <p>{intro}</p>
    <table class="stats">
      <thead><tr><th scope="col">Instances</th><th scope="col">Normalized reward</th></tr></thead>
      <tbody>
        <tr><td><strong>All 1,320</strong></td><td><strong>{score:.4f}</strong></td></tr>
{rows}
      </tbody>
    </table>
    <div class="prose">
{body}
    </div>
    <p><a href="../leaderboard.html">Back to leaderboard</a></p>
  </main>
</body>
</html>
"""


def page_name(folder):
    return re.sub(r"[()]", "", folder.replace(" ", "_")).replace("→", "to") + ".html"


def render_readme(folder):
    text = (RESULTS / folder / "README.md").read_text(encoding="utf-8")
    # Submissions are third-party text: refuse raw HTML outside code.
    prose = re.sub(r"```.*?```|`[^`]*`", "", text, flags=re.S)
    if UNSAFE.search(re.sub(r"<https?://[^>]*>", "", prose)):
        raise ValueError(f"{folder}/README.md contains raw HTML; review it by hand")
    text = re.sub(r"\A\s*# .*\n", "", text)
    out = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return re.sub(r"<(/?)h1>", r"<\1h2>", out)


def main():
    meta = json.loads((DOCS / "entries.json").read_text(encoding="utf-8"))
    rows = []
    for path in sorted(RESULTS.glob("*/scores.json")):
        folder = path.parent.name
        scores = json.loads(path.read_text(encoding="utf-8"))
        if scores["total_instances"] != 1320:
            raise ValueError(f"{folder}: expected 1,320 instances")
        info = meta["submissions"].get(folder)
        row = {
            "name": folder,
            "kind": "submission" if info else "baseline",
            "authors": info["authors"] if info else meta["baseline_authors"],
            "page": "specifications/" + page_name(folder),
            "mean_ratio": round(scores["overall_score"], 4),
            "breakdowns": {
                key.replace("/", "_"): {"mean": round(scores["batches"][key]["score"], 4)}
                for key, _ in CELLS
            },
        }
        if info and info.get("note"):
            row["note"] = info["note"]
        rows.append(row)

    missing = set(meta["submissions"]) - {r["name"] for r in rows}
    if missing:
        raise ValueError(f"entries.json lists folders without scores: {missing}")

    rows.sort(key=lambda r: -r["mean_ratio"])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        base = row["kind"] == "baseline"
        note = f'    <p class="callout">{html.escape(row["note"])}</p>\n' if row.get("note") else ""
        (DOCS / row["page"]).write_text(PAGE.format(
            name=html.escape(row["name"]),
            authors=html.escape(row["authors"]),
            tag="Paper baseline" if base else "Submission",
            tag_class=" is-base" if base else "",
            note=note,
            intro=(
                "A baseline reported in the InventoryBench paper." if base else
                "Submitted order decisions, re-scored by the maintainers with "
                "<code>eval/evaluate_results.py</code>. The description below is the authors' own."
            ),
            score=row["mean_ratio"],
            rows="\n".join(
                f'        <tr><td>{label}</td><td>{row["breakdowns"][key.replace("/", "_")]["mean"]:.4f}</td></tr>'
                for key, label in CELLS
            ),
            body=render_readme(row["name"]),
        ), encoding="utf-8")

    (DOCS / "leaderboard_data.json").write_text(
        json.dumps({"methods": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} entries")


if __name__ == "__main__":
    main()
