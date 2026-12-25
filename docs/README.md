# InventoryBench Website

This directory contains the static HTML website for InventoryBench.

## Structure

- `index.html`, `leaderboard.html`, `dataset.html`: hand-written pages
- `assets/css/main.css`, `assets/js/leaderboard.js`: styles and the leaderboard table
- `entries.json`: authors and notes for external submissions
- `build_site.py`: generates `leaderboard_data.json` and the method pages in `specifications/`

## Adding a submission

1. Add the submission folder under `results/`.
2. Add its authors (and a note, if needed) to `entries.json`.
3. Run `pip install markdown && python docs/build_site.py`.

Result folders not listed in `entries.json` are shown as baselines from the paper.

## Preview

Run `python docs/serve.py`, then open http://127.0.0.1:8765/index.html.
