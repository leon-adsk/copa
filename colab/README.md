# Google Colab notebooks

| Notebook | What it shows |
|---|---|
| [m7_real_data_explorer.ipynb](m7_real_data_explorer.ipynb) | The **real** zenon exports of machine M7 from `main`: what the three exports contain, six days at a glance, one batch up close, machine states, fill weight and defects, a drift check, warning signs before stops, the anomalies COPA-DATA mentioned (until 4 Nov ~10:50), how the exports relate, and on-change archiving replayed on the real signals (RQ3) |

The notebook uses only the real data in `data/processed/`, built by `src/m7_real_data.py`. Nothing in it is simulated or made up.

## Opening it in Colab

In Colab, go to **File → Open notebook → GitHub**. Tick **Include private repos**, pick `leon-adsk/copa` and branch `JBT_COPADATA-1st-Draft`, then pick the notebook. To save your changes back, use **File → Save a copy in GitHub**.

## Getting the data into Colab

The repo is private, so the notebook can't simply download the data. The first code cell tries these, in order:

1. **GitHub token (convenient for repeated use):** create a GitHub personal access token that can read `leon-adsk/copa`. In Colab, click the key icon in the left sidebar, add it as secret `GITHUB_TOKEN` and switch on "Notebook access". The notebook then clones the branch, without the large LFS files.
2. **Upload (no setup):** without a token you get a file picker. Upload the 5 files from `data/processed/`.

Run locally from a repo checkout, it reads `../data/processed/` directly.

## Notes

- Clear the outputs before committing (**Edit → Clear all outputs**). This keeps the diffs small.
- The export contains no units. The notebook only claims units it can derive from the data.
