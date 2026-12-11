# Marimo Notebook Guidelines

These rules apply to analytical report notebooks in this repository.

## Structure and Prose

- Write in a terse, natural, report-like tone as part of the team ("We can see...", "The data shows...").
- Keep explanations short and concrete. Avoid filler, padding, and overly long paragraphs.
- Use Markdown heading levels (`#`, `##`, `###`) to give notebooks a clear hierarchy.
- Do not number headings. Use `## Overview Timeline` instead of `## 2. Overview Timeline`.
- Avoid typical AI writing patterns: no em dashes, no hyperbole, no contrastive filler ("it is not X, it is Y"), and no conversational crutches ("honestly", "crucially", "notably", "delve").
- Define every table abbreviation, custom term, detector rule, and plotted reference band in plain prose before showing the table or chart.
- State clearly when an inference is derived from the data (for example, an implied rejection limit) rather than given as an explicit column or metadata field.
- Use `hide_code=True` on pure prose Markdown cells so the report reads cleanly.

## Marimo Architecture and Cell Hygiene

- Follow marimo's single-definition rule: never redefine a global variable across cells.
- Prefix cell-local temporaries with a leading underscore (`_df`, `_fig`, `_ax`) so they stay private to that cell and never collide across the DAG.
- Break long or dense logic into small helper cells that define reusable functions.
- Prefer `@app.function` (or cells returning pure functions) with explicit parameters rather than capturing notebook globals. Keep helpers general enough to reuse in other notebooks or modules.
- Separate expensive data loading and scoring from interactive UI and plotting cells so changing a widget only re-runs cheap downstream cells.
- Run `uv run marimo check <notebook.py>` after edits to catch redefinitions, cycles, or syntax issues.

## Plotting and Interactive UI

- Prefer `seaborn` over raw `matplotlib` for static plots whenever seaborn expresses the chart cleanly. Drop down to matplotlib axes methods only for targeted annotations (such as shaded bands, threshold lines, or custom formatting) or when raw matplotlib is clearly simpler.
- Use `plotly` for interactive charts where panning, zooming, or hover inspection is valuable, or where re-rendering a `seaborn` plot through `mo.ui` widgets would feel sluggish.
- Use `mo.ui` controls (`dropdown`, `number`, `date_range`, `checkbox`, `slider`) where exploration adds genuine value, such as adjusting detection thresholds, choosing a date window, or inspecting individual episodes.
- Avoid scattering redundant widgets across every section. Prefer a small control bar per major analysis block and a single shared inspector for drill-down views.
