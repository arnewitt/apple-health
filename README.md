# Apple Health Dashboard

A personal fitness analytics dashboard built with Python and Streamlit, powered by your Apple Health export. Visualizes running, cycling, strength training, and recovery data from iPhone and Apple Watch.

## Features

- **Overview** — workout history, volume trends, and activity breakdown
- **Running** — pace, VDOT fitness score, race time predictions, training load (CTL/ATL/TSB), HR zones, efficiency factor, and injury risk (ACWR)
- **Cycling** — power, distance, and effort trends across indoor and outdoor rides
- **Strength** — session volume and frequency for strength and functional training
- **Recovery** — HRV trends, resting heart rate, sleep, and VO2 max history

## Getting started

**Export your Apple Health data** — on iPhone: Health app → profile photo → *Export All Health Data* → share the zip file.

**Install dependencies and run:**

```bash
uv run streamlit run app.py
```

Then either upload the `export.zip` via the file uploader in the sidebar, or paste the local file path (recommended for large exports > 1 GB).

## Requirements

- Python ≥ 3.13
- [uv](https://github.com/astral-sh/uv) for package management

Dependencies are declared in `pyproject.toml`: Streamlit, Pandas, Plotly, NumPy, statsmodels.

## Architecture

```
app.py                  # Entry point: page config, sidebar, tab routing
health_parser.py        # Apple Health XML/ZIP parser
running_analytics.py    # Sports-science calculations (TRIMP, PMC, VDOT, EF)
recovery_analytics.py   # HRV, sleep, resting HR processing
utils/
  formatters.py         # Shared display helpers
views/
  overview.py
  running.py
  cycling.py
  strength.py
  recovery.py
data/                   # Gitignored — place export files here
```

## Privacy

All data stays local. The `data/` directory and all `*.xml` / `*.zip` files are gitignored and never committed.
