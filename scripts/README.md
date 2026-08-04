# Scripts Directory

This directory contains helper scripts for preparing the data.

- `prepare_data.py`: orchestrates data preparation and rebuilds missing assets when needed.
- `download_xbrl.py`: downloads SEC companyfacts JSON
- `download_filings.py`: renders PDFs from the live SEC filing HTML URLs using Playwright
- `build_sqlite.py`: builds `data/financials.db` from the SEC companyfacts JSON and curated segment data
