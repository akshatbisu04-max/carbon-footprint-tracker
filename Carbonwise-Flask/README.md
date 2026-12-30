# Carbonwise — AI Carbon Footprint Tracker

Flask + SQLite application for estimating monthly CO2e from transport, electricity, LPG, food preference and household mixed waste. Includes account-based records, K-Means activity grouping, personal historical baseline and simple spike flag, charts, and AI/local sustainability recommendations.

## Run on Windows
1. Extract this folder to a normal local folder (not inside a ZIP).
2. Open PowerShell in the folder containing `app.py`.
3. Create and activate an environment (recommended):
   ```powershell
   py -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
4. Install packages: `python -m pip install -r requirements.txt`
5. Optional: copy `.env.example` to `.env` and add your Gemini API key. The app works without a key using local recommendations.
6. Start: `python app.py`
7. Visit `http://127.0.0.1:5000/register`, create an account, then log in.

The SQLite database is created automatically at `database/carbon_tracker.db`. Do not delete it if you need to preserve saved accounts and records. Existing database tables are migrated to add the new food and waste emission columns.

## Features
- Registration/login with password hashing and user-scoped records.
- Monthly CO2e estimate from five activity categories.
- K-Means clustering over travel, electricity, LPG, food category and waste inputs.
- Per-user calculation history and line chart.
- Personal baseline = average of previous records, excluding latest; spike flag = latest > baseline by 20%.
- Gemini recommendations when configured, local fallback otherwise.

## Important limitations
Emission factors are simplified, illustrative assumptions, not certified measurements. Read `METHODOLOGY.md` and validate factors with your project supervisor before making scientific claims. K-Means cluster IDs are arbitrary groups, not grades. Baseline/spike logic is a simple project indicator.
