from datetime import date
from pathlib import Path
import textwrap

import joblib
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import streamlit as st
from database import (
    init_database,
    save_monthly_record as database_save_monthly_record,
    load_history as database_load_history,
    get_month_record,
    delete_month_record
from auth import (
    init_auth_database,
    register_user,
    login_user
)
)
import streamlit.components.v1 as components

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
FACTORS_PATH = DATA_DIR / "emission_factors.csv"
MODEL_PATH = BASE_DIR / "emissions_model.pkl"
HISTORY_PATH = DATA_DIR / "monthly_history.csv"

# Food & fuel conversion assumptions
MILK_KG_PER_LITRE = 1.03
PRIVATE_FUEL_FACTORS = {
    "Petrol": 2.31,    # kg CO2 per litre
    "Diesel": 2.68,    # kg CO2 per litre
    "CNG": 2.75,       # kg CO2 per kg
}
PRIVATE_GRID_FACTOR = 0.716  # Illustrative kg CO2e/kWh

# Initialize authentication database
init_auth_database()

# Session state
if "current_user" not in st.session_state:
    st.session_state.current_user = None

# Login / Signup screen
if st.session_state.current_user is None:

    st.title("🌱 Carbon Footprint Tracker")
    st.subheader("Welcome! Login or create your account.")

    login_tab, signup_tab = st.tabs(["Login", "Sign Up"])

    with login_tab:
        st.subheader("Login to your account")

        login_email = st.text_input(
            "Email",
            key="login_email"
        )

        login_password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", key="login_button"):
            user = login_user(login_email, login_password)

            if user:
                st.session_state.current_user = user
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid email or password.")

    with signup_tab:
        st.subheader("Create a new account")

        signup_username = st.text_input(
            "Full Name",
            key="signup_username"
        )

        signup_email = st.text_input(
            "Email",
            key="signup_email"
        )

        signup_password = st.text_input(
            "Password (minimum 8 characters)",
            type="password",
            key="signup_password"
        )

        if st.button("Create Account", key="signup_button"):
            success, message = register_user(
                signup_username,
                signup_email,
                signup_password
            )

            if success:
                st.success(message + " Please login.")
            else:
                st.error(message)

    st.stop()


# Initialize main application database after login
# Initialize main application database after login
user_id = st.session_state.current_user["id"]
init_database(user_id)

# Show logged-in user in sidebar
st.sidebar.success(
    f"Welcome, {st.session_state.current_user['username']}!"
)

if st.sidebar.button("Logout"):
    st.session_state.current_user = None
    st.rerun()

# Existing dashboard code continues below this line



# ==========================================
# MODERN UI / UX STYLING
# ==========================================
def get_theme_css(dark: bool) -> str:
# ==========================================
# RESEARCH MODULE 1: METHODOLOGY
# ==========================================

RESEARCH_METHODOLOGY = {
    "Project": "AI Carbon Footprint Tracker",

    "Objective": (
        "To estimate monthly carbon emissions from "
        "household electricity, transportation and food."
    ),

    "Measurement Unit": "kg CO2e per month",

    "Included Activities": [
        "Household electricity consumption",
        "Public bus transportation",
        "Suburban railway transportation",
        "Non-suburban railway transportation",
        "Petrol vehicle consumption",
        "Diesel vehicle consumption",
        "CNG vehicle consumption",
        "Electric vehicle consumption",
        "Rice consumption",
        "Milk consumption",
        "Peas consumption",
        "Poultry consumption",
        "Beef consumption"
    ],

    "Excluded Activities": [
        "Clothing and shopping",
        "International and domestic flights",
        "Construction and infrastructure",
        "Product manufacturing",
        "Waste disposal",
        "Water consumption"
    ],

    "Calculation Method": (
        "Activity Data multiplied by Emission Factor"
    ),

    "Reporting Period": "Monthly",

    "Limitations": [
        "Results depend on user-reported activity data.",
        "Emission factors may vary by geographical region.",
        "Some food factors use global averages.",
        "Machine learning predictions are experimental."
    ]
}
    if dark:
        app_bg = "#0b1510"
        header_bg = "#0b1510"
        sidebar_bg = "#102118"
        card_bg = "#13261c"
        card_border = "#244734"
        text_color = "#e6f2ea"
        placeholder_color = "#b7ccbe"
        muted_color = "#9fb8a8"
        heading_primary = "#86efac"
        heading_secondary = "#4ade80"
        input_bg = "#183023"
        input_border = "#234232"
        stepper_bg = "#102218"
        selector_bg = "#24362c"
        selector_border = "#3b5747"
        code_bg = "#1c3326"
        track_bg = "#1e3829"
        btn_bg = "#16a34a"
        btn_hover = "#15803d"
        btn_text = "#ffffff"
        toolbar_color = "#e6f2ea"
        divider_color = "#244734"
    else:
        app_bg = "#f4f8f5"
        header_bg = "#f4f8f5"
        sidebar_bg = "#e8f3eb"
        card_bg = "#ffffff"
        card_border = "#dce9df"
        text_color = "#0f172a"
        placeholder_color = "#64748b"
        muted_color = "#475569"
        heading_primary = "#14532d"
        heading_secondary = "#166534"
        input_bg = "#ffffff"
        input_border = "#cbd5e1"
        stepper_bg = "#f1f5f9"
        selector_bg = "#edf3ee"
        selector_border = "#cbd5e1"
        code_bg = "#e2e8f0"
        track_bg = "#dce9df"
        btn_bg = "#15803d"
        btn_hover = "#166534"
        btn_text = "#ffffff"
        toolbar_color = "#0f172a"
        divider_color = "#dce9df"

    return f"""
    <style>
    .stApp {{
        background-color: {app_bg};
    }}

    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {{
        background-color: {header_bg} !important;
        color: {text_color} !important;
    }}

    .block-container {{
        max-width: 1350px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}

    h1 {{
        color: {heading_primary} !important;
        font-weight: 800;
    }}

    h2, h3 {{
        color: {heading_secondary} !important;
        font-weight: 700;
    }}

    [data-testid="stMetric"] {{
        background: {card_bg};
        border: 1px solid {card_border};
        padding: 20px;
        border-radius: 16px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.08);
    }}

    [data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
    }}

    hr {{
        border-color: {divider_color};
    }}

    .stApp,
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp div,
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {{
        color: {text_color};
    }}

    .stCaption,
    [data-testid="stCaptionContainer"] {{
        color: {muted_color} !important;
    }}

    .hero-banner,
    .hero-banner h1,
    .hero-banner p {{
        color: #ffffff !important;
    }}

    .stButton > button,
    .stDownloadButton > button {{
        background-color: {btn_bg} !important;
        color: {btn_text} !important;
        border-radius: 10px;
        border: none;
        padding: 10px 20px;
        font-weight: 600;
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        background-color: {btn_hover} !important;
        color: {btn_text} !important;
    }}

    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="baseButton-primary"],
    [data-testid="baseButton-primary"] * {{
        color: {btn_text} !important;
        fill: {btn_text} !important;
    }}

    .stNumberInput input,
    .stTextInput input {{
        border-radius: 9px;
        background-color: {input_bg} !important;
        color: {text_color} !important;
        border-color: {input_border} !important;
    }}

    .stTextInput input::placeholder,
    .stNumberInput input::placeholder {{
        color: {placeholder_color} !important;
        -webkit-text-fill-color: {placeholder_color} !important;
        opacity: 1 !important;
    }}

    .stTextInput input::-webkit-input-placeholder,
    .stNumberInput input::-webkit-input-placeholder {{
        color: {placeholder_color} !important;
        -webkit-text-fill-color: {placeholder_color} !important;
        opacity: 1 !important;
    }}

    [data-testid="stDateInput"] input,
    [data-testid="stDateInput"] div[data-baseweb="input"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] * {{
        background-color: {selector_bg} !important;
        color: {text_color} !important;
        -webkit-text-fill-color: {text_color} !important;
        border-color: {selector_border} !important;
    }}

    div[data-testid="stSelectbox"] svg {{
        color: {text_color} !important;
        fill: {text_color} !important;
    }}

    div[data-baseweb="popover"] div,
    div[data-testid="stSelectbox"] ul[role="listbox"] li,
    div[data-testid="stSelectbox"] ul[role="listbox"] li * {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        -webkit-text-fill-color: {text_color} !important;
    }}

    [data-testid="stProgress"] > div > div {{
        background-color: {track_bg} !important;
    }}

    [data-testid="stNumberInput"] button {{
        background-color: {stepper_bg} !important;
        color: {text_color} !important;
        border-color: {input_border} !important;
    }}

    [data-testid="stProgress"] [role="progressbar"],
    [data-testid="stProgress"] [role="progressbar"] > div {{
        background-color: {track_bg} !important;
    }}

    code {{
        background-color: {code_bg} !important;
        color: {text_color} !important;
        border: 1px solid {card_border};
        border-radius: 6px;
        padding: 2px 6px;
    }}

    [data-testid="stElementToolbar"] button,
    [data-testid="stElementToolbar"] a,
    [data-testid="stElementToolbar"] span,
    [data-testid="stElementToolbar"] svg {{
        color: {toolbar_color} !important;
    }}

    [data-testid="stElementToolbar"] svg [fill="none"] {{
        fill: none !important;
    }}

    [data-testid="stElementToolbar"] svg [stroke] {{
        stroke: {toolbar_color} !important;
    }}

    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] > div {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 12px;
    }}
    </style>
    """


if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

st.markdown(get_theme_css(st.session_state.dark_mode), unsafe_allow_html=True)
# ==========================================
# RESEARCH MODULE 5: LIMITATIONS
# ==========================================

PROJECT_LIMITATIONS = [
    {
        "title": "Regional Emission Variation",
        "description": (
            "Electricity emission factors may use national averages "
            "and may not represent the exact local electricity mix."
        )
    },
    {
        "title": "Food Emission Estimates",
        "description": (
            "Food emission factors may use global averages "
            "and may not represent Indian agricultural conditions."
        )
    },
    {
        "title": "Self-Reported Activity Data",
        "description": (
            "Users may enter incorrect electricity consumption, "
            "travel distance or food quantities."
        )
    },
    {
        "title": "Static Emission Factors",
        "description": (
            "Emission factors may become outdated when new "
            "scientific data or government reports are published."
        )
    },
    {
        "title": "Experimental ML Predictions",
        "description": (
            "Machine learning predictions depend on the quality "
            "and quantity of historical monthly records."
        )
    },
    {
        "title": "Incomplete Activity Coverage",
        "description": (
            "Flights, shopping, clothing, waste and indirect "
            "manufacturing emissions are currently excluded."
        )
    }
]


# ==========================================
# SESSION STATE DEFAULTS (persists across pages)
# ==========================================
DEFAULT_STATE = {
    "electricity_kwh": 0.0,
    "transport_scope": "Both",
    "travel_mode": "City bus (intracity)",
    "travel_km": 0.0,
    "private_vehicle_name": "",
    "private_vehicle_type": "Car",
    "private_energy_source": "Fossil Fuel",
    "private_fuel_type": "Petrol",
    "private_km": 0.0,
    "private_efficiency": 15.0,
    "use_ml_for_private": False,
    "rice_kg": 0.0,
    "milk_litres": 0.0,
    "peas_kg": 0.0,
    "poultry_kg": 0.0,
    "beef_kg": 0.0,
}


if "nav_page" not in st.session_state:
    st.session_state.nav_page = "🏠 Overview"

for key, default_val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


# ==========================================
# DATA & MODEL LOADERS
# ==========================================
def load_factors():
        # Research validation
    if frame["activity"].duplicated().any():
        st.error("Duplicate activities found in emission factor CSV.")
        st.stop()

    if (frame["factor_value"] < 0).any():
        st.error("Negative emission factors are not allowed.")
        st.stop()

    for column in [
        "factor_unit",
        "gas_metric",
        "geography",
        "factor_year",
        "source_name",
        "source_url"
    ]:
        if frame[column].isna().any():
            st.error(f"Missing research information in {column}.")
            st.stop()

    if (frame["source_url"].astype(str).str.strip() == "").any():
        st.error("Some emission factors have no source URL.")
        st.stop()
    """Load emission factors and stop with a clear message if the file is invalid."""
    if not FACTORS_PATH.exists():
        st.error(f"Emission factor file not found: {FACTORS_PATH}")
        st.stop()

    frame = pd.read_csv(FACTORS_PATH)

    required_columns = {
        "activity",
        "factor_value",
        "factor_unit",
        "gas_metric",
        "geography",
        "factor_year",
        "source_name",
        "source_url",
        "notes",
    }

    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        st.error(
            "The emission factor CSV is missing these columns: "
            + ", ".join(sorted(missing_columns))
        )
        st.stop()

    frame["factor_value"] = pd.to_numeric(frame["factor_value"], errors="coerce")
    if frame["factor_value"].isna().any():
        st.error("One or more emission factor values are not numeric.")
        st.stop()

    return frame


@st.cache_resource
def load_optional_ml_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def load_history():
    return database_load_history(user_id)

def apply_chart_theme(fig):
    template = "plotly_dark" if st.session_state.get("dark_mode", False) else "plotly_white"
    fig.update_layout(
        template=template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_csv_table(df: pd.DataFrame, key: str = "csv_table"):
    """Render CSV tables with Streamlit's compact icon-only hover toolbar."""
    dark = bool(st.session_state.get("dark_mode", False))

    if dark:
        table_bg = "#13261c"
        header_bg = "#183023"
        header_color = "#cfe3d6"
        cell_color = "#e6f2ea"
        border_color = "#244734"
        row_border = "#1b3326"
        hover_bg = "#1a3326"
        icon_color = "#cbd5e1"
        icon_hover_bg = "rgba(255, 255, 255, 0.08)"
        menu_bg = "#102118"
        search_bg = "#183023"
        active_color = "#4ade80"
        scroll_track = "#0f1e16"
        scroll_thumb = "#2d5740"
    else:
        table_bg = "#ffffff"
        header_bg = "#f8fafc"
        header_color = "#334155"
        cell_color = "#0f172a"
        border_color = "#cbd5e1"
        row_border = "#e2e8f0"
        hover_bg = "#f1f5f9"
        icon_color = "#475569"
        icon_hover_bg = "rgba(15, 23, 42, 0.06)"
        menu_bg = "#ffffff"
        search_bg = "#f8fafc"
        active_color = "#15803d"
        scroll_track = "#f1f5f9"
        scroll_thumb = "#94a3b8"

    table_html = df.to_html(index=False, classes="eco-csv-table", escape=True)
    csv_text = df.to_csv(index=False)

    style_html = textwrap.dedent(f"""
<style>
.eco-table-host {{
    position: relative;
    margin-bottom: 0.5rem;
}}
.eco-table-toolbar {{
    position: absolute;
    top: -30px;
    right: 4px;
    z-index: 20;
    display: flex;
    align-items: center;
    gap: 2px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.12s ease;
}}
.eco-table-host:hover .eco-table-toolbar,
.eco-table-toolbar.is-open {{
    opacity: 1;
    pointer-events: auto;
}}
.eco-icon-btn {{
    width: 26px;
    height: 26px;
    padding: 0;
    border: none;
    border-radius: 6px;
    background: transparent;
    color: {icon_color};
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
}}
.eco-icon-btn:hover {{
    background: {icon_hover_bg};
    color: {cell_color};
}}
.eco-icon-btn.is-active {{
    color: {active_color};
    background: {icon_hover_bg};
}}
.eco-icon-btn svg {{
    width: 15px;
    height: 15px;
    stroke: currentColor;
    fill: none;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
}}
.eco-toolbar-search {{
    display: none;
    width: 150px;
    height: 24px;
    margin-right: 4px;
    padding: 0 8px;
    border-radius: 6px;
    border: 1px solid {border_color};
    background: {search_bg};
    color: {cell_color};
    font-size: 12px;
    outline: none;
}}
.eco-toolbar-search.is-open {{
    display: inline-block;
}}
.eco-col-popover {{
    position: absolute;
    top: 4px;
    right: 4px;
    z-index: 30;
    min-width: 190px;
    max-height: 240px;
    overflow-y: auto;
    padding: 8px 10px;
    border-radius: 8px;
    background: {menu_bg};
    border: 1px solid {border_color};
    box-shadow: 0 8px 20px rgba(0,0,0,0.22);
    display: none;
}}
.eco-col-popover.is-open {{
    display: block;
}}
.eco-col-popover label {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    color: {cell_color};
    padding: 4px 2px;
    cursor: pointer;
}}
.eco-csv-wrap {{
    max-height: 420px;
    overflow: auto;
    border: 1px solid {border_color};
    border-radius: 6px;
    background: {table_bg};
    scrollbar-color: {scroll_thumb} {scroll_track};
}}
.eco-table-host:fullscreen,
.eco-table-host:-webkit-full-screen {{
    padding: 36px 20px 20px;
    background: {table_bg};
}}
.eco-table-host:fullscreen .eco-table-toolbar,
.eco-table-host:-webkit-full-screen .eco-table-toolbar {{
    top: 8px;
    right: 24px;
    opacity: 1;
    pointer-events: auto;
}}
.eco-table-host:fullscreen .eco-csv-wrap,
.eco-table-host:-webkit-full-screen .eco-csv-wrap {{
    max-height: calc(100vh - 64px);
}}
.eco-csv-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    background: {table_bg};
    color: {cell_color};
    font-size: 13px;
    line-height: 1.35;
}}
.eco-csv-table th {{
    position: sticky;
    top: 0;
    z-index: 1;
    background: {header_bg};
    color: {header_color};
    font-weight: 500;
    text-align: left;
    padding: 8px 12px;
    border-bottom: 1px solid {border_color};
    border-right: 1px solid {row_border};
    white-space: nowrap;
}}
.eco-csv-table td {{
    padding: 7px 12px;
    border-bottom: 1px solid {row_border};
    border-right: 1px solid {row_border};
    color: {cell_color};
    white-space: nowrap;
}}
.eco-csv-table th:last-child,
.eco-csv-table td:last-child {{
    border-right: none;
}}
.eco-csv-table tbody tr:last-child td {{
    border-bottom: none;
}}
.eco-csv-table tbody tr:hover td {{
    background: {hover_bg};
}}
</style>
""").strip()

    st.markdown(style_html, unsafe_allow_html=True)

    host_id = f"eco-host-{key}"
    eye_svg = '<svg viewBox="0 0 24 24"><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>'
    dl_svg = '<svg viewBox="0 0 24 24"><path d="M12 3v12m0 0-4-4m4 4 4-4M4 20h16"/></svg>'
    search_svg = '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.35-4.35"/></svg>'
    expand_svg = '<svg viewBox="0 0 24 24"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>'

    st.markdown(
        f"""
        <div id="{host_id}" class="eco-table-host">
            <div class="eco-table-toolbar" data-toolbar>
                <input class="eco-toolbar-search" type="text" placeholder="Search..." data-search />
                <button type="button" class="eco-icon-btn" title="Columns" aria-label="Columns" data-cols-btn>{eye_svg}</button>
                <button type="button" class="eco-icon-btn" title="Download CSV" aria-label="Download CSV" data-csv-btn>{dl_svg}</button>
                <button type="button" class="eco-icon-btn" title="Search" aria-label="Search" data-search-btn>{search_svg}</button>
                <button type="button" class="eco-icon-btn" title="Fullscreen" aria-label="Fullscreen" data-expand-btn>{expand_svg}</button>
            </div>
            <div class="eco-col-popover" data-popover></div>
            <div class="eco-csv-wrap">{table_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        f"""
        <script>
        (function() {{
            const doc = window.parent.document;
            const host = doc.getElementById("{host_id}");
            if (!host || host.dataset.pillInit === "1") return;
            host.dataset.pillInit = "1";

            const table = host.querySelector("table.eco-csv-table");
            const toolbar = host.querySelector("[data-toolbar]");
            const search = host.querySelector("[data-search]");
            const searchBtn = host.querySelector("[data-search-btn]");
            const colsBtn = host.querySelector("[data-cols-btn]");
            const csvBtn = host.querySelector("[data-csv-btn]");
            const expandBtn = host.querySelector("[data-expand-btn]");
            const popover = host.querySelector("[data-popover]");
            if (!table) return;

            const headers = Array.from(table.querySelectorAll("thead th"));
            popover.innerHTML = "";
            headers.forEach((th, idx) => {{
                const label = doc.createElement("label");
                const cb = doc.createElement("input");
                cb.type = "checkbox";
                cb.checked = true;
                cb.addEventListener("change", () => {{
                    const display = cb.checked ? "" : "none";
                    th.style.display = display;
                    table.querySelectorAll("tbody tr").forEach(tr => {{
                        const td = tr.children[idx];
                        if (td) td.style.display = display;
                    }});
                }});
                label.appendChild(cb);
                label.appendChild(doc.createTextNode(th.textContent.trim()));
                popover.appendChild(label);
            }});

            const syncToolbarState = () => {{
                const open = popover.classList.contains("is-open") || search.classList.contains("is-open") || !!search.value;
                toolbar.classList.toggle("is-open", open);
            }};

            searchBtn.addEventListener("click", (e) => {{
                e.stopPropagation();
                const open = search.classList.toggle("is-open");
                searchBtn.classList.toggle("is-active", open);
                if (open) search.focus();
                syncToolbarState();
            }});

            search.addEventListener("input", () => {{
                const q = search.value.trim().toLowerCase();
                table.querySelectorAll("tbody tr").forEach(tr => {{
                    const match = !q || tr.textContent.toLowerCase().includes(q);
                    tr.style.display = match ? "" : "none";
                }});
            }});

            colsBtn.addEventListener("click", (e) => {{
                e.stopPropagation();
                const open = popover.classList.toggle("is-open");
                colsBtn.classList.toggle("is-active", open);
                syncToolbarState();
            }});

            doc.addEventListener("click", (e) => {{
                if (!popover.contains(e.target) && e.target !== colsBtn && !colsBtn.contains(e.target)) {{
                    popover.classList.remove("is-open");
                    colsBtn.classList.remove("is-active");
                    syncToolbarState();
                }}
            }});

            const csvData = {csv_text!r};
            csvBtn.addEventListener("click", () => {{
                const blob = new Blob([csvData], {{ type: "text/csv;charset=utf-8;" }});
                const url = URL.createObjectURL(blob);
                const a = doc.createElement("a");
                a.href = url;
                a.download = "{key}.csv";
                doc.body.appendChild(a);
                a.click();
                doc.body.removeChild(a);
                URL.revokeObjectURL(url);
            }});

            expandBtn.addEventListener("click", () => {{
                if (!doc.fullscreenElement) {{
                    (host.requestFullscreen || host.webkitRequestFullscreen)?.call(host);
                }} else {{
                    (doc.exitFullscreen || doc.webkitExitFullscreen)?.call(doc);
                }}
            }});
        }})();
        </script>
        """,
        height=0,
    )
def save_monthly_record(record):
    user_id = st.session_state.current_user["id"]
    database_save_monthly_record(user_id, record)
    # Load emission factor registry
factor_table = load_factors()

factor_records = factor_table.set_index("activity").to_dict(orient="index")
factor_records = factor_table.set_index("activity").to_dict(orient="index")
ml_model = load_optional_ml_model()

required_factors = {
    "grid_electricity",
    "intracity_bus",
    "rail_non_suburban",
    "rail_suburban",
    "food_beef",
    "food_milk",
    "food_peas",
    "food_poultry",
    "food_rice",
}

missing_factors = required_factors.difference(factor_records)
if missing_factors:
    st.error(
        "The factor CSV is missing these activities: "
        + ", ".join(sorted(missing_factors))
    )
    st.stop()


def factor_value(activity):
# ==========================================
# RESEARCH MODULE 3: GOLDEN PERSONA TESTING
# ==========================================

def calculate_persona_emissions(p):

    electricity = (
        p["electricity_kwh"] * factor_value("grid_electricity")
    )

    public_transport = (
        p["bus_km"] * factor_value("intracity_bus")
        + p["rail_km"] * factor_value("rail_non_suburban")
    )

    if p["fuel_type"] in PRIVATE_FUEL_FACTORS:

        private_transport = (
            p["private_km"] / p["efficiency"]
        ) * PRIVATE_FUEL_FACTORS[p["fuel_type"]]

    elif p["fuel_type"] == "Electricity":

        private_transport = (
            p["private_km"]
            * p["efficiency"]
            / 100
        ) * PRIVATE_GRID_FACTOR

    else:
        private_transport = 0.0

    food = (
        p["rice_kg"] * factor_value("food_rice")
        + p["milk_litres"] * MILK_KG_PER_LITRE
        * factor_value("food_milk")
        + p["peas_kg"] * factor_value("food_peas")
        + p["poultry_kg"] * factor_value("food_poultry")
        + p["beef_kg"] * factor_value("food_beef")
    )

    total = (
        electricity
        + public_transport
        + private_transport
        + food
    )

    return total


GOLDEN_PERSONAS = [

    {
        "Persona": "P1 - College Student",
        "electricity_kwh": 60,
        "bus_km": 100,
        "rail_km": 0,
        "private_km": 0,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 5,
        "milk_litres": 10,
        "peas_kg": 2,
        "poultry_kg": 0,
        "beef_kg": 0
    },

    {
        "Persona": "P2 - Remote Worker",
        "electricity_kwh": 350,
        "bus_km": 0,
        "rail_km": 0,
        "private_km": 0,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 5,
        "milk_litres": 15,
        "peas_kg": 2,
        "poultry_kg": 2,
        "beef_kg": 0
    },

    {
        "Persona": "P3 - Petrol Car User",
        "electricity_kwh": 100,
        "bus_km": 0,
        "rail_km": 0,
        "private_km": 600,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 5,
        "milk_litres": 10,
        "peas_kg": 1,
        "poultry_kg": 2,
        "beef_kg": 0
    },

    {
        "Persona": "P4 - Zero Activity",
        "electricity_kwh": 0,
        "bus_km": 0,
        "rail_km": 0,
        "private_km": 0,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 0,
        "milk_litres": 0,
        "peas_kg": 0,
        "poultry_kg": 0,
        "beef_kg": 0
    },

    {
        "Persona": "P5 - Railway Commuter",
        "electricity_kwh": 100,
        "bus_km": 0,
        "rail_km": 300,
        "private_km": 0,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 4,
        "milk_litres": 10,
        "peas_kg": 2,
        "poultry_kg": 1,
        "beef_kg": 0
    },

    {
        "Persona": "P6 - Beef Consumer",
        "electricity_kwh": 100,
        "bus_km": 0,
        "rail_km": 0,
        "private_km": 0,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 5,
        "milk_litres": 10,
        "peas_kg": 1,
        "poultry_kg": 1,
        "beef_kg": 10
    },

    {
        "Persona": "P7 - Electric Vehicle User",
        "electricity_kwh": 100,
        "bus_km": 0,
        "rail_km": 0,
        "private_km": 400,
        "efficiency": 15,
        "fuel_type": "Electricity",
        "rice_kg": 5,
        "milk_litres": 10,
        "peas_kg": 2,
        "poultry_kg": 0,
        "beef_kg": 0
    },

    {
        "Persona": "P8 - Extreme Traveller",
        "electricity_kwh": 100,
        "bus_km": 500,
        "rail_km": 0,
        "private_km": 0,
        "efficiency": 15,
        "fuel_type": "Petrol",
        "rice_kg": 5,
        "milk_litres": 10,
        "peas_kg": 1,
        "poultry_kg": 1,
        "beef_kg": 0
    }
]
# Manually calculated expected values go here.
# Fill these after checking the calculation spreadsheet.

GOLDEN_EXPECTED = {
    "P1 - College Student": None,
    "P2 - Remote Worker": None,
    "P3 - Petrol Car User": None,
    "P4 - Zero Activity": None,
    "P5 - Railway Commuter": None,
    "P6 - Beef Consumer": None,
    "P7 - Electric Vehicle User": None,
    "P8 - Extreme Traveller": None
}


def run_golden_tests():

    results = []

    for persona in GOLDEN_PERSONAS:

        name = persona["Persona"]

        actual = calculate_persona_emissions(persona)

        expected = GOLDEN_EXPECTED[name]

        if expected is None:

            status = "BASELINE NEEDED"
            difference = None

        else:

            difference = abs(actual - expected)

            status = (
                "PASS"
                if difference <= 0.01
                else "FAIL"
            )

        results.append({
            "Persona": name,
            "Expected": expected,
            "Actual": round(actual, 3),
            "Difference": (
                round(difference, 3)
                if difference is not None else None
            ),
            "Status": status
        })

    return pd.DataFrame(results)



    results = []

    for persona in GOLDEN_PERSONAS:

        expected = calculate_persona_emissions(persona)

        # Repeat the independent expected-value calculation
        # and check deterministic calculation consistency.
        actual = calculate_persona_emissions(dict(persona))

        passed = abs(expected - actual) < 0.000001

        results.append({
            "Persona": persona["Persona"],
            "Expected Emissions": round(expected, 3),
            "Actual Emissions": round(actual, 3),
            "Difference": round(abs(expected - actual), 6),
            "Status": "PASS" if passed else "FAIL"
        })

    return pd.DataFrame(results)
    def validate_activity_input(value):

    if value is None:
        return False

    try:
        number = float(value)
    except (ValueError, TypeError):
        return False

    if number < 0:
        return False

    return True
    return float(factor_records[activity]["factor_value"])


def compute_emissions():
    """Calculate all emissions from current session_state values."""
    s = st.session_state
    show_public = s.transport_scope in ("Both", "Public")
    show_private = s.transport_scope in ("Both", "Private")

    electricity_emissions = s.electricity_kwh * factor_value("grid_electricity")

    travel_factor_id = {
        "City bus (intracity)": "intracity_bus",
        "Indian Rail (suburban)": "rail_suburban",
        "Indian Rail (non-suburban)": "rail_non_suburban",
    }[s.travel_mode]
    public_transport_emissions = (
        (s.travel_km * factor_value(travel_factor_id)) if show_public else 0.0
    )

    private_transport_emissions = 0.0
    if show_private and s.private_km > 0:
        if s.use_ml_for_private and ml_model is not None:
            features = pd.DataFrame(
                [
                    {
                        "category": s.private_vehicle_type,
                        "energy_source": s.private_energy_source,
                        "fuel_type": s.private_fuel_type,
                        "distance_km": s.private_km,
                        "efficiency": s.private_efficiency,
                    }
                ]
            )
            private_transport_emissions = float(max(0.0, ml_model.predict(features)[0]))
        elif s.private_energy_source == "Fossil Fuel":
            fuel_consumed = s.private_km / s.private_efficiency
            private_transport_emissions = (
                fuel_consumed * PRIVATE_FUEL_FACTORS[s.private_fuel_type]
            )
        else:
            private_transport_emissions = (
                s.private_km * s.private_efficiency / 100.0
            ) * PRIVATE_GRID_FACTOR

    transport_emissions = public_transport_emissions + private_transport_emissions

    milk_kg = s.milk_litres * MILK_KG_PER_LITRE
    food_components = {
        "Rice": s.rice_kg * factor_value("food_rice"),
        "Milk": milk_kg * factor_value("food_milk"),
        "Peas": s.peas_kg * factor_value("food_peas"),
        "Poultry meat": s.poultry_kg * factor_value("food_poultry"),
        "Beef": s.beef_kg * factor_value("food_beef"),
    }
    food_emissions = sum(food_components.values())

    category_emissions = {
        "Home electricity": electricity_emissions,
        "Transport": transport_emissions,
        "Selected food": food_emissions,
    }
    total_emissions = sum(category_emissions.values())
    highest_category = (
        max(category_emissions, key=category_emissions.get)
        if total_emissions > 0
        else "No activity entered"
    )

    return {
        "show_public": show_public,
        "show_private": show_private,
        "electricity_emissions": electricity_emissions,
        "public_transport_emissions": public_transport_emissions,
        "private_transport_emissions": private_transport_emissions,
        "transport_emissions": transport_emissions,
        "food_components": food_components,
        "food_emissions": food_emissions,
        "category_emissions": category_emissions,
        "total_emissions": total_emissions,
        "highest_category": highest_category,
    }
# ==========================================
# RESEARCH MODULE 4: RECOMMENDATION EVALUATION
# ==========================================

RECOMMENDATION_DATA = [

    ("Use LED lights", "Electricity"),
    ("Switch off unused appliances", "Electricity"),
    ("Use energy-efficient fans", "Electricity"),
    ("Reduce unnecessary AC usage", "Electricity"),
    ("Monitor electricity bills", "Electricity"),

    ("Prefer public transport", "Transport"),
    ("Try carpooling", "Transport"),
    ("Combine multiple journeys", "Transport"),
    ("Use railway instead of car", "Transport"),
    ("Walk for short distances", "Transport"),

    ("Reduce beef consumption", "Food"),
    ("Avoid food wastage", "Food"),
    ("Try plant-based protein", "Food"),
    ("Plan weekly meals", "Food"),
    ("Prefer seasonal food", "Food"),

    ("Use energy-efficient appliances", "Electricity"),
    ("Maintain vehicle tyre pressure", "Transport"),
    ("Use a bicycle for short journeys", "Transport"),
    ("Reduce unnecessary meat consumption", "Food"),
    ("Track monthly electricity consumption", "Electricity")
]


def create_recommendation_sheet():

    rows = []

    for index, (recommendation, category) in enumerate(
        RECOMMENDATION_DATA, start=1
    ):

        rows.append({
            "ID": index,
            "Recommendation": recommendation,
            "Target Category": category,
            "Impact": 3,
            "Relevance": 3,
            "Feasibility": 3,
            "Non-Redundancy": 3
        })

    return pd.DataFrame(rows)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:
    st.markdown("## 🌿 Eco Dashboard")
    st.caption("Sustainability Control Center")
    st.divider()

   pages = [
    "🏠 Overview",
    "📊 Analytics",
    "🤖 AI Insights",
    "📅 Monthly History",
    "⚙️ Settings",
    "🔬 Research & Testing"
]

    st.markdown("**Navigate Dashboard**")
    for p in pages:
        is_active = st.session_state.nav_page == p
        if st.button(
            p,
            key=f"nav_{p}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.nav_page = p
            st.rerun()

    page = st.session_state.nav_page

    st.divider()
    st.subheader("📅 Reporting Period")
    report_date = st.date_input(
        "Select reporting month",
        value=date.today().replace(day=1),
    )
    report_month = report_date.strftime("%Y-%m")

    st.divider()
    st.subheader("🎯 Carbon Budget")
    monthly_budget = st.number_input(
        "Monthly budget (kg CO2e)",
        min_value=10.0,
        value=200.0,
        step=10.0,
    )
    st.caption("Your monthly emission target.")

    st.divider()
    st.markdown(
        """
    **Current Coverage**

    - ⚡ Electricity
    - 🚗 Private Transport
    - 🚌 Public Transport
    - 🍚 Food Consumption
    """
    )


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================
if page == "🏠 Overview":
    hero_html = textwrap.dedent(
        """
    <div class="hero-banner" style="
        background: linear-gradient(120deg, #14532d, #16a34a);
        padding: 35px;
        border-radius: 20px;
        color: white;
        margin-bottom: 25px;
    ">
        <h1 style="color:white; font-size:36px; margin:0 0 8px 0;">
            🌱 AI Carbon Footprint Tracker
        </h1>
        <p style="font-size:17px; color:#e5f5e9; margin:0 0 6px 0;">
            Measure. Analyze. Predict. Reduce.
        </p>
        <p style="font-size:14px; color:#dcfce7; margin:0;">
            Smart sustainability analytics powered by
            Machine Learning and data-driven insights.
        </p>
    </div>
    """
    ).strip()

    st.markdown(hero_html, unsafe_allow_html=True)
    st.caption(
        "Educational estimate only. Results depend on your activity data and "
        "the emission-factor assumptions shown in Settings."
    )

    st.divider()
    st.header("Activity Data")
    st.write(f"Reporting month: **{report_month}**")

    electricity_column, transport_column = st.columns([1, 1.35])

    with electricity_column:
        st.subheader("Home electricity")
        st.session_state.electricity_kwh = st.number_input(
            "Electricity consumed (kWh/month)",
            min_value=0.0,
            value=float(st.session_state.electricity_kwh),
            step=10.0,
            help="Use the kWh amount from your electricity bill when available.",
        )

    with transport_column:
        st.subheader("Transport")
        scope_options = ["Both", "Public", "Private"]
        st.session_state.transport_scope = st.radio(
            "Transport type",
            scope_options,
            index=scope_options.index(st.session_state.transport_scope),
            horizontal=True,
            help="Choose Both to include public and private transport in the same month.",
        )

        show_public = st.session_state.transport_scope in ("Both", "Public")
        show_private = st.session_state.transport_scope in ("Both", "Private")

        if show_public:
            st.markdown("**Public transport**")
            pub_col1, pub_col2 = st.columns(2)
            with pub_col1:
                mode_options = [
                    "City bus (intracity)",
                    "Indian Rail (suburban)",
                    "Indian Rail (non-suburban)",
                ]
                st.session_state.travel_mode = st.selectbox(
                    "Travel mode",
                    mode_options,
                    index=mode_options.index(st.session_state.travel_mode),
                )
            with pub_col2:
                st.session_state.travel_km = st.number_input(
                    "Passenger distance (km/month)",
                    min_value=0.0,
                    value=float(st.session_state.travel_km),
                    step=1.0,
                    help="Enter the distance travelled by one passenger.",
                )

        if show_private:
            st.markdown("**Private / personal transport**")
            priv_col1, priv_col2, priv_col3 = st.columns(3)
            with priv_col1:
                st.session_state.private_vehicle_name = st.text_input(
                    "Vehicle label (optional)",
                    value=st.session_state.private_vehicle_name,
                    placeholder="e.g., Daily hatchback",
                )
            with priv_col2:
                vtype_options = ["Car", "Bike", "Scooter", "Other"]
                st.session_state.private_vehicle_type = st.selectbox(
                    "Vehicle type",
                    vtype_options,
                    index=vtype_options.index(st.session_state.private_vehicle_type),
                )
            with priv_col3:
                esource_options = ["Fossil Fuel", "Electricity"]
                st.session_state.private_energy_source = st.selectbox(
                    "Energy source",
                    esource_options,
                    index=esource_options.index(st.session_state.private_energy_source),
                )

            priv_col4, priv_col5, priv_col6 = st.columns(3)
            with priv_col4:
                if st.session_state.private_energy_source == "Fossil Fuel":
                    fuel_options = ["Petrol", "Diesel", "CNG"]
                    current_fuel = (
                        st.session_state.private_fuel_type
                        if st.session_state.private_fuel_type in fuel_options
                        else "Petrol"
                    )
                    st.session_state.private_fuel_type = st.selectbox(
                        "Fuel type",
                        fuel_options,
                        index=fuel_options.index(current_fuel),
                    )
                else:
                    st.session_state.private_fuel_type = "Electricity"
                    st.text_input("Fuel type", value="Electricity", disabled=True)
            with priv_col5:
                st.session_state.private_km = st.number_input(
                    "Distance (km/month)",
                    min_value=0.0,
                    value=float(st.session_state.private_km),
                    step=5.0,
                )
            with priv_col6:
                eff_label = (
                    "Mileage (km/L or km/kg)"
                    if st.session_state.private_energy_source == "Fossil Fuel"
                    else "Consumption (kWh/100 km)"
                )
                st.session_state.private_efficiency = st.number_input(
                    eff_label,
                    min_value=0.1,
                    value=float(st.session_state.private_efficiency),
                    step=0.5,
                )

            if ml_model is not None and st.session_state.private_vehicle_type in {
                "Scooter",
                "Bike",
                "Car",
            }:
                st.session_state.use_ml_for_private = st.checkbox(
                    "Use experimental ML model (emissions_model.pkl) for private estimate",
                    value=bool(st.session_state.use_ml_for_private),
                )

    st.subheader("Selected food consumption")
    st.caption(
        "Enter approximate monthly quantities. Food factors are global averages "
        "and may not represent Indian production."
    )

    food_col1, food_col2, food_col3, food_col4, food_col5 = st.columns(5)
    with food_col1:
        st.session_state.rice_kg = st.number_input(
            "Rice (kg/month)",
            min_value=0.0,
            value=float(st.session_state.rice_kg),
            step=0.5,
        )
    with food_col2:
        st.session_state.milk_litres = st.number_input(
            "Milk (litres/month)",
            min_value=0.0,
            value=float(st.session_state.milk_litres),
            step=1.0,
        )
    with food_col3:
        st.session_state.peas_kg = st.number_input(
            "Peas (kg/month)",
            min_value=0.0,
            value=float(st.session_state.peas_kg),
            step=0.25,
        )
    with food_col4:
        st.session_state.poultry_kg = st.number_input(
            "Poultry meat (kg/month)",
            min_value=0.0,
            value=float(st.session_state.poultry_kg),
            step=0.25,
        )
    with food_col5:
        st.session_state.beef_kg = st.number_input(
            "Beef (kg/month)",
            min_value=0.0,
            value=float(st.session_state.beef_kg),
            step=0.25,
        )

    res = compute_emissions()
    total_emissions = res["total_emissions"]
    budget_difference = monthly_budget - total_emissions
    budget_percentage = (total_emissions / monthly_budget) * 100

    st.divider()
    st.header("📊 Your Carbon Overview")

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("🌍 Total Emissions", f"{total_emissions:,.2f}", "kg CO2e")
    metric2.metric("⚡ Electricity", f"{res['electricity_emissions']:,.2f}", "kg CO2e")
    metric3.metric("🚗 Transport", f"{res['transport_emissions']:,.2f}", "kg CO2e")
    metric4.metric("🍃 Food", f"{res['food_emissions']:,.2f}", "kg CO2e")

    st.divider()
    st.subheader("🎯 Carbon Budget Status")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Monthly Carbon Target", f"{monthly_budget:.2f} kg")
        st.metric("Budget Utilization", f"{budget_percentage:.1f}%")
    with col2:
        st.metric(
            "Remaining Budget",
            f"{budget_difference:.2f} kg",
            delta=f"{budget_difference:.2f} kg",
        )
        if total_emissions <= monthly_budget:
            st.success("You are within your carbon budget 🌱")
        else:
            st.warning("Carbon budget exceeded ⚠️")

    st.progress(min(budget_percentage / 100, 1.0))

    st.divider()
    current_record = {
        "report_month": report_month,
        "transport_scope": st.session_state.transport_scope,
        "electricity_kwh": st.session_state.electricity_kwh,
        "electricity_kg_co2": res["electricity_emissions"],
        "public_travel_mode": st.session_state.travel_mode if res["show_public"] else None,
        "public_travel_km": st.session_state.travel_km if res["show_public"] else 0.0,
        "public_transport_kg_co2": res["public_transport_emissions"],
        "private_vehicle_name": (
            st.session_state.private_vehicle_name if res["show_private"] else None
        ),
        "private_vehicle_type": (
            st.session_state.private_vehicle_type if res["show_private"] else None
        ),
        "private_fuel_type": (
            st.session_state.private_fuel_type if res["show_private"] else None
        ),
        "private_km": st.session_state.private_km if res["show_private"] else 0.0,
        "private_transport_kg_co2e": res["private_transport_emissions"],
        "transport_kg_co2e": res["transport_emissions"],
        "food_kg_co2e": res["food_emissions"],
        "total_kg_co2e": total_emissions,
        "highest_category": res["highest_category"],
    }

    btn_col1, btn_col2 = st.columns([1, 3])
    with btn_col1:
        if st.button("Save or update this month", type="primary"):
            save_monthly_record(current_record)
            st.success(f"Monthly record saved for {report_month}.")
    with btn_col2:
        current_csv = pd.DataFrame([current_record]).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download current month as CSV",
            data=current_csv,
            file_name=f"carbon_footprint_{report_month}.csv",
            mime="text/csv",
        )


# ==========================================
# PAGE 2: ANALYTICS
# ==========================================
elif page == "📊 Analytics":
    st.header("📈 Advanced Carbon Analytics")
    st.caption(f"Analyzing activity data for **{report_month}** (edit inputs in Overview).")

    res = compute_emissions()
    category_emissions = res["category_emissions"]
    total_emissions = res["total_emissions"]

    chart_df = pd.DataFrame(
        {
            "Category": list(category_emissions.keys()),
            "Emissions": list(category_emissions.values()),
        }
    )
    food_df = pd.DataFrame(
        {
            "Food": list(res["food_components"].keys()),
            "Emissions": list(res["food_components"].values()),
        }
    )
    transport_df = pd.DataFrame(
        {
            "Transport Type": ["Public Transport", "Private Transport"],
            "Emissions": [
                res["public_transport_emissions"],
                res["private_transport_emissions"],
            ],
        }
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Category Analysis",
            "🍚 Food Analysis",
            "🚗 Transport Analysis",
            "🌱 Reduction Simulator",
        ]
    )

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Emission Distribution")
            if chart_df["Emissions"].sum() > 0:
                fig = px.pie(
                    chart_df,
                    names="Category",
                    values="Emissions",
                    hole=0.6,
                    color_discrete_sequence=["#16a34a", "#2563eb", "#eab308"],
                )
                apply_chart_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Enter activity data in Overview to view the chart.")

        with col2:
            st.subheader("Category Comparison")
            if chart_df["Emissions"].sum() > 0:
                fig = px.bar(
                    chart_df,
                    x="Category",
                    y="Emissions",
                    color="Category",
                    text_auto=".2f",
                )
                fig.update_layout(showlegend=False)
                apply_chart_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Enter activity data in Overview to view the chart.")

        if total_emissions > 0:
            st.subheader("Contribution Share")
            share_columns = st.columns(3)
            for column, (category, value) in zip(share_columns, category_emissions.items()):
                column.metric(category, f"{(value / total_emissions * 100):.1f}%")

    with tab2:
        st.subheader("Food-wise Carbon Emissions")
        if food_df["Emissions"].sum() > 0:
            fig = px.bar(food_df, x="Food", y="Emissions", color="Food", text_auto=".2f")
            fig.update_layout(
                xaxis_title="Food Products",
                yaxis_title="Emissions (kg CO2e)",
            )
            apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Enter food quantities in Overview to view the breakdown.")

    with tab3:
        st.subheader("Public vs Private Transport")
        if transport_df["Emissions"].sum() > 0:
            fig = px.bar(
                transport_df,
                x="Transport Type",
                y="Emissions",
                color="Transport Type",
                text_auto=".2f",
            )
            apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Enter transport distance in Overview to compare modes.")

    with tab4:
        st.subheader("Carbon Reduction Simulator")
        electricity_reduction = st.slider("Electricity Reduction (%)", 0, 100, 10)
        transport_reduction = st.slider("Transport Reduction (%)", 0, 100, 10)
        food_reduction = st.slider("Food Reduction (%)", 0, 100, 10)

        saved_electricity = res["electricity_emissions"] * electricity_reduction / 100
        saved_transport = res["transport_emissions"] * transport_reduction / 100
        saved_food = res["food_emissions"] * food_reduction / 100
        total_saved = saved_electricity + saved_transport + saved_food
        new_emissions = total_emissions - total_saved

        col1, col2, col3 = st.columns(3)
        col1.metric("Current Emissions", f"{total_emissions:.2f} kg CO₂e")
        col2.metric("Potential Savings", f"{total_saved:.2f} kg CO₂e", delta=f"-{total_saved:.2f}")
        col3.metric("After Reduction", f"{new_emissions:.2f} kg CO₂e")

        simulator_df = pd.DataFrame(
            {
                "Scenario": ["Current", "After Reduction"],
                "Emissions": [total_emissions, new_emissions],
            }
        )
        fig = px.bar(
            simulator_df,
            x="Scenario",
            y="Emissions",
            color="Scenario",
            text_auto=".2f",
            title="Current vs Reduced Carbon Footprint",
        )
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PAGE 3: AI INSIGHTS
# ==========================================
elif page == "🤖 AI Insights":
    st.header("🤖 AI Sustainability Advisor")
    res = compute_emissions()
    total_emissions = res["total_emissions"]
    category_emissions = res["category_emissions"]

    if total_emissions > 0:
        highest_category = res["highest_category"]
        highest_value = category_emissions[highest_category]

        st.markdown(
            f"""
        <div style="
            background:#e8f5e9;
            padding:22px;
            border-radius:15px;
            border-left:6px solid #16a34a;
        ">
            <h3>🌱 Your Biggest Emission Contributor</h3>
            <h2>{highest_category}</h2>
            <p>Estimated emissions: <b>{highest_value:.2f} kg CO2e</b></p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.subheader("💡 Recommended Actions")
        recommendations = {
            "Home electricity": [
                "Use energy-efficient LED lighting.",
                "Switch off unused electrical appliances and standby power.",
                "Monitor monthly electricity consumption.",
            ],
            "Transport": [
                "Prefer public transport when practical.",
                "Try carpooling for regular journeys.",
                "Combine multiple trips into one journey.",
            ],
            "Selected food": [
                "Reduce high-emission food consumption.",
                "Avoid unnecessary food wastage.",
                "Explore lower-emission protein alternatives.",
            ],
        }
        for rec in recommendations[highest_category]:
            st.success(f"🌿 {rec}")
    else:
        st.info("Enter your activity data in Overview to receive sustainability recommendations.")

    st.divider()
    st.header("Smart Transport Scenario Simulator")

    if res["show_private"] and st.session_state.private_km > 0:
        st.subheader("Private Vehicle vs Public Bus")

        bus_factor = factor_value("intracity_bus")
        bus_emissions = st.session_state.private_km * bus_factor
        current_private_emissions = res["private_transport_emissions"]

        col1, col2 = st.columns(2)
        col1.metric("Current Private Vehicle", f"{current_private_emissions:.2f} kg CO2e")
        col2.metric("Alternative Public Bus", f"{bus_emissions:.2f} kg CO2e")

        savings = current_private_emissions - bus_emissions
        if savings > 0:
            st.success(f"Potential savings: {savings:.2f} kg CO2e/month")
        elif savings < 0:
            st.warning(
                f"Under these assumptions, bus emissions are "
                f"{abs(savings):.2f} kg CO2e higher."
            )
        else:
            st.info("Both options have equal estimated emissions.")

        scenario_df = pd.DataFrame(
            {
                "Scenario": ["Current Vehicle", "Public Bus"],
                "Emissions": [current_private_emissions, bus_emissions],
            }
        )
        fig = px.bar(
            scenario_df,
            x="Scenario",
            y="Emissions",
            color="Scenario",
            text_auto=".2f",
            title="Transport Scenario Comparison",
        )
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Enter private vehicle distance in Overview to use the transport scenario simulator.")

    st.divider()
    st.header("ML-Based Carbon Forecast")
    history = load_history()

    if not history.empty and "total_kg_co2e" in history.columns and len(history) >= 3:
        forecast_history = history.sort_values("report_month").reset_index(drop=True)
        X = pd.DataFrame({"month_index": range(len(forecast_history))})
        y = forecast_history["total_kg_co2e"].astype(float)

        forecast_model = LinearRegression()
        forecast_model.fit(X, y)

        next_month = pd.DataFrame({"month_index": [len(forecast_history)]})
        predicted_emissions = max(0.0, float(forecast_model.predict(next_month)[0]))

        st.metric("Predicted Next Month Emissions", f"{predicted_emissions:.2f} kg CO2e")

        forecast_df = pd.DataFrame(
            {
                "Month": list(range(1, len(forecast_history) + 1))
                + [len(forecast_history) + 1],
                "Emissions": list(y) + [predicted_emissions],
                "Type": ["Historical"] * len(forecast_history) + ["Predicted"],
            }
        )
        fig = px.line(
            forecast_df,
            x="Month",
            y="Emissions",
            color="Type",
            markers=True,
            title="Historical vs Predicted Emissions",
        )
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Save at least 3 monthly records in Overview to generate a preliminary forecast.")
# ==========================================
# PAGE 4: MONTHLY HISTORY
# ==========================================
elif page == "📅 Monthly History":

    st.header("📅 Monthly History and Trend Analysis")

    history = load_history()

    if not history.empty:

        st.subheader("Database Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(history))

        col2.metric(
            "Total Carbon Emissions",
            f"{history['total_kg_co2e'].sum():,.2f} kg"
        )

        col3.metric(
            "Average Monthly Emissions",
            f"{history['total_kg_co2e'].mean():,.2f} kg"
        )

        st.divider()

        st.subheader("Search Monthly Record")

        available_months = sorted(
            history["report_month"].dropna().unique().tolist()
        )

        selected_month = st.selectbox(
            "Select month",
            available_months
        )

        if st.button("Retrieve Database Record"):

            user_id = st.session_state.current_user["id"]

            record = get_month_record(
                user_id,
                selected_month
            )

            if record:
                st.success("Record retrieved successfully!")
                st.json(record)

            else:
                st.warning("No record found.")

        st.divider()

        display_columns = [
            "report_month",
            "electricity_kg_co2",
            "transport_kg_co2e",
            "food_kg_co2e",
            "total_kg_co2e",
            "highest_category"
        ]

        available_columns = [
            c for c in display_columns if c in history.columns
        ]

        st.subheader("Saved Monthly Records")

        render_csv_table(
            history[available_columns],
            key="monthly_history"
        )

        st.subheader("Monthly Carbon Emission Trend")

        history_sorted = history.copy()

        history_sorted["report_month_dt"] = pd.to_datetime(
            history_sorted["report_month"],
            format="%Y-%m",
            errors="coerce"
        )

        history_sorted = history_sorted.sort_values(
            "report_month_dt"
        )

        fig = px.line(
            history_sorted,
            x="report_month_dt",
            y="total_kg_co2e",
            markers=True,
            title="Monthly CO2 Emission Trend"
        )

        apply_chart_theme(fig)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Category-wise Monthly Comparison")

        category_columns = [
            "electricity_kg_co2",
            "transport_kg_co2e",
            "food_kg_co2e"
        ]

        if all(c in history_sorted.columns for c in category_columns):

            trend_df = history_sorted.melt(
                id_vars=["report_month_dt"],
                value_vars=category_columns,
                var_name="Category",
                value_name="Emissions"
            )

            fig = px.bar(
                trend_df,
                x="report_month_dt",
                y="Emissions",
                color="Category",
                barmode="group"
            )

            apply_chart_theme(fig)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.info(
            "No saved records yet. "
            "Go to Overview and save your first monthly record."
        )
# ==========================================
# PAGE 5: SETTINGS
# ==========================================
elif page == "⚙️ Settings":
    st.header("⚙️ Settings & Emission Factor Transparency")
    st.write("The following emission factors are used to calculate your carbon footprint.")

    display_factors = factor_table[
        [
            "activity",
            "factor_value",
            "factor_unit",
            "gas_metric",
            "geography",
            "factor_year",
            "source_name",
            "source_url",
        ]
    ]
    render_csv_table(display_factors)
    st.caption("Emission estimates depend on the accuracy, geography and year of the selected factors.")

    st.divider()
    st.subheader("Built-in Assumptions")
    st.markdown(
        f"""
        - **Milk density:** `{MILK_KG_PER_LITRE}` kg per litre
        - **Private EV grid factor:** `{PRIVATE_GRID_FACTOR}` kg CO2e/kWh (illustrative)
        - **Private fuel factors:** Petrol `{PRIVATE_FUEL_FACTORS['Petrol']}` kg CO₂/L,
          Diesel `{PRIVATE_FUEL_FACTORS['Diesel']}` kg CO₂/L,
          CNG `{PRIVATE_FUEL_FACTORS['CNG']}` kg CO₂/kg
        - **ML Model loaded:** `{'Yes' if ml_model is not None else 'No (emissions_model.pkl not found)'}`
        """
    )

    st.subheader("Appearance")
    dark_mode = st.toggle(
        "🌙 Dark Mode",
        value=bool(st.session_state.dark_mode),
        help="Switch between the Eco Light and Dark themes.",
    )
    if dark_mode != st.session_state.dark_mode:
        st.session_state.dark_mode = dark_mode
        st.rerun()
 # ==========================================
# PAGE 6: RESEARCH & TESTING
# ==========================================

elif page == "🔬 Research & Testing":

    st.header("🔬 Research & Testing Center")

    st.caption(
        "Scientific validation, golden testing, "
        "recommendation evaluation and transparency."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📘 Methodology",
        "📚 Factor Registry",
        "🧪 Golden Tests",
        "🤖 Recommendation Evaluation",
        "⚠️ Limitations"
    ])

    # --------------------------------------
    # TAB 1: METHODOLOGY
    # --------------------------------------

    with tab1:

        st.subheader("Project Methodology")

        st.write(
            RESEARCH_METHODOLOGY["Objective"]
        )

        st.metric(
            "Measurement Unit",
            RESEARCH_METHODOLOGY["Measurement Unit"]
        )

        st.subheader("Included Activities")

        for activity in RESEARCH_METHODOLOGY["Included Activities"]:
            st.write("✅", activity)

        st.subheader("Excluded Activities")

        for activity in RESEARCH_METHODOLOGY["Excluded Activities"]:
            st.write("❌", activity)

        st.subheader("Calculation Method")

        st.info(
            "Carbon Emissions = Activity Data × Emission Factor"
        )

        st.caption(
            "All estimates are monthly and depend on the "
            "selected emission factors and their units."
        )

    # --------------------------------------
    # TAB 2: EMISSION FACTOR REGISTRY
    # --------------------------------------

    with tab2:

        st.subheader("Verified Emission Factor Registry")

        st.write(
            "Review the emission factors, sources, "
            "geographical coverage and publication years."
        )

        render_csv_table(
            factor_table,
            key="research_factor_registry"
        )

        st.download_button(
            "Download Emission Factor Registry",
            data=factor_table.to_csv(index=False),
            file_name="verified_emission_factors.csv",
            mime="text/csv"
        )

    # --------------------------------------
    # TAB 3: GOLDEN PERSONA TESTING
    # --------------------------------------

    with tab3:

        st.subheader("Golden Persona Test Suite")

        st.write(
            "Run the predefined fictional user scenarios."
        )

        if st.button("Run Golden Tests"):

            test_results = run_golden_tests()

            st.session_state.golden_test_results = test_results

        if "golden_test_results" in st.session_state:

            test_results = st.session_state.golden_test_results

            passed = (
                test_results["Status"] == "PASS"
            ).sum()

            failed = (
                test_results["Status"] == "FAIL"
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Tests", len(test_results))
            col2.metric("Passed", passed)
            col3.metric("Failed", failed)

            st.dataframe(
                test_results,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Golden Test Report",
                data=test_results.to_csv(index=False),
                file_name="golden_test_report.csv",
                mime="text/csv"
            )

            st.warning(
                "Initial results check calculation consistency. "
                "Compare expected values against independently "
                "hand-calculated and frozen spreadsheet answers "
                "before claiming scientific accuracy."
            )

    # --------------------------------------
    # TAB 4: RECOMMENDATION EVALUATION
    # --------------------------------------

    with tab4:

        st.subheader("AI Recommendation Evaluation")

        st.write(
            "Score every recommendation from 1 to 5."
        )

        if "recommendation_sheet" not in st.session_state:

            st.session_state.recommendation_sheet = (
                create_recommendation_sheet()
            )

        edited_sheet = st.data_editor(
            st.session_state.recommendation_sheet,
            use_container_width=True,
            hide_index=True,
            disabled=[
                "ID",
                "Recommendation",
                "Target Category"
            ],
            column_config={
                "Impact": st.column_config.NumberColumn(
                    min_value=1,
                    max_value=5,
                    step=1
                ),
                "Relevance": st.column_config.NumberColumn(
                    min_value=1,
                    max_value=5,
                    step=1
                ),
                "Feasibility": st.column_config.NumberColumn(
                    min_value=1,
                    max_value=5,
                    step=1
                ),
                "Non-Redundancy": st.column_config.NumberColumn(
                    min_value=1,
                    max_value=5,
                    step=1
                )
            },
            key="recommendation_editor"
        )

        st.session_state.recommendation_sheet = edited_sheet

        score_columns = [
            "Impact",
            "Relevance",
            "Feasibility",
            "Non-Redundancy"
        ]

        edited_sheet["Average Score"] = (
            edited_sheet[score_columns].mean(axis=1)
        )

        overall_score = edited_sheet[
            "Average Score"
        ].mean()

        st.divider()

        col1, col2 = st.columns(2)

        col1.metric(
            "Overall Recommendation Score",
            f"{overall_score:.2f}/5"
        )

        col2.metric(
            "Recommendations Evaluated",
            len(edited_sheet)
        )

        st.subheader("Evaluation Summary")

        st.dataframe(
            edited_sheet[
                ["Recommendation", "Target Category", "Average Score"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Recommendation Evaluation",
            data=edited_sheet.to_csv(index=False),
            file_name="recommendation_evaluation.csv",
            mime="text/csv"
        )

    # --------------------------------------
    # TAB 5: LIMITATIONS
    # --------------------------------------

    with tab5:

        st.subheader("Model Limitations & Transparency")

        for limitation in PROJECT_LIMITATIONS:

            with st.expander(limitation["title"]):

                st.write(limitation["description"])

        st.divider()

        st.info(
            "This application provides educational carbon "
            "footprint estimates and should not be treated "
            "as a certified greenhouse gas inventory."
        )

        st.caption(
            "Emission factors and methodology should be "
            "reviewed and updated whenever authoritative "
            "new data becomes available."
        )


components.html(
    """
    <script>
    (function () {
        let doc;
        try {
            doc = window.parent.document;
        } catch (e) {
            return;
        }
        if (!doc) return;

        if (doc.__autoSelectHandler) {
            doc.removeEventListener("focusin", doc.__autoSelectHandler, true);
        }

        doc.__autoSelectHandler = function (event) {
            const target = event.target;
            if (!target || target.tagName !== "INPUT") return;
            if (target.type !== "text" && target.type !== "number") return;

            setTimeout(() => {
                try {
                    if (doc.activeElement !== target) return;
                    if (target.type === "number") {
                        const prevType = target.type;
                        target.type = "text";
                        target.setSelectionRange(0, target.value.length);
                        target.type = prevType;
                    } else {
                        target.select();
                    }
                } catch (e) {}
            }, 30);
        };

        doc.addEventListener("focusin", doc.__autoSelectHandler, true);
    })();
    </script>
    """,
    height=1,
)
