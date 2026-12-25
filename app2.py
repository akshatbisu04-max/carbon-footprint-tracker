from datetime import date
from pathlib import Path
import textwrap

import joblib
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import streamlit as st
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

st.set_page_config(
    page_title="Carbon Footprint Tracker",
    page_icon="🌱",
    layout="wide",
)

# ==========================================
# MODERN UI / UX STYLING
# ==========================================
st.markdown(
    """
<style>
/* Main background */
.stApp {
    background-color: #f4f8f5;
}

/* Main container */
.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1 {
    color: #14532d;
    font-weight: 800;
}

h2, h3 {
    color: #166534;
    font-weight: 700;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dce9df;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #e8f3eb;
}

/* Buttons */
.stButton > button {
    background-color: #15803d;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #166534;
    color: white;
}

/* Input fields */
.stNumberInput input,
.stTextInput input {
    border-radius: 9px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #dce9df;
}

.small-note {
    color: #647067;
    font-size: 0.9rem;
}

.stApp,
.stApp p,
.stApp span,
.stApp label,
.stApp div,
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #0f172a;
}

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #475569 !important;
}

/* Keep the green hero banner text white */
.hero-banner,
.hero-banner h1,
.hero-banner p {
    color: #ffffff !important;
}

[data-testid="stElementToolbar"] button,
[data-testid="stElementToolbar"] a,
[data-testid="stElementToolbar"] span,
[data-testid="stElementToolbar"] svg {
    color: #000000 !important;
}

[data-testid="stElementToolbar"] svg [fill="none"] {
    fill: none !important;
}

[data-testid="stElementToolbar"] svg [stroke] {
    stroke: #000000 !important;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #15803d !important;
    color: #ffffff !important;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #166534 !important;
    color: #ffffff !important;
}

.stButton > button *,
.stDownloadButton > button *,
[data-testid="baseButton-primary"],
[data-testid="baseButton-primary"] * {
    color: #ffffff !important;
    fill: #ffffff !important;
}


div[data-testid="stSelectbox"] div[data-baseweb="select"],
div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

div[data-testid="stSelectbox"] svg {
    color: #000000 !important;
    fill: #000000 !important;
}

div[data-baseweb="popover"] div,
div[data-testid="stSelectbox"] ul[role="listbox"] li,
div[data-testid="stSelectbox"] ul[role="listbox"] li * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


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
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame()


def save_monthly_record(record):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    if HISTORY_PATH.exists():
        history = pd.read_csv(HISTORY_PATH)
    else:
        history = pd.DataFrame()

    if not history.empty and "report_month" in history.columns:
        history = history[history["report_month"] != record["report_month"]]

    new_record = pd.DataFrame([record])
    history = pd.concat([history, new_record], ignore_index=True)
    history = history.sort_values("report_month").reset_index(drop=True)
    history.to_csv(HISTORY_PATH, index=False)


factor_table = load_factors()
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

    # Calculate results
    res = compute_emissions()
    total_emissions = res["total_emissions"]
    budget_difference = monthly_budget - total_emissions
    budget_percentage = (total_emissions / monthly_budget) * 100

    # KPI Dashboard
    st.divider()
    st.header("📊 Your Carbon Overview")

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("🌍 Total Emissions", f"{total_emissions:,.2f}", "kg CO2e")
    metric2.metric("⚡ Electricity", f"{res['electricity_emissions']:,.2f}", "kg CO2e")
    metric3.metric("🚗 Transport", f"{res['transport_emissions']:,.2f}", "kg CO2e")
    metric4.metric("🍃 Food", f"{res['food_emissions']:,.2f}", "kg CO2e")

    # Budget Status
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

    # Save & Export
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
                fig.update_layout(template="plotly_white")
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
                fig.update_layout(template="plotly_white", showlegend=False)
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
                template="plotly_white",
                xaxis_title="Food Products",
                yaxis_title="Emissions (kg CO2e)",
            )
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
            fig.update_layout(template="plotly_white")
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
        fig.update_layout(template="plotly_white")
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

    # Smart Transport Scenario Simulator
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
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Enter private vehicle distance in Overview to use the transport scenario simulator.")

    # ML-Based Carbon Forecast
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
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Save at least 3 monthly records in Overview to generate a preliminary forecast.")


# ==========================================
# PAGE 4: MONTHLY HISTORY
# ==========================================
elif page == "📅 Monthly History":
    st.header("📅 Monthly History and Trend Analysis")
    history = load_history()

    if history.empty:
        st.info("No saved records yet. Enter data and click 'Save or update this month' in Overview.")
    else:
        display_columns = [
            "report_month",
            "electricity_kg_co2",
            "transport_kg_co2e",
            "food_kg_co2e",
            "total_kg_co2e",
            "highest_category",
        ]
        available_columns = [c for c in display_columns if c in history.columns]

        st.subheader("Saved Monthly Records")
        st.dataframe(history[available_columns], use_container_width=True, hide_index=True)

        if "total_kg_co2e" in history.columns:
            history_sorted = history.copy()
            history_sorted["report_month_dt"] = pd.to_datetime(
                history_sorted["report_month"],
                format="%Y-%m",
                errors="coerce",
            )
            history_sorted = history_sorted.sort_values("report_month_dt").reset_index(drop=True)

            st.subheader("Monthly Carbon Emission Trend")
            fig = px.line(
                history_sorted,
                x="report_month_dt",
                y="total_kg_co2e",
                markers=True,
                title="Monthly CO₂ Emission Trend",
            )
            fig.update_layout(
                template="plotly_white",
                xaxis_title="Reporting Month",
                yaxis_title="Total Emissions (kg CO₂e)",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Category-wise Monthly Comparison")
            trend_df = history_sorted.melt(
                id_vars=["report_month_dt"],
                value_vars=[
                    "electricity_kg_co2",
                    "transport_kg_co2e",
                    "food_kg_co2e",
                ],
                var_name="Category",
                value_name="Emissions",
            )
            fig = px.bar(
                trend_df,
                x="report_month_dt",
                y="Emissions",
                color="Category",
                barmode="group",
                title="Monthly Category Comparison",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)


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
    st.dataframe(display_factors, use_container_width=True, hide_index=True)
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

components.html(
    """
    <script>
    (function () {
        const doc = window.parent.document;
        if (doc.__autoSelectBound) return;
        doc.__autoSelectBound = true;

        doc.addEventListener(
            "focusin",
            function (event) {
                const target = event.target;
                if (!target) return;

                const isInput =
                    target.tagName === "INPUT" &&
                    (target.type === "text" || target.type === "number");

                if (!isInput) return;

                // Slight delay lets Streamlit/BaseWeb finish its own click/focus handling
                setTimeout(() => {
                    try {
                        target.select();
                    } catch (e) {}
                }, 0);
            },
            true
        );
    })();
    </script>
    """,
    height=0,
)
