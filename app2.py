from datetime import date
from pathlib import Path
import textwrap

import joblib
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import streamlit as st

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
# MODERN UI / UX STYLING (MERGED)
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
    color: #ffffff !important;
}

[data-testid="stElementToolbar"] svg [fill="none"] {
    fill: none !important;
}

[data-testid="stElementToolbar"] svg [stroke] {
    stroke: #ffffff !important;
}

/* Dark/filled buttons (including sidebar/action buttons) */
.stButton > button,
.stButton > button *,
.stDownloadButton > button,
.stDownloadButton > button *,
[data-testid="baseButton-primary"],
[data-testid="baseButton-primary"] * {
    color: #ffffff !important;
    fill: #ffffff !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"],
div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

div[data-testid="stSelectbox"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}

div[data-baseweb="popover"] div,
div[data-testid="stSelectbox"] ul[role="listbox"] li,
div[data-testid="stSelectbox"] ul[role="listbox"] li * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}


</style>
""",
    unsafe_allow_html=True,
)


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


st.divider()
st.header("Emission Factor Transparency")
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


# ==========================================
# PERMANENT MONTHLY HISTORY STORAGE
# ==========================================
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


# ==========================================
# DASHBOARD HERO SECTION
# ==========================================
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
st.caption("Track your environmental impact and make data-driven sustainable decisions.")
st.markdown(
    "Estimate the monthly footprint of selected activities, review the largest "
    "contributors, and track changes over time."
)
st.caption(
    "Educational estimate only. Results depend on the activity data and "
    "emission-factor assumptions shown below."
)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:
    st.markdown("## 🌿 Eco Dashboard")
    st.caption("Sustainability Control Center")
    st.divider()

    page = st.radio(
        "Navigate Dashboard",
        [
            "🏠 Overview",
            "📊 Analytics",
            "🤖 AI Insights",
            "📅 Monthly History",
            "⚙️ Settings",
        ],
    )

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

st.write("• Electricity use")
st.write("• Transport (Public & Private)")
st.write("• Selected food products")

# Activity input sections
st.header("Activity data")
st.write(f"Reporting month: **{report_month}**")

electricity_column, transport_column = st.columns([1, 1.35])

with electricity_column:
    st.subheader("Home electricity")
    electricity_kwh = st.number_input(
        "Electricity consumed (kWh/month)",
        min_value=0.0,
        value=0.0,
        step=10.0,
        help="Use the kWh amount from your electricity bill when available.",
    )

with transport_column:
    st.subheader("Transport")
    transport_scope = st.radio(
        "Transport type",
        ["Both", "Public", "Private"],
        horizontal=True,
        help="Choose Both to include public and private transport in the same month.",
    )

    show_public = transport_scope in ("Both", "Public")
    show_private = transport_scope in ("Both", "Private")

    travel_mode = "City bus (intracity)"
    travel_km = 0.0

    if show_public:
        st.markdown("**Public transport**")
        pub_col1, pub_col2 = st.columns(2)
        with pub_col1:
            travel_mode = st.selectbox(
                "Travel mode",
                [
                    "City bus (intracity)",
                    "Indian Rail (suburban)",
                    "Indian Rail (non-suburban)",
                ],
            )
        with pub_col2:
            travel_km = st.number_input(
                "Passenger distance (km/month)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Enter the distance travelled by one passenger.",
            )

    private_vehicle_name = ""
    private_vehicle_type = "Car"
    private_energy_source = "Fossil Fuel"
    private_fuel_type = "Petrol"
    private_km = 0.0
    private_efficiency = 15.0
    use_ml_for_private = False

    if show_private:
        st.markdown("**Private / personal transport**")
        priv_col1, priv_col2, priv_col3 = st.columns(3)
        with priv_col1:
            private_vehicle_name = st.text_input(
                "Vehicle label (optional)",
                placeholder="e.g., Daily hatchback",
            )
        with priv_col2:
            private_vehicle_type = st.selectbox(
                "Vehicle type",
                ["Car", "Bike", "Scooter", "Other"],
            )
        with priv_col3:
            private_energy_source = st.selectbox(
                "Energy source",
                ["Fossil Fuel", "Electricity"],
            )

        priv_col4, priv_col5, priv_col6 = st.columns(3)
        with priv_col4:
            if private_energy_source == "Fossil Fuel":
                private_fuel_type = st.selectbox(
                    "Fuel type",
                    ["Petrol", "Diesel", "CNG"],
                )
            else:
                private_fuel_type = "Electricity"
                st.text_input("Fuel type", value="Electricity", disabled=True)
        with priv_col5:
            private_km = st.number_input(
                "Distance (km/month)",
                min_value=0.0,
                value=0.0,
                step=5.0,
            )
        with priv_col6:
            default_eff = 15.0
            eff_label = (
                "Mileage (km/L or km/kg)"
                if private_energy_source == "Fossil Fuel"
                else "Consumption (kWh/100 km)"
            )
            private_efficiency = st.number_input(
                eff_label,
                min_value=0.1,
                value=default_eff,
                step=0.5,
            )

        if ml_model is not None and private_vehicle_type in {"Scooter", "Bike", "Car"}:
            use_ml_for_private = st.checkbox(
                "Use experimental ML model (emissions_model.pkl) for private estimate",
                value=False,
            )

st.subheader("Selected food consumption")
st.caption(
    "Enter approximate monthly quantities. Food factors are global averages "
    "and may not represent Indian production."
)

food_col1, food_col2, food_col3, food_col4, food_col5 = st.columns(5)
with food_col1:
    rice_kg = st.number_input("Rice (kg/month)", min_value=0.0, value=0.0, step=0.5)
with food_col2:
    milk_litres = st.number_input("Milk (litres/month)", min_value=0.0, value=0.0, step=1.0)
with food_col3:
    peas_kg = st.number_input("Peas (kg/month)", min_value=0.0, value=0.0, step=0.25)
with food_col4:
    poultry_kg = st.number_input("Poultry meat (kg/month)", min_value=0.0, value=0.0, step=0.25)
with food_col5:
    beef_kg = st.number_input("Beef (kg/month)", min_value=0.0, value=0.0, step=0.25)

# Calculations
electricity_factor = factor_value("grid_electricity")
electricity_emissions = electricity_kwh * electricity_factor

travel_factor_id = {
    "City bus (intracity)": "intracity_bus",
    "Indian Rail (suburban)": "rail_suburban",
    "Indian Rail (non-suburban)": "rail_non_suburban",
}[travel_mode]
travel_factor = factor_value(travel_factor_id)
public_transport_emissions = (travel_km * travel_factor) if show_public else 0.0

private_transport_emissions = 0.0
if show_private and private_km > 0:
    if use_ml_for_private and ml_model is not None:
        features = pd.DataFrame(
            [
                {
                    "category": private_vehicle_type,
                    "energy_source": private_energy_source,
                    "fuel_type": private_fuel_type,
                    "distance_km": private_km,
                    "efficiency": private_efficiency,
                }
            ]
        )
        private_transport_emissions = float(max(0.0, ml_model.predict(features)[0]))
    elif private_energy_source == "Fossil Fuel":
        fuel_consumed = private_km / private_efficiency
        private_transport_emissions = fuel_consumed * PRIVATE_FUEL_FACTORS[private_fuel_type]
    else:
        private_transport_emissions = (private_km * private_efficiency / 100.0) * PRIVATE_GRID_FACTOR

transport_emissions = public_transport_emissions + private_transport_emissions

milk_kg = milk_litres * MILK_KG_PER_LITRE
food_components = {
    "Rice": rice_kg * factor_value("food_rice"),
    "Milk": milk_kg * factor_value("food_milk"),
    "Peas": peas_kg * factor_value("food_peas"),
    "Poultry meat": poultry_kg * factor_value("food_poultry"),
    "Beef": beef_kg * factor_value("food_beef"),
}
food_emissions = sum(food_components.values())

category_emissions = {
    "Home electricity": electricity_emissions,
    "Transport": transport_emissions,
    "Selected food": food_emissions,
}
total_emissions = sum(category_emissions.values())

# DataFrames for analytics tabs
chart_df = pd.DataFrame(
    {
        "Category": list(category_emissions.keys()),
        "Emissions": list(category_emissions.values()),
    }
)
food_df = pd.DataFrame(
    {
        "Food": list(food_components.keys()),
        "Emissions": list(food_components.values()),
    }
)
transport_df = pd.DataFrame(
    {
        "Transport Type": ["Public Transport", "Private Transport"],
        "Emissions": [public_transport_emissions, private_transport_emissions],
    }
)

# Results
st.divider()
st.header("Estimated monthly footprint")

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total estimate", f"{total_emissions:,.2f} kg CO₂e")
st.subheader("Carbon Budget Analysis")

budget_difference = monthly_budget - total_emissions
if total_emissions <= monthly_budget:
    st.success(f"You are within your carbon budget by {budget_difference:.2f} kg CO2e.")
else:
    st.warning(f"You exceeded your carbon budget by {abs(budget_difference):.2f} kg CO2e.")

budget_percentage = (total_emissions / monthly_budget) * 100
st.progress(min(budget_percentage / 100, 1.0))

# ==========================================
# PROFESSIONAL KPI DASHBOARD
# ==========================================
st.divider()
st.header("📊 Your Carbon Overview")

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("🌍 Total Emissions", f"{total_emissions:,.2f}", "kg CO2e")
metric2.metric("⚡ Electricity", f"{electricity_emissions:,.2f}", "kg CO2e")
metric3.metric("🚗 Transport", f"{transport_emissions:,.2f}", "kg CO2e")
metric4.metric("🍃 Food", f"{food_emissions:,.2f}", "kg CO2e")

st.divider()
st.subheader("🎯 Carbon Budget Status")

col1, col2 = st.columns(2)
with col1:
    st.metric("Monthly Carbon Target", f"{monthly_budget:.2f} kg")
    st.metric("Budget Utilization", f"{budget_percentage:.1f}%")
with col2:
    st.metric("Remaining Budget", f"{budget_difference:.2f} kg", delta=f"{budget_difference:.2f} kg")
    if total_emissions <= monthly_budget:
        st.success("You are within your carbon budget 🌱")
    else:
        st.warning("Carbon budget exceeded ⚠️")

st.progress(min(budget_percentage / 100, 1.0))

# ==========================================
# AI SUSTAINABILITY ADVISOR
# ==========================================
st.divider()
st.header("🤖 AI Sustainability Advisor")

if total_emissions > 0:
    highest_category = max(category_emissions, key=category_emissions.get)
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
            "Switch off unused electrical appliances.",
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
    for recommendation in recommendations[highest_category]:
        st.success(f"🌿 {recommendation}")
else:
    st.info("Enter your activity data to receive sustainability recommendations.")

# ==========================================
# INTERACTIVE ANALYTICS DASHBOARD
# ==========================================
st.divider()
st.header("📈 Advanced Carbon Analytics")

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
            st.info("Enter activity data.")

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
            st.info("Enter activity data.")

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
        st.info("Enter food quantities to view the breakdown.")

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
        st.info("Enter transport distance to compare modes.")

with tab4:
    st.subheader("Carbon Reduction Simulator")
    electricity_reduction = st.slider("Electricity Reduction (%)", 0, 100, 10, key="tab4_elec")
    transport_reduction = st.slider("Transport Reduction (%)", 0, 100, 10, key="tab4_trans")
    food_reduction = st.slider("Food Reduction (%)", 0, 100, 10, key="tab4_food")

    saved_electricity = electricity_emissions * electricity_reduction / 100
    saved_transport = transport_emissions * transport_reduction / 100
    saved_food = food_emissions * food_reduction / 100
    total_saved = saved_electricity + saved_transport + saved_food
    new_emissions = total_emissions - total_saved

    col1, col2, col3 = st.columns(3)
    col1.metric("Current Emissions", f"{total_emissions:.2f} kg")
    col2.metric("Potential Savings", f"{total_saved:.2f} kg", delta=f"-{total_saved:.2f}")
    col3.metric("After Reduction", f"{new_emissions:.2f} kg")

    simulator_df = pd.DataFrame(
        {
            "Scenario": ["Current", "After Reduction"],
            "Emissions": [total_emissions, new_emissions],
        }
    )
    fig = px.bar(simulator_df, x="Scenario", y="Emissions", color="Scenario", text_auto=".2f")
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 5. CARBON REDUCTION SIMULATOR (STANDALONE)
# ==========================================
st.divider()
st.header("Carbon Reduction Simulator")

sim2_elec_pct = st.slider("Reduce electricity consumption (%)", 0, 100, 10, key="sim2_elec")
sim2_trans_pct = st.slider("Reduce transport emissions (%)", 0, 100, 10, key="sim2_trans")
sim2_food_pct = st.slider("Reduce food emissions (%)", 0, 100, 10, key="sim2_food")

saved_electricity_2 = electricity_emissions * sim2_elec_pct / 100
saved_transport_2 = transport_emissions * sim2_trans_pct / 100
saved_food_2 = food_emissions * sim2_food_pct / 100
total_saved_2 = saved_electricity_2 + saved_transport_2 + saved_food_2
new_emissions_2 = total_emissions - total_saved_2

m1, m2, m3 = st.columns(3)
m1.metric("Current Emissions", f"{total_emissions:.2f} kg CO₂e")
m2.metric("Potential Savings", f"{total_saved_2:.2f} kg CO₂e", delta=f"-{total_saved_2:.2f}")
m3.metric("After Reduction", f"{new_emissions_2:.2f} kg CO₂e")

simulator_df_2 = pd.DataFrame(
    {
        "Scenario": ["Current", "After Reduction"],
        "Emissions": [total_emissions, new_emissions_2],
    }
)
fig = px.bar(
    simulator_df_2,
    x="Scenario",
    y="Emissions",
    color="Scenario",
    text_auto=".2f",
    title="Current vs Reduced Carbon Footprint",
)
st.plotly_chart(fig, use_container_width=True)

if total_emissions > 0:
    category_shares = {
        category: value / total_emissions * 100
        for category, value in category_emissions.items()
    }
    st.subheader("Contribution by category")
    share_columns = st.columns(3)
    for column, (category, share) in zip(share_columns, category_shares.items()):
        column.metric(category, f"{share:.1f}%")

    highest_category = max(category_emissions, key=category_emissions.get)
    highest_value = category_emissions[highest_category]
    st.subheader("Highest estimated contributor")
    st.write(
        f"**{highest_category}** is currently the largest category "
        f"at **{highest_value:,.2f} kg CO₂e**."
    )
    recommendations = {
        "Home electricity": "Review your electricity use and look for practical ways to reduce unused lighting and standby power.",
        "Transport": "Compare public transit vs. private vehicle trips and combine errands to lower transport emissions.",
        "Selected food": "Review the selected food quantities. The estimate only covers the food products listed in this prototype.",
    }
    st.info(recommendations[highest_category])
else:
    st.info("Enter at least one activity amount above zero to see the breakdown.")
    highest_category = "No activity entered"

# Save & export
current_record = {
    "report_month": report_month,
    "transport_scope": transport_scope,
    "electricity_kwh": electricity_kwh,
    "electricity_kg_co2": electricity_emissions,
    "public_travel_mode": travel_mode if show_public else None,
    "public_travel_km": travel_km if show_public else 0.0,
    "public_transport_kg_co2": public_transport_emissions,
    "private_vehicle_name": private_vehicle_name if show_private else None,
    "private_vehicle_type": private_vehicle_type if show_private else None,
    "private_fuel_type": private_fuel_type if show_private else None,
    "private_km": private_km if show_private else 0.0,
    "private_transport_kg_co2e": private_transport_emissions,
    "transport_kg_co2e": transport_emissions,
    "food_kg_co2e": food_emissions,
    "total_kg_co2e": total_emissions,
    "highest_category": highest_category,
}

if st.button("Save or update this month", type="primary"):
    save_monthly_record(current_record)
    st.success(f"Monthly record saved for {report_month}.")

current_csv = pd.DataFrame([current_record]).to_csv(index=False).encode("utf-8")
st.download_button(
    "Download current month as CSV",
    data=current_csv,
    file_name=f"carbon_footprint_{report_month}.csv",
    mime="text/csv",
)

# ==========================================
# MONTHLY HISTORY AND TREND ANALYSIS
# ==========================================
st.divider()
st.header("Monthly History and Trend Analysis")

history = load_history()

if history.empty:
    st.info("Save monthly records to generate your trend analysis.")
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
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("ML-Based Carbon Forecast")
    if "total_kg_co2e" in history.columns and len(history) >= 3:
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
                "Month": list(range(1, len(forecast_history) + 1)) + [len(forecast_history) + 1],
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
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Save at least 3 monthly records to generate a preliminary forecast.")

st.divider()
st.header("Smart Transport Scenario Simulator")

if show_private and private_km > 0:
    st.subheader("Private Vehicle vs Public Bus")

    bus_factor = factor_value("intracity_bus")
    bus_emissions = private_km * bus_factor
    current_private_emissions = private_transport_emissions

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
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Enter private vehicle distance to use the transport scenario simulator.")
