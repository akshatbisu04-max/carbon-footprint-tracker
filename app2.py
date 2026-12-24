import plotly.express as px
import plotly.graph_objects as go
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
FACTORS_PATH = DATA_DIR / "emission_factors.csv"
MODEL_PATH = BASE_DIR / "emissions_model.pkl"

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

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background: #f5f8f6;
        border: 1px solid #e1eae4;
        padding: 16px;
        border-radius: 12px;
    }
    .small-note {
        color: #647067;
        font-size: 0.9rem;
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


def load_history():
    history_key = "monthly_history_records"
    if history_key not in st.session_state:
        st.session_state[history_key] = []
    return pd.DataFrame(st.session_state[history_key])


def save_monthly_record(record):
    history_key = "monthly_history_records"
    if history_key not in st.session_state:
        st.session_state[history_key] = []

    records = [
        saved
        for saved in st.session_state[history_key]
        if saved.get("report_month") != record["report_month"]
    ]
    records.append(record.copy())
    records.sort(key=lambda saved: saved["report_month"])
    st.session_state[history_key] = records


# Header
st.title("AI Carbon Footprint Tracker")
st.markdown(
    "Estimate the monthly footprint of selected activities, review the largest "
    "contributors, and track changes over time."
)
st.caption(
    "Educational estimate only. Results depend on the activity data and "
    "emission-factor assumptions shown below."
)

# Sidebar
with st.sidebar:
    st.header("Reporting period")
    report_date = st.date_input(
        "Select a date in the reporting month",
        value=date.today().replace(day=1),
    )
    report_month = report_date.strftime("%Y-%m")

    st.divider()
    st.subheader("Current coverage")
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
            default_eff = 15.0 if private_energy_source == "Fossil Fuel" else 15.0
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

# Results
st.divider()
st.header("Estimated monthly footprint")

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total estimate", f"{total_emissions:,.2f} kg CO₂e")
metric2.metric("Electricity", f"{electricity_emissions:,.2f} kg CO₂")
metric3.metric("Transport", f"{transport_emissions:,.2f} kg CO₂e")

if transport_scope == "Both":
    sub1, sub2 = st.columns(2)
    sub1.caption(f"Public transport subtotal: **{public_transport_emissions:,.2f} kg CO₂**")
    sub2.caption(f"Private transport subtotal: **{private_transport_emissions:,.2f} kg CO₂e**")

st.subheader("Category breakdown")
chart_data = pd.DataFrame(
    {
        "Category": list(category_emissions.keys()),
        "Estimated emissions (kg CO₂e)": list(category_emissions.values()),
    }
).set_index("Category")
st.bar_chart(chart_data)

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

# History
st.divider()
st.header("Monthly history and trend analysis")
history = load_history()
if history.empty:
    st.info("Save a monthly record to start building your history.")
else:
    display_columns = [
        "report_month",
        "transport_scope",
        "electricity_kg_co2",
        "public_transport_kg_co2",
        "private_transport_kg_co2e",
        "transport_kg_co2e",
        "food_kg_co2e",
        "total_kg_co2e",
        "highest_category",
    ]
    available_columns = [c for c in display_columns if c in history.columns]
    st.dataframe(history[available_columns], use_container_width=True, hide_index=True)

