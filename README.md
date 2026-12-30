# AI Carbon Footprint Tracker

> A Streamlit-based application designed to help individuals estimate,
> understand, and reduce their everyday carbon footprint.

## 1. Project Overview

The **AI Carbon Footprint Tracker** is a web application that helps
users estimate the greenhouse-gas emissions associated with their daily
activities. It organizes activity data into categories, applies emission
factors, and presents the estimated carbon footprint in an
easy-to-understand format.

The project aims to turn everyday information---such as food choices,
travel, and energy use---into useful insights that can encourage more
sustainable habits.

**Note:** The current project uses a data-driven calculation approach.
AI-powered recommendations and other advanced features can be added as
future enhancements. The term "AI" in the project title should not be
taken to mean that every calculation is currently performed by an AI
model.

## 2. Problem Statement

Many people are aware of climate change but do not know how their
everyday choices contribute to greenhouse-gas emissions.
Carbon-footprint calculations can be difficult to understand when
information and emission factors are scattered across different sources.

This project addresses that problem by providing a simple interface
where users can enter activity information and receive an estimated
carbon-footprint result.

## 3. Project Objectives

-   Estimate an individual's carbon footprint using activity data and
    emission factors.
-   Present results in a clear and understandable format.
-   Help users identify activities that contribute to their emissions.
-   Encourage practical, environmentally responsible habits.
-   Provide a foundation for future AI-based analysis and personalized
    recommendations.

## 4. Technologies Used

  Technology       Purpose
  ---------------- -------------------------------------------------
  Python           Main programming language and application logic
  Streamlit        Web interface and interactive dashboard
  Pandas           Loading, processing, and analyzing tabular data
  CSV              Storing emission-factor data
  Git and GitHub   Version control and team collaboration

## 5. How the Application Works

1.  **User input:** The user enters information about selected daily
    activities.
2.  **Data processing:** Python and Pandas validate and process the
    entered values.
3.  **Emission-factor lookup:** The application retrieves the relevant
    factor from the emission-factor dataset.
4.  **Calculation:** Activity data is multiplied by the corresponding
    emission factor.
5.  **Result presentation:** The estimated emissions are displayed
    through the Streamlit interface.
6.  **Awareness:** The result helps the user understand which activities
    may have a higher environmental impact.

### Basic calculation

For an activity with a known emission factor:

`Estimated emissions (kg CO₂e) = Activity amount × Emission factor`

For multiple activities:

`Total footprint (kg CO₂e) = Sum of estimated emissions for all activities`

The unit and time period of the activity amount must match the unit used
by the corresponding emission factor.

## 6. Main Application Components

### 6.1 Emission-factor dataset

The application uses a CSV file named `emission_factors.csv` stored in
the `data` directory. This dataset supplies the factors used in
calculations.

Emission factors should be documented with their units, source,
geography, and publication or update date. Values should not be treated
as universal because they can vary by location, energy mix, technology,
and methodology.

### 6.2 Food and lifestyle information

Food-related inputs can be used to estimate emissions associated with
selected consumption habits. Any conversion assumptions used by the
application should be clearly documented and checked against a reliable
source.

### 6.3 Personal vehicles --- proposed enhancement

A useful extension is a **Personal Vehicles** category with the
following options:

-   **Vehicle type:** Scooter, Bike, or Car.
-   **Fuel type:** Fossil fuel or Electricity.
-   **Activity input:** Distance travelled, preferably in kilometres.
-   **Calculation:** Distance travelled multiplied by the appropriate
    emission factor.

For fossil-fuel vehicles, the factor may depend on vehicle type and
fuel. For electric vehicles, the estimate should use an electricity
emission factor appropriate to the relevant location and period.

This section should be described as a planned or implemented feature
according to the actual version of the code.

## 7. Algorithms and Methodology

The main calculation method is an **emission-factor-based estimation
algorithm**.

-   **Input validation:** Checks that user-entered values are valid and
    non-negative.
-   **Data lookup:** Finds the appropriate emission factor for each
    activity.
-   **Arithmetic calculation:** Multiplies activity quantities by their
    emission factors.
-   **Aggregation:** Adds category-level estimates to calculate the
    total.
-   **Data presentation:** Displays results and comparisons in the
    dashboard.

Pandas is used for data handling and processing. It is a Python
data-analysis library, not an AI model.

## 8. Expected Output

The application is intended to show:

-   Estimated carbon emissions for the activities entered.
-   Category-wise emission estimates.
-   Total estimated carbon footprint.
-   Visual summaries that help users interpret their results.

The exact screens and metrics depend on the features implemented in the
current source code.

## 9. Project Structure

A suggested project structure is:

``` text
AI-Carbon-Footprint-Tracker/
│
├── app.py
├── data/
│   └── emission_factors.csv
├── requirements.txt
└── README.md
```

Additional modules, datasets, or assets may be added as the application
grows.

## 10. Installation and Execution

### Prerequisites

-   Python 3.9 or later (use the version supported by the project's
    dependencies).
-   pip package manager.
-   Git, if cloning the repository.

### Steps

1.  Clone or download the project repository.
2.  Open a terminal in the project directory.
3.  Install the required packages:

``` bash
pip install streamlit pandas
```

4.  Run the application:

``` bash
streamlit run app.py
```

5.  Open the local URL shown in the terminal.

If the project has a `requirements.txt` file, install dependencies with
`pip install -r requirements.txt` instead.

## 11. Testing and Validation

The following checks are recommended:

-   Test each input category with valid values.
-   Confirm that zero activity produces zero emissions.
-   Check that negative or invalid values are rejected.
-   Verify that the correct emission factor is selected.
-   Test calculations manually using sample values.
-   Check that missing or incorrectly formatted dataset entries are
    handled safely.
-   Confirm that category totals add up to the displayed overall total.

## 12. Limitations

-   Results are estimates, not direct measurements of an individual's
    complete environmental impact.
-   Accuracy depends on the quality and relevance of the emission-factor
    dataset.
-   Different locations and calculation methodologies can produce
    different estimates.
-   Incomplete user inputs can reduce the reliability of results.
-   AI-based prediction or recommendation features require additional
    design, data, implementation, and evaluation.

## 13. Future Enhancements

1.  Add the Personal Vehicles category for scooters, bikes, and cars.
2.  Support fossil-fuel and electric vehicle calculations.
3.  Add personalized suggestions based on users' highest-emission
    activities.
4.  Include historical records and monthly or yearly comparisons.
5.  Add charts for category-wise and time-based analysis.
6.  Allow users to export their reports.
7.  Improve emission-factor documentation with trusted references and
    regular updates.
8.  Explore machine-learning methods for pattern analysis, after
    collecting suitable data and evaluating model performance.

## 14. Environmental Relevance

The project supports awareness of responsible consumption and climate
action. It can help users reflect on everyday decisions and explore ways
to reduce their environmental impact. It is relevant to the United
Nations Sustainable Development Goals, particularly:

-   **SDG 12 --- Responsible Consumption and Production**
-   **SDG 13 --- Climate Action**

The application is an awareness and estimation tool; it does not
independently verify or certify emissions reductions.

## 15. Conclusion

The AI Carbon Footprint Tracker provides a practical way to estimate
emissions from selected everyday activities. By combining Python,
Streamlit, Pandas, and an emission-factor dataset, the project makes
carbon-footprint information more accessible. With reliable data,
careful testing, and future enhancements such as personalized
recommendations and vehicle-emission tracking, it can develop into a
more comprehensive sustainability-support application.

## 16. References and Data Sources

Use credible and up-to-date sources when selecting emission factors.
Potential references include:

-   [IPCC --- Intergovernmental Panel on Climate
    Change](https://www.ipcc.ch/)
-   [United Nations --- Sustainable Development
    Goals](https://sdgs.un.org/goals)
-   [GHG Protocol](https://ghgprotocol.org/)
-   [Our World in Data --- CO₂ and Greenhouse Gas
    Emissions](https://ourworldindata.org/co2-and-greenhouse-gas-emissions)

Record the exact source, year, geography, and units for each factor used
in `emission_factors.csv`.
