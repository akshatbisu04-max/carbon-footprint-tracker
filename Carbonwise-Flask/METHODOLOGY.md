# Carbonwise – Calculation Methodology and Limitations

## 1. Project Overview

Carbonwise estimates simplified monthly carbon dioxide equivalent (CO₂e) emissions based on users' lifestyle activities.

The application considers five major emission categories:

- Transportation
- Electricity
- LPG consumption
- Food preferences
- Household waste

The application provides estimated emissions, machine learning-based activity clustering, historical comparisons and AI-generated sustainability recommendations.

These calculations are estimates and do not represent a verified personal carbon audit.

## 2. Calculation Methodology

All emission values are expressed in kilograms of CO₂ equivalent (kg CO₂e).

### 2.1 Transportation

Users enter their weekly passenger travel distance.

The weekly distance is converted into an average monthly distance using 4.345 weeks per month.

Formula:

Monthly Transportation Emissions = Weekly Distance × 4.345 × Transport Emission Factor

| Transport Mode | Emission Factor (kg CO₂e/passenger-km) |
|---|---:|
| Car | 0.192 |
| Motorcycle | 0.103 |
| Bus | 0.105 |
| Train | 0.041 |
| Bicycle | 0 |
| Walking | 0 |

These are illustrative configurable default factors and require validation against an approved reference source.

### 2.2 Electricity Consumption

Monthly electricity consumption is entered in kilowatt-hours (kWh).

Formula:

Electricity Emissions = Monthly Electricity Consumption × 0.727

Emission factor: 0.727 kg CO₂e/kWh.

This is an illustrative grid emission factor and should be validated against the applicable Indian electricity-grid reference.

### 2.3 LPG Consumption

Monthly LPG consumption is entered in kilograms.

Formula:

LPG Emissions = Monthly LPG Consumption × 2.99

Emission factor: 2.99 kg CO₂e/kg LPG.

This is a simplified illustrative factor. The methodology should specify whether it represents combustion emissions only.

### 2.4 Food Consumption

Food emissions are estimated using simplified monthly diet-category assumptions.

| Food Category | Monthly Emissions (kg CO₂e) |
|---|---:|
| Vegan | 50 |
| Vegetarian | 70 |
| Non-vegetarian | 100 |

These values are category-level proxies, not measurements of individual meals or actual food quantities.

### 2.5 Household Waste

Users enter their weekly mixed household waste quantity in kilograms.

Formula:

Monthly Waste Emissions = Weekly Waste × 4.345 × 0.50

Emission factor: 0.50 kg CO₂e/kg mixed waste.

This simplified estimate does not distinguish between landfill, recycling, composting or different waste materials.

## 3. Total Carbon Footprint

The total estimated monthly carbon footprint is calculated by adding emissions from all five categories.

Total Monthly CO₂e = Transportation + Electricity + LPG + Food + Waste

All category values are rounded to two decimal places before calculating the displayed total.
## 4. Machine Learning Methodology

Carbonwise uses the K-Means clustering algorithm to group users according to similarities in their lifestyle activity patterns.

### 4.1 Input Features

The model uses five numerical features:

1. Monthly transportation distance (km).
2. Monthly electricity consumption (kWh).
3. Monthly LPG consumption (kg).
4. Food preference index.
5. Weekly household waste quantity (kg).

Food preferences are encoded numerically:

| Food Category | Encoded Value |
|---|---:|
| Vegan | 1 |
| Vegetarian | 2 |
| Non-vegetarian | 3 |

### 4.2 Data Preprocessing

StandardScaler is applied to standardize the numerical input features before clustering.

Weekly transportation distance is converted into average monthly distance using 4.345 weeks per month.

### 4.3 K-Means Configuration

The model uses the following parameters:

- Algorithm: K-Means
- Number of clusters: 3
- Random state: 42
- Number of initializations: 10
- Training samples: 360 synthetic records

### 4.4 Training Dataset

When model artifacts are unavailable, the application generates a synthetic dataset using three predefined activity-profile centres with random variation.

The generated dataset is used to train the K-Means model.

Therefore, the current model demonstrates clustering functionality using synthetic data rather than validated real-world lifestyle observations.

### 4.5 Prediction and Interpretation

The trained model predicts a cluster identifier for each user's activity profile.

The application provides descriptive labels for the predicted clusters.

Cluster identifiers are arbitrary numerical group labels and should not be interpreted as verified carbon grades or environmental ratings.

## 5. Historical Analytics and Baseline

Carbonwise stores users' previous carbon footprint calculations.

The personal baseline is calculated as the arithmetic mean of a user's previous saved total-emission records, excluding the newest record.

This baseline allows users to compare their latest estimated footprint with their own historical activity.

It is not a national or global average.

## 6. Emission Spike Detection

The application checks whether the latest estimated footprint exceeds the personal historical baseline by more than 20%.

Formula:

Percentage Change = ((Latest Emissions − Baseline) / Baseline) × 100

An alert is displayed when the increase exceeds 20%.

This is a simple threshold-based project analytics feature, not a statistical anomaly detection model.

## 7. Generative AI Recommendations

Carbonwise integrates Google Gemini to generate practical sustainability recommendations.

The AI receives the user's calculated emission breakdown and identifies the largest emission source.

It generates three concise suggestions intended to help users reduce their estimated environmental impact.

A local recommendation engine provides fallback suggestions when the Gemini API is unavailable.

AI-generated recommendations are informational and should be reviewed for practicality and accuracy.

## 8. Limitations

1. Emission factors are illustrative defaults and require validation against recognised references.
2. Food emissions are based on fixed diet-category assumptions.
3. Waste calculations use a simplified mixed-waste factor.
4. Transportation estimates do not account for vehicle occupancy, fuel type or vehicle efficiency.
5. Electricity emissions depend on the applicable grid emission factor.
6. K-Means clusters represent similarities in activity data, not environmental performance.
7. Historical comparisons depend on the availability and consistency of saved user records.
8. Gemini recommendations may vary and should not be treated as verified scientific assessments.

## 9. Conclusion

Carbonwise demonstrates how carbon estimation, machine learning, historical analytics and generative AI can be integrated into a web-based sustainability application.

The system aims to increase awareness of lifestyle-related emissions and encourage users to make informed, practical environmental improvements.