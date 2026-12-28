"""Transparent, simplified monthly CO2e estimator. Factors are illustrative defaults; see METHODOLOGY.md."""
import math
WEEKS_PER_MONTH = 4.345
ELECTRICITY_FACTOR = 0.727       # kg CO2e / kWh (illustrative grid factor)
LPG_FACTOR = 2.99                # kg CO2e / kg LPG (illustrative)
TRANSPORT_FACTORS = {
    'car': 0.192, 'bike': 0.103, 'motorcycle': 0.103,
    'bus': 0.105, 'train': 0.041, 'cycle': 0.0, 'bicycle': 0.0, 'walk': 0.0
} # kg CO2e / passenger-km, illustrative
FOOD_MONTHLY_FACTORS = {'vegan': 50.0, 'vegetarian': 70.0, 'non_vegetarian': 100.0}
WASTE_FACTOR = 0.50               # kg CO2e / kg mixed waste, simplified estimate

def calculate_emissions(distance, transport, electricity, lpg, food, waste):
    transport = transport.strip().lower()
    food = food.strip().lower()

    if transport not in TRANSPORT_FACTORS:
        raise ValueError('Choose a supported transport mode.')

    if food not in FOOD_MONTHLY_FACTORS:
        raise ValueError('Choose a supported food preference.')

    vals = (distance, electricity, lpg, waste)
    if any(v < 0 for v in vals):
        raise ValueError('Activity values cannot be negative.')

    parts = {
        'transport_emissions': distance * WEEKS_PER_MONTH * TRANSPORT_FACTORS[transport],
        'electricity_emissions': electricity * ELECTRICITY_FACTOR,
        'lpg_emissions': lpg * LPG_FACTOR,
        'food_emissions': FOOD_MONTHLY_FACTORS[food],
        'waste_emissions': waste * WEEKS_PER_MONTH * WASTE_FACTOR,
    }
    parts = {k: round(v, 2) for k, v in parts.items()}
    parts['total_emissions'] = round(sum(parts.values()), 2)
    # Backward-compatible keys used by older page snippets.
    parts.update(transport=parts['transport_emissions'], electricity=parts['electricity_emissions'],
                 lpg=parts['lpg_emissions'], food=parts['food_emissions'], waste=parts['waste_emissions'],
                 total=parts['total_emissions'])
    return parts
