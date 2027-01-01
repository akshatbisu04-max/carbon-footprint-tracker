```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)


def generate_recommendation(emission_data):

    """
    Generate personalized carbon reduction recommendations
    using Google Gemini AI.
    """

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is missing.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""
    You are an expert AI Sustainability Advisor.

    Analyze the following monthly carbon footprint data.

    ELECTRICITY:
    {emission_data['electricity']:.2f} kg CO2e

    TRANSPORT:
    {emission_data['transport']:.2f} kg CO2e

    FOOD:
    {emission_data['food']:.2f} kg CO2e

    TOTAL EMISSIONS:
    {emission_data['total']:.2f} kg CO2e

    Highest emission category:
    {emission_data['highest_category']}

    Your responsibilities:

    1. Identify the highest emission contributor.
    2. Calculate the percentage contribution of each category.
    3. Explain the user's emission pattern.
    4. Generate 5 personalized and practical recommendations.
    5. Prioritize recommendations for the highest emission category.
    6. Suggest realistic carbon reduction opportunities.
    7. Avoid unsupported claims or invented emission statistics.

    IMPORTANT:
    - Use simple English.
    - Make recommendations specific to the supplied data.
    - Do not repeat generic sustainability advice.
    - Keep the response concise and structured.

    Format:

    ## Carbon Footprint Analysis

    ## Major Emission Contributor

    ## Personalized AI Recommendations

    ## Suggested Reduction Strategy
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.4,
            max_output_tokens=800
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text
```
