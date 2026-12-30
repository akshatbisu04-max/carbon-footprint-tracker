import os
import json
from dotenv import load_dotenv

# Load .env from the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def _fallback(record):
    sources = {
        "Transportation": float(record.get("transport_emissions", 0)),
        "Electricity": float(record.get("electricity_emissions", 0)),
        "LPG": float(record.get("lpg_emissions", 0)),
        "Food": float(record.get("food_emissions", 0)),
        "Waste": float(record.get("waste_emissions", 0))
    }

    highest = max(sources, key=sources.get)

    advice = {
        "Transportation": (
            "Review short trips",
            "Combine errands and use shared or public transport when practical."
        ),
        "Electricity": (
            "Reduce electricity demand",
            "Switch off unused devices and check high-consumption appliances."
        ),
        "LPG": (
            "Use cooking fuel efficiently",
            "Use covered pans where suitable and avoid unnecessary heating."
        ),
        "Food": (
            "Choose lower-impact meals",
            "Include more plant-based meals and reduce avoidable food waste."
        ),
        "Waste": (
            "Prevent and separate waste",
            "Reuse items, compost suitable organic waste and segregate recyclables."
        )
    }

    title, description = advice[highest]

    return {
        "highest_source": highest,
        "suggestions": [
            {"title": title, "description": description},
            {
                "title": "Track one habit this week",
                "description": "Compare your next footprint calculation with this one."
            },
            {
                "title": "Keep improving gradually",
                "description": "Focus first on your largest emission source."
            }
        ],
        "provider": "Local recommendation engine"
    }


def generate_recommendation(record):

    fallback = _fallback(record)

    key = os.getenv("GEMINI_API_KEY")

    if not key:
        print("Gemini Error: API key not found in .env")
        return fallback

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)

        data = {
            k: record.get(k, 0)
            for k in [
                "transport_emissions",
                "electricity_emissions",
                "lpg_emissions",
                "food_emissions",
                "waste_emissions",
                "total_emissions"
            ]
        }

        prompt = f"""
        You are a sustainability recommendation assistant.

        Analyze these monthly carbon emissions in kg CO2e:

        {json.dumps(data)}

        Return exactly three practical, personalized recommendations.

        Return valid JSON in this format:
        {{
            "highest_source": "Electricity",
            "suggestions": [
                {{
                    "title": "Recommendation title",
                    "description": "Practical recommendation"
                }}
            ]
        }}

        Do not invent measurements.
        """

        response = client.models.generate_content(
            model=os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite"
            ),
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3
            )
        )

        result = json.loads(response.text)

        suggestions = result.get("suggestions")

        if not isinstance(suggestions, list) or len(suggestions) != 3:
            raise ValueError("Expected exactly three suggestions")

        for suggestion in suggestions:
            if not isinstance(suggestion, dict):
                raise ValueError("Invalid suggestion")

            if not suggestion.get("title") or not suggestion.get("description"):
                raise ValueError("Suggestion title or description missing")

        result["provider"] = "Google Gemini"

        print("Gemini recommendations generated successfully.")

        return result

    except Exception as error:

        print("GEMINI API ERROR:", repr(error))

        return fallback