import requests
from langchain_core.tools import tool
from .base import logger

# Weather code descriptions from WMO standard
_WMO_WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snowfall", 73: "Moderate snowfall", 75: "Heavy snowfall",
    77: "Snow grains", 80: "Slight rain showers", 81: "Moderate rain showers",
    82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail"
}

@tool
def get_weather(city: str) -> str:
    """Get current weather information for a city using the Open-Meteo API (free, no API key needed).
    
    Args:
        city: The name of the city to get weather for (e.g., 'London', 'New York', 'Tokyo').
        
    Returns:
        A formatted string with current weather conditions including temperature, humidity, wind speed, and description.
    """
    logger.info(f"Fetching weather for city: '{city}'")
    try:
        # Step 1: Geocode the city name to coordinates
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"
        geo_resp = requests.get(geo_url, params={"name": city, "count": 1, "language": "en", "format": "json"}, timeout=10)
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        
        if not geo_data.get("results"):
            return f"Could not find location for city: '{city}'. Please check the spelling and try again."
        
        location = geo_data["results"][0]
        lat = location["latitude"]
        lon = location["longitude"]
        display_name = location.get("name", city)
        country = location.get("country", "")
        
        # Step 2: Fetch current weather
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_resp = requests.get(weather_url, params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m,wind_direction_10m",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh"
        }, timeout=10)
        weather_resp.raise_for_status()
        weather_data = weather_resp.json()
        
        current = weather_data.get("current", {})
        temp = current.get("temperature_2m", "N/A")
        feels_like = current.get("apparent_temperature", "N/A")
        humidity = current.get("relative_humidity_2m", "N/A")
        wind_speed = current.get("wind_speed_10m", "N/A")
        wind_dir = current.get("wind_direction_10m", "N/A")
        weather_code = current.get("weather_code", -1)
        description = _WMO_WEATHER_CODES.get(weather_code, "Unknown")
        
        return (
            f"**Current Weather for {display_name}, {country}**\n"
            f"- Condition: {description}\n"
            f"- Temperature: {temp}°C (feels like {feels_like}°C)\n"
            f"- Humidity: {humidity}%\n"
            f"- Wind: {wind_speed} km/h (direction: {wind_dir}°)\n"
        )
        
    except requests.RequestException as e:
        logger.error(f"Weather API request error: {e}")
        return f"Error fetching weather data: {e}"
    except Exception as e:
        logger.error(f"Weather tool error: {e}")
        return f"Error getting weather for '{city}': {e}"
