"""NWS/NOAA weather data pipeline for temperature prediction.

Pulls forecast data from api.weather.gov (free, no API key needed).
Matches forecasts to Kalshi KXHIGH temperature markets.
Computes P(temp > threshold) using forecast + historical error distribution.

NWS forecast points for cities with Kalshi markets:
"""

import re
import math
import statistics
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests

from src.utils.db import get_db
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.weather")

# NWS forecast grid points for cities with Kalshi KXHIGH markets
# Format: (latitude, longitude, gridpoint_office, gridX, gridY)
CITY_STATIONS = {
    "NY": {"name": "New York (Central Park)", "lat": 40.7829, "lon": -73.9654,
           "station": "KNYC", "office": "OKX", "gridX": 33, "gridY": 37},
    "CHI": {"name": "Chicago (O'Hare)", "lat": 41.9742, "lon": -87.9073,
            "station": "KORD", "office": "LOT", "gridX": 65, "gridY": 76},
    "LA": {"name": "Los Angeles (Downtown)", "lat": 34.0522, "lon": -118.2437,
           "station": "KCQT", "office": "LOX", "gridX": 154, "gridY": 44},
    "HOU": {"name": "Houston (Hobby)", "lat": 29.6454, "lon": -95.2789,
            "station": "KHOU", "office": "HGX", "gridX": 65, "gridY": 97},
    "DAL": {"name": "Dallas (DFW)", "lat": 32.8998, "lon": -97.0403,
            "station": "KDFW", "office": "FWD", "gridX": 80, "gridY": 108},
    "DEN": {"name": "Denver", "lat": 39.8561, "lon": -104.6737,
            "station": "KDEN", "office": "BOU", "gridX": 62, "gridY": 60},
    "PHX": {"name": "Phoenix", "lat": 33.4484, "lon": -112.074,
            "station": "KPHX", "office": "PSR", "gridX": 159, "gridY": 57},
    "ATL": {"name": "Atlanta", "lat": 33.6407, "lon": -84.4277,
            "station": "KATL", "office": "FFC", "gridX": 52, "gridY": 88},
    "SF": {"name": "San Francisco", "lat": 37.7749, "lon": -122.4194,
           "station": "KSFO", "office": "MTR", "gridX": 85, "gridY": 105},
    "MIA": {"name": "Miami", "lat": 25.7617, "lon": -80.1918,
            "station": "KMIA", "office": "MFL", "gridX": 75, "gridY": 67},
}

# Kalshi series ticker -> city code mapping
SERIES_TO_CITY = {
    "KXHIGHNY": "NY",
    "KXHIGHCHI": "CHI",
    "KXHIGHLA": "LA",
    "KXHIGHHOU": "HOU",
    "KXHIGHDAL": "DAL",
    "KXHIGHDEN": "DEN",
    "KXHIGHPHX": "PHX",
    "KXHIGHATL": "ATL",
    "KXHIGHSF": "SF",
    "KXHIGHAMI": "MIA",
}

# Historical forecast error standard deviation by season (in °F)
# These are approximations — will be refined with actual data
FORECAST_ERROR_STDDEV = {
    "winter": 3.5,  # Dec-Feb: weather more volatile
    "spring": 4.0,  # Mar-May: transitional, less predictable
    "summer": 2.5,  # Jun-Aug: more stable
    "fall": 3.5,    # Sep-Nov: transitional
}


class WeatherPredictor:
    """Predicts temperature outcomes and computes edge vs Kalshi markets."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "(kalshi-weather-model, contact@example.com)",
            "Accept": "application/geo+json",
        })
        self._forecast_cache: dict[str, dict] = {}

    def get_forecast(self, city_code: str) -> Optional[dict]:
        """Get NWS forecast for a city. Returns forecast periods."""
        if city_code in self._forecast_cache:
            cached = self._forecast_cache[city_code]
            age = (datetime.now(timezone.utc) - cached["fetched_at"]).total_seconds()
            if age < 1800:  # Cache for 30 min
                return cached["data"]

        city = CITY_STATIONS.get(city_code)
        if not city:
            return None

        try:
            # Get gridpoint forecast
            url = f"https://api.weather.gov/gridpoints/{city['office']}/{city['gridX']},{city['gridY']}/forecast"
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            periods = data.get("properties", {}).get("periods", [])

            forecast = {
                "city": city_code,
                "city_name": city["name"],
                "periods": [],
                "fetched_at": datetime.now(timezone.utc),
            }

            for p in periods:
                forecast["periods"].append({
                    "name": p.get("name"),
                    "start_time": p.get("startTime"),
                    "end_time": p.get("endTime"),
                    "temperature": p.get("temperature"),
                    "temperature_unit": p.get("temperatureUnit"),
                    "is_daytime": p.get("isDaytime"),
                    "wind_speed": p.get("windSpeed"),
                    "short_forecast": p.get("shortForecast"),
                    "detailed_forecast": p.get("detailedForecast"),
                })

            self._forecast_cache[city_code] = {
                "data": forecast,
                "fetched_at": datetime.now(timezone.utc),
            }

            logger.info(
                f"Fetched forecast for {city['name']}: "
                f"{len(forecast['periods'])} periods"
            )
            return forecast

        except Exception as e:
            logger.warning(f"Failed to fetch forecast for {city_code}: {e}")
            return None

    def get_hourly_forecast(self, city_code: str) -> Optional[list[dict]]:
        """Get hourly forecast — more granular for same-day markets."""
        city = CITY_STATIONS.get(city_code)
        if not city:
            return None

        try:
            url = f"https://api.weather.gov/gridpoints/{city['office']}/{city['gridX']},{city['gridY']}/forecast/hourly"
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            periods = data.get("properties", {}).get("periods", [])

            return [{
                "start_time": p.get("startTime"),
                "temperature": p.get("temperature"),
                "temperature_unit": p.get("temperatureUnit"),
                "wind_speed": p.get("windSpeed"),
                "short_forecast": p.get("shortForecast"),
            } for p in periods]

        except Exception as e:
            logger.warning(f"Failed to fetch hourly forecast for {city_code}: {e}")
            return None

    def predict_high_temp(self, city_code: str, target_date: str) -> Optional[dict]:
        """Predict the high temperature for a city on a given date.

        Returns dict with:
            forecast_high: float (point estimate in °F)
            std_dev: float (uncertainty in °F)
            confidence_90: (low, high) tuple
            hours_ahead: float (how far in advance this forecast is)
        """
        forecast = self.get_forecast(city_code)
        if not forecast:
            return None

        # Find the daytime period matching target_date
        target = datetime.fromisoformat(target_date).date() if isinstance(target_date, str) else target_date

        daytime_temps = []
        for period in forecast["periods"]:
            if not period.get("is_daytime"):
                continue
            try:
                period_date = datetime.fromisoformat(
                    period["start_time"].replace("Z", "+00:00")
                ).date()
                if period_date == target:
                    daytime_temps.append(period["temperature"])
            except Exception:
                continue

        if not daytime_temps:
            # Try hourly forecast for better resolution
            hourly = self.get_hourly_forecast(city_code)
            if hourly:
                for h in hourly:
                    try:
                        h_date = datetime.fromisoformat(
                            h["start_time"].replace("Z", "+00:00")
                        ).date()
                        if h_date == target:
                            daytime_temps.append(h["temperature"])
                    except Exception:
                        continue

        if not daytime_temps:
            return None

        forecast_high = max(daytime_temps)
        now = datetime.now(timezone.utc)
        target_dt = datetime.combine(target, datetime.min.time()).replace(tzinfo=timezone.utc)
        hours_ahead = max(0, (target_dt - now).total_seconds() / 3600)

        # Uncertainty increases with forecast horizon
        season = _get_season(target.month)
        base_std = FORECAST_ERROR_STDDEV[season]

        # Scale uncertainty by forecast horizon
        # Day 0-1: base std, Day 2: 1.5x, Day 3+: 2x
        if hours_ahead < 24:
            std_dev = base_std * 0.7  # Same-day forecast is more accurate
        elif hours_ahead < 48:
            std_dev = base_std
        elif hours_ahead < 72:
            std_dev = base_std * 1.3
        else:
            std_dev = base_std * 1.8

        return {
            "forecast_high": forecast_high,
            "std_dev": std_dev,
            "confidence_90": (forecast_high - 1.645 * std_dev, forecast_high + 1.645 * std_dev),
            "hours_ahead": hours_ahead,
            "num_hourly_points": len(daytime_temps),
            "season": season,
        }

    def compute_probability(
        self,
        city_code: str,
        target_date: str,
        threshold: float,
    ) -> Optional[dict]:
        """Compute P(high temp > threshold) using forecast + error distribution.

        Uses a normal distribution centered on forecast with historical error std dev.
        This is the core prediction that compares against Kalshi market prices.
        """
        prediction = self.predict_high_temp(city_code, target_date)
        if not prediction:
            return None

        forecast_high = prediction["forecast_high"]
        std_dev = prediction["std_dev"]

        # P(temp > threshold) using normal CDF complement
        z_score = (threshold - forecast_high) / std_dev
        prob_above = _normal_cdf_complement(z_score)

        return {
            "probability": prob_above,
            "forecast_high": forecast_high,
            "threshold": threshold,
            "z_score": z_score,
            "std_dev": std_dev,
            "hours_ahead": prediction["hours_ahead"],
            "season": prediction["season"],
            "confidence_90": prediction["confidence_90"],
        }

    def score_weather_markets(self, markets: list[dict]) -> list[dict]:
        """Score a list of weather markets with model probabilities and edges.

        Args:
            markets: list of enriched market dicts from MarketScanner

        Returns list of scored markets with model_prob and edge fields.
        """
        scored = []

        for market in markets:
            if market.get("category") != "weather":
                continue

            series = market.get("series", "")
            city_code = SERIES_TO_CITY.get(series)
            if not city_code:
                continue

            # Extract threshold from title
            strike = market.get("strike")
            if strike is None:
                strike = self._parse_threshold(market.get("title", ""))
            if strike is None:
                continue

            # Extract target date from ticker or close_time
            target_date = self._parse_target_date(market)
            if not target_date:
                continue

            # Get model probability
            result = self.compute_probability(city_code, target_date, strike)
            if not result:
                continue

            model_prob = result["probability"]
            market_price = market.get("yes_bid", 0)
            no_price = market.get("no_bid", 0)

            # YES side edge (model thinks it's more likely than market)
            yes_edge = model_prob - market_price if market_price > 0 else 0

            # NO side edge (model thinks it's less likely than market)
            no_model_prob = 1.0 - model_prob
            no_edge = no_model_prob - no_price if no_price > 0 else 0

            scored.append({
                **market,
                "model_prob": model_prob,
                "forecast_high": result["forecast_high"],
                "threshold": strike,
                "z_score": result["z_score"],
                "std_dev": result["std_dev"],
                "hours_ahead": result["hours_ahead"],
                "yes_edge": yes_edge,
                "no_edge": no_edge,
                "best_side": "yes" if yes_edge > no_edge else "no",
                "best_edge": max(yes_edge, no_edge),
            })

        # Sort by absolute edge
        scored.sort(key=lambda x: x["best_edge"], reverse=True)
        return scored

    def _parse_threshold(self, title: str) -> Optional[float]:
        """Parse temperature threshold from market title."""
        match = re.search(r"[>≥](\d+\.?\d*)°", title)
        if match:
            return float(match.group(1))
        match = re.search(r"above (\d+\.?\d*)°", title, re.IGNORECASE)
        if match:
            return float(match.group(1))
        return None

    def _parse_target_date(self, market: dict) -> Optional[str]:
        """Extract target date from market ticker or title."""
        ticker = market.get("ticker", "")
        # Kalshi weather tickers: KXHIGHNY-26MAR30-T69
        # Format: series-YYMMMdd-Tthreshold
        match = re.search(r"-(\d{2})([A-Z]{3})(\d{1,2})-", ticker)
        if match:
            year = 2000 + int(match.group(1))
            month_str = match.group(2)
            day = int(match.group(3))
            months = {
                "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
                "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
            }
            month = months.get(month_str)
            if month:
                return f"{year}-{month:02d}-{day:02d}"

        # Fallback: use close_time date
        close = market.get("close_time")
        if close:
            try:
                dt = datetime.fromisoformat(close.replace("Z", "+00:00"))
                return dt.strftime("%Y-%m-%d")
            except Exception:
                pass
        return None


def _get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    elif month in (3, 4, 5):
        return "spring"
    elif month in (6, 7, 8):
        return "summer"
    else:
        return "fall"


def _normal_cdf_complement(z: float) -> float:
    """P(Z > z) for standard normal. Uses Abramowitz-Stegun approximation."""
    # For very large/small z, return boundary values
    if z > 6:
        return 0.0
    if z < -6:
        return 1.0

    # Standard normal CDF approximation
    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    d = 0.3989422804014327  # 1/sqrt(2*pi)
    p = d * math.exp(-z * z / 2.0) * (
        t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    )

    if z > 0:
        return p
    else:
        return 1.0 - p


# Store weather forecasts for tracking accuracy over time
def store_forecast(city_code: str, target_date: str, forecast_high: float, std_dev: float):
    """Store a forecast for later accuracy evaluation."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS weather_forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                city_code TEXT NOT NULL,
                target_date DATE NOT NULL,
                forecast_ts DATETIME NOT NULL,
                forecast_high REAL NOT NULL,
                std_dev REAL NOT NULL,
                actual_high REAL,
                forecast_error REAL
            )
        """)
        conn.execute(
            """INSERT INTO weather_forecasts
               (city_code, target_date, forecast_ts, forecast_high, std_dev)
               VALUES (?, ?, ?, ?, ?)""",
            (city_code, target_date, datetime.now(timezone.utc).isoformat(),
             forecast_high, std_dev),
        )
