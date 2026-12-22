"""
config.py — Application-wide constants and lookup data.

Pure data module with zero external dependencies. Importable by any module
without triggering Streamlit initialization or heavy ML imports.
"""
from __future__ import annotations

from typing import Dict, Tuple

# ─── Airlines ────────────────────────────────────────────────
# Exactly the 15 operating carriers in the 2024 BTS training data. Regional
# carriers fly under a major airline's brand but have their own delay rates.
AIRLINES: Dict[str, str] = {
    "AA": "American Airlines",  "DL": "Delta Air Lines",
    "UA": "United Airlines",    "WN": "Southwest Airlines",
    "B6": "JetBlue Airways",    "AS": "Alaska Airlines",
    "NK": "Spirit Airlines",    "F9": "Frontier Airlines",
    "G4": "Allegiant Air",      "HA": "Hawaiian Airlines",
    "9E": "Endeavor Air (Delta Connection)",
    "MQ": "Envoy Air (American Eagle)",
    "OH": "PSA Airlines (American Eagle)",
    "OO": "SkyWest Airlines (regional)",
    "YX": "Republic Airways (regional)",
}

# ─── Airports ────────────────────────────────────────────────
AIRPORTS: Dict[str, str] = {
    "ATL": "Atlanta (ATL)",           "AUS": "Austin (AUS)",
    "BNA": "Nashville (BNA)",         "BOS": "Boston (BOS)",
    "CLT": "Charlotte (CLT)",         "DEN": "Denver (DEN)",
    "DFW": "Dallas/Fort Worth (DFW)", "DTW": "Detroit (DTW)",
    "EWR": "Newark (EWR)",           "HNL": "Honolulu (HNL)",
    "IAH": "Houston (IAH)",          "JFK": "New York JFK (JFK)",
    "LAS": "Las Vegas (LAS)",        "LAX": "Los Angeles (LAX)",
    "LGA": "New York LaGuardia (LGA)","MCO": "Orlando (MCO)",
    "MDW": "Chicago Midway (MDW)",    "MIA": "Miami (MIA)",
    "MSP": "Minneapolis (MSP)",       "MSY": "New Orleans (MSY)",
    "ORD": "Chicago O'Hare (ORD)",    "PDX": "Portland (PDX)",
    "PHL": "Philadelphia (PHL)",      "PHX": "Phoenix (PHX)",
    "SAN": "San Diego (SAN)",         "SEA": "Seattle (SEA)",
    "SFO": "San Francisco (SFO)",     "SLC": "Salt Lake City (SLC)",
    "STL": "St. Louis (STL)",         "TPA": "Tampa (TPA)",
}

# ─── Feature Name Translation ────────────────────────────────
FEATURE_DISPLAY: Dict[str, str] = {
    "departure_minute":          "Departure time",
    "arrival_minute":            "Arrival time",
    "day_of_week":               "Day of week",
    "month":                     "Month",
    "is_near_holiday":           "Holiday proximity",
    "distance_miles":            "Flight distance",
    "scheduled_minutes":         "Scheduled duration",
    "origin_hourly_flights":     "Origin airport traffic",
    "dest_hourly_flights":       "Destination airport traffic",
    "airline_delay_rate":        "Airline delay history",
    "origin_delay_rate":         "Origin airport history",
    "dest_delay_rate":           "Destination airport history",
    "route_delay_rate":          "Route delay history",
    "aircraft_delay_rate":       "Aircraft history",
    "origin_hour_delay_rate":    "Origin at this hour",
    "dest_hour_delay_rate":      "Destination at this hour",
    "airline_hour_delay_rate":   "Airline at this hour",
    "airline_origin_delay_rate": "Airline at origin airport",
    "airline_route_delay_rate":  "Airline on this route",
    # Weather model only
    "origin_temp_f": "Origin temperature",
    "origin_wind_kt": "Origin wind",
    "origin_gust_kt": "Origin wind gusts",
    "origin_thunder_pct": "Origin thunderstorms",
    "origin_precip_pct": "Origin rain or snow chance",
    "origin_precip_in": "Origin rain amount",
    "origin_snow_in": "Origin snow",
    "origin_ceiling_100ft": "Origin cloud height",
    "origin_low_ceiling_pct": "Origin low cloud",
    "origin_low_visibility_pct": "Origin poor visibility",
    "dest_temp_f": "Destination temperature",
    "dest_wind_kt": "Destination wind",
    "dest_gust_kt": "Destination wind gusts",
    "dest_thunder_pct": "Destination thunderstorms",
    "dest_precip_pct": "Destination rain or snow chance",
    "dest_precip_in": "Destination rain amount",
    "dest_snow_in": "Destination snow",
    "dest_ceiling_100ft": "Destination cloud height",
    "dest_low_ceiling_pct": "Destination low cloud",
    "dest_low_visibility_pct": "Destination poor visibility",
    "airline_network_gust_kt": "Airline network wind gusts",
    "airline_network_thunder_pct": "Airline network thunderstorms",
    "airline_network_low_ceiling_pct": "Airline network low cloud",
    "airline_network_snow_in": "Airline network snow",
}

# ─── Airline Visual Branding (actual boarding-pass colour schemes) ──
AIRLINE_BRANDS: Dict[str, Dict[str, str]] = {
    "AA": {"color": "#0078D2", "color2": "#B31B1B", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/AA.png"},
    "DL": {"color": "#003366", "color2": "#E3132C", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/DL.png"},
    "UA": {"color": "#002244", "color2": "#00385F", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/UA.png"},
    "WN": {"color": "#304CB2", "color2": "#D5152E", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/WN.png"},
    "B6": {"color": "#003DA5", "color2": "#0033A0", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/B6.png"},
    "AS": {"color": "#00385F", "color2": "#01426A", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/AS.png"},
    "NK": {"color": "#FFE500", "color2": "#FFC72C", "text": "#1a1a1a",
            "logo": "https://images.kiwi.com/airlines/64/NK.png"},
    "F9": {"color": "#248168", "color2": "#00703C", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/F9.png"},
    "G4": {"color": "#F48120", "color2": "#01579B", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/G4.png"},
    "HA": {"color": "#4B2D89", "color2": "#CE0C88", "text": "#fff",
            "logo": "https://images.kiwi.com/airlines/64/HA.png"},
}
_DEFAULT_BRAND: Dict[str, str] = {
    "color": "#38bdf8", "color2": "#1e3a5f", "text": "#fff", "logo": ""
}

# ─── Pre-computed Route Distances (miles) ────────────────────
_ROUTE_DISTANCES: Dict[frozenset, float] = {
    frozenset({"JFK","LAX"}):2475, frozenset({"JFK","SFO"}):2586,
    frozenset({"JFK","ORD"}):740,  frozenset({"JFK","MIA"}):1089,
    frozenset({"JFK","BOS"}):187,  frozenset({"JFK","ATL"}):760,
    frozenset({"JFK","DFW"}):1391, frozenset({"JFK","SEA"}):2422,
    frozenset({"JFK","DEN"}):1626, frozenset({"JFK","LAS"}):2243,
    frozenset({"LAX","SFO"}):337,  frozenset({"LAX","ORD"}):1745,
    frozenset({"LAX","MIA"}):2342, frozenset({"LAX","ATL"}):1946,
    frozenset({"LAX","DFW"}):1235, frozenset({"LAX","SEA"}):954,
    frozenset({"LAX","DEN"}):862,  frozenset({"LAX","LAS"}):236,
    frozenset({"LAX","PHX"}):370,  frozenset({"ORD","ATL"}):606,
    frozenset({"ORD","DFW"}):802,  frozenset({"ORD","MIA"}):1197,
    frozenset({"ORD","SEA"}):1720, frozenset({"ORD","DEN"}):920,
    frozenset({"ORD","BOS"}):867,  frozenset({"ATL","DFW"}):732,
    frozenset({"ATL","MIA"}):661,  frozenset({"ATL","BOS"}):946,
    frozenset({"ATL","SEA"}):2182, frozenset({"DFW","MIA"}):1121,
    frozenset({"DFW","SEA"}):1660, frozenset({"DFW","DEN"}):641,
    frozenset({"DFW","LAS"}):1055, frozenset({"DFW","PHX"}):868,
    frozenset({"SFO","SEA"}):679,  frozenset({"SFO","DEN"}):967,
    frozenset({"SFO","LAS"}):414,  frozenset({"SFO","PHX"}):651,
    frozenset({"SEA","DEN"}):1024, frozenset({"SEA","LAS"}):867,
    frozenset({"DEN","LAS"}):598,  frozenset({"DEN","PHX"}):586,
    frozenset({"LAS","PHX"}):256,  frozenset({"MIA","BOS"}):1258,
    frozenset({"BOS","ORD"}):867,
}

# ─── Airport Coordinates ─────────────────────────────────────
_AIRPORT_COORDS: Dict[str, Tuple[float, float]] = {
    "ATL":(33.64,-84.43),  "BOS":(42.37,-71.01),  "CLT":(35.21,-80.94),
    "DEN":(39.86,-104.67), "DFW":(32.90,-97.04),  "DTW":(42.21,-83.35),
    "EWR":(40.69,-74.17),  "IAH":(29.99,-95.34),  "JFK":(40.64,-73.78),
    "LAX":(33.94,-118.41), "LAS":(36.08,-115.15), "LGA":(40.78,-73.87),
    "MCO":(28.43,-81.31),  "MDW":(41.79,-87.75),  "MIA":(25.80,-80.29),
    "MSP":(44.88,-93.22),  "ORD":(41.97,-87.91),  "PDX":(45.59,-122.60),
    "PHL":(39.87,-75.24),  "PHX":(33.44,-112.01), "SAN":(32.73,-117.19),
    "SEA":(47.45,-122.31), "SFO":(37.62,-122.38), "SLC":(40.79,-111.98),
    "STL":(38.75,-90.37),  "TPA":(27.98,-82.53),  "AUS":(30.20,-97.67),
    "BNA":(36.12,-86.68),  "HNL":(21.32,-157.92), "MSY":(29.99,-90.26),
}
