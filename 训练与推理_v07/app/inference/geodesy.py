import math
from dataclasses import dataclass

WGS84_A = 6378137.0  # semi-major axis

@dataclass
class LLA:
    lat: float
    lon: float
    alt: float

@dataclass
class ENU:
    e: float
    n: float
    u: float

def meters_per_deg_lat(lat_deg: float) -> float:
    # approximate
    lat = math.radians(lat_deg)
    return 111132.92 - 559.82*math.cos(2*lat) + 1.175*math.cos(4*lat)

def meters_per_deg_lon(lat_deg: float) -> float:
    lat = math.radians(lat_deg)
    return 111412.84*math.cos(lat) - 93.5*math.cos(3*lat)

def lla_to_enu(lla: LLA, ref: LLA) -> ENU:
    dlat = lla.lat - ref.lat
    dlon = lla.lon - ref.lon
    e = dlon * meters_per_deg_lon(ref.lat)
    n = dlat * meters_per_deg_lat(ref.lat)
    u = lla.alt - ref.alt
    return ENU(e=e, n=n, u=u)

def enu_to_lla(enu: ENU, ref: LLA) -> LLA:
    lat = ref.lat + (enu.n / meters_per_deg_lat(ref.lat))
    lon = ref.lon + (enu.e / meters_per_deg_lon(ref.lat))
    alt = ref.alt + enu.u
    return LLA(lat=lat, lon=lon, alt=alt)
