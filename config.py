"""
RioCast-500: Configuration for the 500m-resolution hybrid Physics + Deep Learning
weather forecasting system for Metropolitan Rio de Janeiro, Brazil.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data_cache"
OUT_DIR = ROOT_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DomainConfig:
    # Greater Rio de Janeiro: Sepetiba/Santa Cruz to Niterói/Maricá,
    # Atlantic coast to Baixada Fluminense & Serra dos Órgãos foothills.
    lat_min: float = -23.14
    lat_max: float = -22.60
    lon_min: float = -43.80
    lon_max: float = -42.96
    dx_m: float = 500.0
    dy_m: float = 500.0
    ny: int = 120   # ~60.0 km N-S (500 m spacing)
    nx: int = 172   # ~86.0 km E-W (500 m spacing)
    nz: int = 16    # 16 stretched terrain-following vertical levels
    z_top_m: float = 9200.0
    ref_lat: float = -22.87
    ref_lon: float = -43.38

    @property
    def lats(self) -> np.ndarray:
        return np.linspace(self.lat_min, self.lat_max, self.ny, dtype=np.float64)

    @property
    def lons(self) -> np.ndarray:
        return np.linspace(self.lon_min, self.lon_max, self.nx, dtype=np.float64)

    @property
    def z_levels(self) -> np.ndarray:
        """Stretched terrain-following sigma-z height levels (meters above sea level at z_sfc=0).
        High vertical resolution in the Rio planetary boundary layer (PBL) up to 9200m (~300 hPa)."""
        return np.array(
            [
                10.0, 40.0, 90.0, 160.0, 260.0, 400.0, 600.0, 880.0,
                1250.0, 1750.0, 2400.0, 3250.0, 4300.0, 5600.0, 7200.0, 9200.0,
            ],
            dtype=np.float32,
        )

    def latlon_to_ij(self, lat: float, lon: float) -> tuple[int, int]:
        j = int(np.clip(round((lat - self.lat_min) / (self.lat_max - self.lat_min) * (self.ny - 1)), 0, self.ny - 1))
        i = int(np.clip(round((lon - self.lon_min) / (self.lon_max - self.lon_min) * (self.nx - 1)), 0, self.nx - 1))
        return j, i


DOMAIN = DomainConfig()

# Official real-time METAR meteorological stations in Greater Rio de Janeiro
METAR_STATIONS = {
    "SBGL": {"name": "Galeão Intl (Ilha do Governador)", "lat": -22.8100, "lon": -43.2506, "elev": 9.0, "zone": "Guanabara Bay"},
    "SBRJ": {"name": "Santos Dumont (Centro)", "lat": -22.9105, "lon": -43.1631, "elev": 3.0, "zone": "Centro / Bay"},
    "SBSC": {"name": "Santa Cruz (Zona Oeste)", "lat": -22.9324, "lon": -43.7191, "elev": 6.0, "zone": "Zona Oeste"},
    "SBJR": {"name": "Jacarepaguá (Barra)", "lat": -22.9875, "lon": -43.3700, "elev": 3.0, "zone": "Baixada de Jacarepaguá"},
    "SBAF": {"name": "Campo dos Afonsos (Zona Norte)", "lat": -22.8751, "lon": -43.3847, "elev": 34.0, "zone": "Zona Norte / Realengo"},
}

# Key Rio microclimate landmarks for diagnostics, cross-sections & UI inspection
RIO_LANDMARKS = [
    {"id": "copacabana", "name": "Copacabana", "lat": -22.9711, "lon": -43.1822, "zone": "Zona Sul Coast"},
    {"id": "centro", "name": "Centro / Santos Dumont", "lat": -22.9105, "lon": -43.1631, "zone": "Guanabara Bay"},
    {"id": "tijuca", "name": "Pico da Tijuca", "lat": -22.9445, "lon": -43.2870, "zone": "Tijuca Massif (Forest)"},
    {"id": "bangu", "name": "Bangu", "lat": -22.8756, "lon": -43.4658, "zone": "Zona Oeste Heat Island"},
    {"id": "barra", "name": "Barra da Tijuca", "lat": -23.0004, "lon": -43.3659, "zone": "Atlantic Coast"},
    {"id": "pedra_branca", "name": "Maciço Pedra Branca", "lat": -22.9278, "lon": -43.4706, "zone": "Pedra Branca Massif"},
    {"id": "galeao", "name": "Galeão (SBGL)", "lat": -22.8100, "lon": -43.2506, "zone": "Guanabara Bay"},
    {"id": "santa_cruz", "name": "Santa Cruz (SBSC)", "lat": -22.9324, "lon": -43.7191, "zone": "Sepetiba Lowlands"},
    {"id": "niteroi", "name": "Niterói / Icaraí", "lat": -22.9056, "lon": -43.1095, "zone": "Leste Fluminense"},
    {"id": "duque_caxias", "name": "Duque de Caxias", "lat": -22.7858, "lon": -43.3049, "zone": "Baixada Fluminense"},
    {"id": "nova_iguacu", "name": "Nova Iguaçu / Gericinó", "lat": -22.7556, "lon": -43.4603, "zone": "Baixada / Gericinó"},
    {"id": "xerem", "name": "Xerém / Serra Foothills", "lat": -22.5980, "lon": -43.2980, "zone": "Serra dos Órgãos Foothills"},
]

# Synoptic boundary grid (3x4 points across/around Rio for multi-model & 3D pressure-level ingestion)
SYNOPTIC_LATS = [-23.25, -22.87, -22.50]
SYNOPTIC_LONS = [-43.95, -43.55, -43.18, -42.80]

PRESSURE_LEVELS_HPA = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300]
