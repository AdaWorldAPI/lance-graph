"""python3 fetch.py: ERA5 hourly 0.25 deg from the public WeatherBench 2 bucket, cropped to one band per window."""
import numpy as np, urllib.request, datetime as dt, os
from concurrent.futures import ThreadPoolExecutor
from numcodecs import Blosc
B = 'https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr/'
V = {'mslp': 'mean_sea_level_pressure', 'u10': '10m_u_component_of_wind', 'v10': '10m_v_component_of_wind', 'tcwv': 'total_column_water_vapour'}
codec = Blosc()
def get(k):
    for n in range(5):
        try: return codec.decode(urllib.request.urlopen(B + k, timeout=60).read())
        except Exception as e: err = e
    raise err
lat = np.frombuffer(get('latitude/0'), '<f4'); assert lat[0] == 90 and lat[-1] == -90
for w, start, rows in (('A', dt.datetime(2006, 1, 10), slice(40, 281)), ('B', dt.datetime(2004, 7, 10), slice(440, 681))):
    t0 = int((start - dt.datetime(1959, 1, 1)).total_seconds() // 3600)
    for v, name in V.items():
        f = f'data/{w}_{v}.npy'
        if os.path.exists(f): continue
        with ThreadPoolExecutor(12) as ex:
            a = np.stack(list(ex.map(lambda i: np.frombuffer(get(f'{name}/{t0+i}.0.0'), '<f4').reshape(721, 1440)[rows].copy(), range(73))))
        assert np.isfinite(a).all(); np.save(f, a)
        print(w, v, a.shape, float(a.min()), float(a.max()), 'lat', lat[rows][0], lat[rows][-1], flush=True)
