import time
import requests
import pandas as pd

ENDPOINTS = ["https://overpass.kumi.systems/api/interpreter",
             "https://overpass-api.de/api/interpreter"]
HEADERS = {"User-Agent": "DCV-project-ev-coverage/1.0 (da25b036@smail.iitm.ac.in)",  # use your own email
           "Accept": "*/*"}
QUERY = """[out:json][timeout:300];
area["ISO3166-1"="IN"][admin_level=2]->.in;
nwr["amenity"="charging_station"](area.in);
out center tags;"""


def fetch(query, tries=6):
    for attempt in range(tries):
        ep = ENDPOINTS[attempt % len(ENDPOINTS)]
        try:
            r = requests.post(ep, data={"data": query}, headers=HEADERS, timeout=(10, 330))
            if r.status_code == 200:
                d = r.json()
                if not d.get("remark"):          # 'remark' means the server timed out (partial data)
                    return d
                print("remark:", d["remark"][:80])
            else:
                print(ep.split("/")[2], "HTTP", r.status_code)
        except requests.RequestException as e:
            print(ep.split("/")[2], type(e).__name__)
        time.sleep(30 * (attempt + 1))
    raise RuntimeError("Overpass failed, try again later")


data = fetch(QUERY)
rows = []
for el in data["elements"]:
    c = el.get("center") or el                    # ways/relations have a centre point
    if c.get("lat") is None:
        continue
    rows.append({"uid": f'{el["type"]}/{el["id"]}', "osm_type": el["type"], "osm_id": el["id"],
                 "lat": c["lat"], "lon": c["lon"], **el.get("tags", {})})

df = pd.DataFrame(rows).drop_duplicates("uid")
df.to_csv("osm_stations_raw.csv", index=False, encoding="utf-8-sig")
print(len(df), "stations saved to osm_stations_raw.csv")
print("OSM data timestamp:", data.get("osm3s", {}).get("timestamp_osm_base"))