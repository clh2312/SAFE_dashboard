# SAFE dashboard

Streamlit app with five tabs plus the National View (Trends, Coverage Map, National View, Food Resources, Provider Data Support,
Future Enhancements).

## Updating the data (monthly)
1. In Databricks, after the pipeline has run, run notebook **`91_dashboard_export`** (repo `Hoffman_MealGap_pipeline`). It writes the data files
   to `output/dashboard_export/` in blob storage.
2. Download that folder and copy its files into this app's `data/` folder:
   `neighborhoods_monthly.csv`, `cities_monthly.csv`, `msas_monthly.csv`, `msa_states.csv`, `states_monthly.csv`, `tracts_latest.csv.gz`,
   `city_tracts.csv`, `export_meta.json`.
3. Run `python build_geo.py` (needs `pip install geopandas requests`; local only). It keeps `data/geo/` in step with the data: tract polygons for the
   modelled tracts, city and metro-area locations. Boundaries only need rebuilding when the set of tracts changes (run it with `--force` then).
4. Commit `data/` and push. The deployed app only needs the packages in `requirements.txt`.

## Privacy rule
Charitable contributions are shown and exported **only as the combined total of all organizations**. The export notebook refuses to write any
provider or agency column, and the app refuses to load or export one. Do not add organization-level data to `data/`.

## Notes
* Pre-charity coverage = (income + SNAP + school meals) / meals needed. Charity is included only on the Trends tab, and only for months in
  which all providers reported.
* The National View shows pre-charity coverage for the modelled metropolitan areas (Puerto Rico is not modelled).
* `convert_shapefile.py` builds the Cincinnati neighborhood boundaries (`data/shapefile/cincinnati_sna.geojson`).
