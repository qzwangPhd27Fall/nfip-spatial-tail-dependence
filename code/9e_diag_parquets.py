#!/usr/bin/env python3
"""9e: inspect policies_county_year vs claims_county_year CA/AZ FIPS"""
import duckdb

con = duckdb.connect()
print('policies_county_year CA/AZ sample:')
print(con.execute("""
SELECT DISTINCT county_fips FROM read_parquet('/Volumes/UIBE-tran/NFIP_tail/data/intermediate/policies_county_year.parquet')
WHERE county_fips LIKE '06%' OR county_fips LIKE '04%' LIMIT 8
""").fetchdf().to_string())
print('\nclaims_county_year CA/AZ sample:')
print(con.execute("""
SELECT DISTINCT county_fips FROM read_parquet('/Volumes/UIBE-tran/NFIP_tail/data/intermediate/claims_county_year.parquet')
WHERE county_fips LIKE '06%' OR county_fips LIKE '04%' LIMIT 8
""").fetchdf().to_string())
