# Joining O*NET skill profiles to BLS median annual wages

import io
import os
import zipfile
import numpy as np
import pandas as pd
import requests

ONET_BASE = "https://www.onetcenter.org/dl_files/database/db_31_0_csv"
ONET_FILES = [
    "essential_skills.csv",
    "transferable_skills.csv",
    "job_zones.csv",
    "occupation_data.csv",
]
OEWS_URL = "https://www.bls.gov/oes/special-requests/oesm25nat.zip"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; INST414-student-project)"}

DATA_DIR = "data"
IMPORTANCE_SCALE = "IM"

TOP_CODE_WAGE = 239200
TOP_CODE_ACTION = "cap"


def download(url, dest):
    if os.path.exists(dest):
        print(f"  cached  {dest}")
        return
    response = requests.get(url, headers=HEADERS, timeout=120)
    response.raise_for_status()
    with open(dest, "wb") as handle:
        handle.write(response.content)
    print(f"  saved   {dest}  ({len(response.content):,} bytes)")


def collect_onet():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading O*NET 31.0")
    for name in ONET_FILES:
        download(f"{ONET_BASE}/{name}", os.path.join(DATA_DIR, name))


def collect_oews():
    os.makedirs(DATA_DIR, exist_ok=True)
    dest = os.path.join(DATA_DIR, "oesm25nat.zip")
    print("Downloading BLS OEWS May 2025")
    download(OEWS_URL, dest)
    return dest


def build_skill_matrix():
    #keeping the importance ratings from both skills files
    frames = []
    for name in ["essential_skills.csv", "transferable_skills.csv"]:
        frame = pd.read_csv(os.path.join(DATA_DIR, name))
        frame = frame[frame["Scale ID"] == IMPORTANCE_SCALE]
        frames.append(frame)
    long = pd.concat(frames, ignore_index=True)

    wide = long.pivot_table(
        index="O*NET-SOC Code",
        columns="Element Name",
        values="Data Value",
        aggfunc="mean",
    )
    before = len(wide)
    wide = wide.dropna()
    print(f"\nSkill matrix: {wide.shape[0]} occupations x {wide.shape[1]} skills")
    if before != len(wide):
        print(f"  dropped {before - len(wide)} occupations with incomplete ratings")
    return wide


def attach_onet_context(skills):
    zones_map = pd.read_csv(os.path.join(DATA_DIR, "job_zones.csv"))
    zones_map = zones_map.set_index("O*NET-SOC Code")["Job Zone"]

    titles_map = pd.read_csv(os.path.join(DATA_DIR, "occupation_data.csv"))
    titles_map = titles_map.set_index("O*NET-SOC Code")["Title"]

    table = skills.copy()
    table.insert(0, "Title", titles_map.reindex(table.index))
    table.insert(1, "Job Zone", zones_map.reindex(table.index))

    missing_zone = int(table["Job Zone"].isna().sum())
    if missing_zone:
        print(f"  {missing_zone} occupations have no Job Zone; dropping them")
        table = table.dropna(subset=["Job Zone"])
    table["Job Zone"] = table["Job Zone"].astype(int)
    zones_found = sorted(int(z) for z in table["Job Zone"].unique())
    print(f"  Job Zones present: {zones_found}   (expect [2, 3, 4, 5])")
    return table


def read_oews(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        print("\nOEWS archive contents:")
        for name in names:
            print(f"  {name}")

        sheets = [n for n in names if n.lower().endswith((".xlsx", ".xls"))]
        data_sheets = [s for s in sheets if "field" not in s.lower()]
        if not data_sheets:
            raise RuntimeError(f"no data workbook found in {zip_path}")
        target = data_sheets[0]
        print(f"  reading {target}")
        payload = archive.read(target)

    frame = pd.read_excel(io.BytesIO(payload), dtype=str)
    frame.columns = [c.strip().upper() for c in frame.columns]
    print(f"  {len(frame):,} rows, {len(frame.columns)} columns")

    required = {"OCC_CODE", "OCC_TITLE", "O_GROUP", "A_MEDIAN"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"OEWS columns not found: {sorted(missing)}")
    return frame


def clean_wages(oews):
    # keep only detailed rows
    levels = oews["O_GROUP"].str.strip().str.lower()
    print(f"\nO_GROUP levels: {sorted(levels.dropna().unique())}")
    detailed = oews[levels == "detailed"].copy()
    print(f"  detailed rows: {len(detailed):,}")

    raw = detailed["A_MEDIAN"].astype(str).str.strip()
    raw = raw.str.replace(r"[$,]", "", regex=True)
    numeric = pd.to_numeric(raw, errors="coerce")

    # catching what did not parse
    flagged = raw[numeric.isna()]
    print(f"\n  non-numeric A_MEDIAN values: {len(flagged)}")
    for value, count in flagged.value_counts().items():
        print(f"    {value!r}: {count}")

    top_coded = raw == "#"
    n_top = int(top_coded.sum())
    if n_top and TOP_CODE_ACTION == "cap":
        numeric = numeric.where(~top_coded, TOP_CODE_WAGE)
        print(f"  capped {n_top} top-coded wages at ${TOP_CODE_WAGE:,}")
    elif n_top:
        print(f"  dropping {n_top} top-coded wages")

    detailed["median_wage"] = numeric
    dropped = int(detailed["median_wage"].isna().sum())
    detailed = detailed.dropna(subset=["median_wage"])
    print(f"  dropped {dropped} rows with no usable wage")
    print(f"  usable wage rows: {len(detailed):,}")

    wages_df = detailed[["OCC_CODE", "OCC_TITLE", "median_wage"]].copy()
    wages_df["OCC_CODE"] = wages_df["OCC_CODE"].str.strip()
    wages_df = wages_df.drop_duplicates(subset="OCC_CODE")
    return wages_df


def join_wages(onet, wages_df):
    # O*NET codes are 8 digits (15-1252.00), OEWS codes are 6 (15-1252)
    table = onet.copy()
    table["SOC"] = table.index.str.slice(0, 7)

    print("\nJoin funnel")
    print(f"  O*NET occupations:        {len(table)}")
    print(f"  distinct 6-digit SOCs:    {table['SOC'].nunique()}")
    print(f"  OEWS detailed SOCs:       {len(wages_df)}")

    merged = table.merge(
        wages_df.rename(columns={"OCC_CODE": "SOC", "OCC_TITLE": "BLS Title"}),
        on="SOC",
        how="left",
    )
    if len(merged) != len(table):
        raise RuntimeError(
            f"merge changed the row count: {len(table)} -> {len(merged)}; "
            "the wage table has duplicate SOC codes"
        )
    merged.index = table.index

    matched = merged["median_wage"].notna()
    print(f"  matched occupations:      {int(matched.sum())}")
    print(f"  unmatched occupations:    {int((~matched).sum())}")
    print(f"  match rate:               {matched.mean():.1%}")
    return merged


def report_unmatched(merged):
    missing = merged[merged["median_wage"].isna()]
    if missing.empty:
        print("\nAll occupations matched.")
        return
    print(f"\nUnmatched occupations ({len(missing)}) by SOC major group:")
    groups = missing["SOC"].str.slice(0, 2)
    for group, count in groups.value_counts().sort_index().items():
        example = missing[groups == group]["Title"].iloc[0]
        print(f"  {group}-xxxx  {count:3d}   e.g. {example}")


def report_shared_wages(merged):
    matched = merged[merged["median_wage"].notna()]
    per_soc = matched.groupby("SOC").size()
    shared = per_soc[per_soc > 1]
    print("\nShared wages")
    print(f"  SOCs covering more than one O*NET occupation: {len(shared)}")
    print(f"  occupations affected: {int(shared.sum())}")
    if len(shared):
        worst = shared.sort_values(ascending=False).head(3)
        for soc, count in worst.items():
            title = matched[matched["SOC"] == soc]["BLS Title"].iloc[0]
            print(f"    {soc}  {count} occupations  ({title})")


def collapse_to_soc(merged, skill_names):
    # occupations sharing a SOC share one wage so average their skill ratings
    matched = merged[merged["median_wage"].notna()].copy()
    aggregation = {name: "mean" for name in skill_names}
    aggregation["Job Zone"] = "median"
    aggregation["median_wage"] = "first"
    aggregation["BLS Title"] = "first"

    collapsed = matched.groupby("SOC").agg(aggregation)
    collapsed["Job Zone"] = collapsed["Job Zone"].round().astype(int)
    collapsed["log_wage"] = np.log(collapsed["median_wage"])
    print(f"\nSOC-level table: {len(collapsed)} rows")
    return collapsed


def describe_wages(frame):
    wage = frame["median_wage"]
    print("\nWage distribution")
    print(f"  min     ${wage.min():>10,.0f}")
    print(f"  median  ${wage.median():>10,.0f}")
    print(f"  mean    ${wage.mean():>10,.0f}")
    print(f"  max     ${wage.max():>10,.0f}")
    print(f"  skew    {wage.skew():>11.2f}   log skew {np.log(wage).skew():.2f}")


def spot_check(frame, soc, label):
    row = frame[frame.index == soc]
    if row.empty:
        print(f"\nSpot check {label} ({soc}): not in table")
        return
    wage = row["median_wage"].iloc[0]
    zone = row["Job Zone"].iloc[0]
    print(f"\nSpot check {label} ({soc})")
    print(f"  median wage ${wage:,.0f}   Job Zone {zone}")
    print("  verify at https://www.bls.gov/oes/current/oes_stru.htm")


def main():
    collect_onet()
    zip_path = collect_oews()

    skills = build_skill_matrix()
    skill_names = list(skills.columns)
    onet = attach_onet_context(skills)

    oews = read_oews(zip_path)
    wages_df = clean_wages(oews)

    merged = join_wages(onet, wages_df)
    report_unmatched(merged)
    report_shared_wages(merged)

    collapsed = collapse_to_soc(merged, skill_names)
    describe_wages(collapsed)

    spot_check(collapsed, "15-1252", "Software Developers")
    spot_check(collapsed, "25-2021", "Elementary School Teachers")

    merged.to_csv("occupations_with_wages.csv")
    collapsed.to_csv("soc_level_analysis.csv")
    print("\nWrote occupations_with_wages.csv and soc_level_analysis.csv")


if __name__ == "__main__":
    main()