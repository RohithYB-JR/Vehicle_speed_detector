
import pandas as pd
from config import settings

file = settings.PROCESSED_DIR / "continuous_speed_full.csv"
df = pd.read_csv(file)

print("\nCSV COLUMNS")
print(df.columns.tolist())

print("\nFIRST 10 RECORDS")
print(df.head(10).to_string(index=False))

print("\nDATA TYPES")
print(df.dtypes)

print("\nRECORDS PER TRACK")
print(
    df.groupby("track_id")
    .size()
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nTRACK ID RANGE")
print("Minimum ID:", df["track_id"].min())
print("Maximum ID:", df["track_id"].max())

print("\nSAMPLE TRACK RECORDS")
sample_id = df["track_id"].value_counts().index[0]
print("Selected track:", sample_id)
print(
    df[df["track_id"] == sample_id].to_string(index=False)
)
