import pandas as pd 
import sklearn
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("Motor_Vehicle_Collisions_-_Crashes.csv", dtype={"ZIP CODE": "string"})

# transform Crash Date objects to datetime and create YEAR, MONTH, and DAY attributes 
df["CRASH DATE"] = pd.to_datetime(df["CRASH DATE"], format="%m/%d/%Y", errors="coerce")
df["YEAR"] = df["CRASH DATE"].dt.year.astype("int64")
df["MONTH"] = df["CRASH DATE"].dt.month.astype("int64")
df["DAY"] = df["CRASH DATE"].dt.day.astype("int64")
# remove CRASH DATE 
df.drop(columns="CRASH DATE", inplace=True)

# transform CRASH TIME objects to datetime and create HOUR and MINUTE attributes
df["CRASH TIME"] = pd.to_datetime(df["CRASH TIME"], format="%H:%M", errors="coerce")
df["HOUR"] = df["CRASH TIME"].dt.hour.astype("int64")
df["MINUTE"] = df["CRASH TIME"].dt.minute.astype("int64")
# remove CRASH TIME 
df.drop(columns="CRASH TIME", inplace=True)

# transform BOROUGH objects to strings to be encoded 
df["BOROUGH"] = df["BOROUGH"].astype("string").str.strip().str.upper()
df["BOROUGH"] = df["BOROUGH"].fillna("UNKNOWN")

hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
borough_encoded = hot_encoder.fit_transform(df[["BOROUGH"]])
encoded_df = pd.DataFrame(borough_encoded, columns=hot_encoder.get_feature_names_out(["BOROUGH"]))
df = pd.concat([df, encoded_df], axis=1)
# remove BOROUGH 
df.drop(columns="BOROUGH", inplace=True)

# Encode ZIP CODE strings 
df["ZIP CODE"] = df["ZIP CODE"].str.strip()
df["ZIP CODE"] = df["ZIP CODE"].fillna("UNKNOWN")

zipcode_encoded = hot_encoder.fit_transform(df[["ZIP CODE"]])
encoded_df = pd.DataFrame(zipcode_encoded, columns=hot_encoder.get_feature_names_out(["ZIP CODE"]))
df = pd.concat([df, encoded_df], axis=1)
# remove ZIP CODE
df.drop(columns="ZIP CODE", inplace=True)


print(df.head())




