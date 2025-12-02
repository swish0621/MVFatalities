# This file is used to read in the Motor_Vehicle_Collisions_-_Crashes dataset
# and clean / transform the data for correlation, risk analysis and regression modeling 


import pandas as pd 

df = pd.read_csv("Motor_Vehicle_Collisions_-_Crashes.csv", dtype={"ZIP CODE": "string"})

# Data limited during development 
# df = df.head(10000)

#----------------------------------------------------------
# Drop attributes lacking significance in fatality assessment
#----------------------------------------------------------

# Latitude / Longitude will not be used
df.drop(columns="LATITUDE", inplace=True)
df.drop(columns="LONGITUDE", inplace=True)
df.drop(columns="LOCATION", inplace=True)

# Specific street names will not be used 
# Values are high dimensionality
df.drop(columns="ON STREET NAME", inplace=True)
df.drop(columns="CROSS STREET NAME", inplace=True)
df.drop(columns="OFF STREET NAME", inplace=True)

# For generalized location BOROUGH will be used over ZIP CODE
df.drop(columns="ZIP CODE", inplace=True)

# Sub categories of fatalities are redundant data
# Already included with NUM PERSONS KILLED
df.drop(columns="NUMBER OF PEDESTRIANS KILLED", inplace=True)
df.drop(columns="NUMBER OF CYCLIST KILLED", inplace=True)
df.drop(columns="NUMBER OF MOTORIST KILLED", inplace=True)

# Drop non majority contributing factors
# Contains large amount of missing values
df.drop(columns="CONTRIBUTING FACTOR VEHICLE 2", inplace=True)
df.drop(columns="CONTRIBUTING FACTOR VEHICLE 3", inplace=True)
df.drop(columns="CONTRIBUTING FACTOR VEHICLE 4", inplace=True)
df.drop(columns="CONTRIBUTING FACTOR VEHICLE 5", inplace=True)

# Original data set id to be removed
# Adds no value to analysis 
df.drop(columns="COLLISION_ID", inplace=True)

# Only keep primary vehicle involved type 
# Vehicle type 1 is the primary vehicle and codes 2-5 add little values and/or are missing
df.drop(columns="VEHICLE TYPE CODE 2", inplace=True)
df.drop(columns="VEHICLE TYPE CODE 3", inplace=True)
df.drop(columns="VEHICLE TYPE CODE 4", inplace=True)
df.drop(columns="VEHICLE TYPE CODE 5", inplace=True)


#-----------------------------------------
# Preprocessing and Transformation of data
#-----------------------------------------


#------------------------------------------------
# Transformation of CRASH DATE into usable values
#------------------------------------------------

# Transform Crash Date objects to datetime and create YEAR, MONTH, and DAY attributes 
df["CRASH DATE"] = pd.to_datetime(df["CRASH DATE"], format="%m/%d/%Y", errors="coerce")
df["YEAR"] = df["CRASH DATE"].dt.year.astype("int64")
df["MONTH"] = df["CRASH DATE"].dt.month.astype("int64")
df["DAY"] = df["CRASH DATE"].dt.day.astype("int64")

df.drop(columns="CRASH DATE", inplace=True)


#------------------------------------------------
# Transformation of CRASH TIME into usable values
#------------------------------------------------

# Transform CRASH TIME objects to datetime and create HOUR attribute
df["CRASH TIME"] = pd.to_datetime(df["CRASH TIME"], format="%H:%M", errors="coerce")
df["HOUR"] = df["CRASH TIME"].dt.hour.astype("int64")

df.drop(columns="CRASH TIME", inplace=True)


#-------------------------------------------
# Cleaning and encoding of BOROUGH attribute
#-------------------------------------------

# Remove whitespace, set case to uppercase and fill missing values with UNKNOWN
# Prevents multiple instances of the same attribute due to formatting differences 
df["BOROUGH"] = df["BOROUGH"].astype("string").str.strip().str.upper().fillna("UNKNOWN")

# Encode BOROUGH making a binary attribute for each unique borough value 
borough_dummies = pd.get_dummies(df["BOROUGH"], prefix="BOROUGH")

# Concatenate the created DataFrame onto the original dataframe and drop the original attribute
df = pd.concat([df, borough_dummies], axis=1)

df.drop(columns="BOROUGH", inplace=True)


#-------------------------
# Creation of target FATAL
#-------------------------

# Binary attribute FATAL will be the target in prediction
# Takes all values NUMBER OF PERSONS KILLED > 0 as 1, 0 otherwise
df["FATAL"] = (df["NUMBER OF PERSONS KILLED"] > 0).astype('int64')
df.drop(columns="NUMBER OF PERSONS KILLED", inplace=True)


#---------------------------------------
# Preprocessing of all INJURY attributes 
#---------------------------------------

# Cast type of all values in INJURY attributes to integer
df["NUMBER OF PEDESTRIANS INJURED"] = df["NUMBER OF PEDESTRIANS INJURED"].fillna(0).astype('int64')
df["NUMBER OF CYCLIST INJURED"] = df["NUMBER OF CYCLIST INJURED"].fillna(0).astype('int64')
df["NUMBER OF MOTORIST INJURED"] = df["NUMBER OF MOTORIST INJURED"].fillna(0).astype('int64')
df["NUMBER OF PERSONS INJURED"] = df["NUMBER OF PERSONS INJURED"].fillna(0).astype('int64')


#-------------------------------------------------------
# Cleaning and encoding of CONTRIBUTING FACTOR VEHICLE 1
#------------------------------------------------------- 

# Cast all values to string, remove whitespace, set case to upper, and fill missing values with UNKNOWN
# Prevents multiple instances of the same attribute due to formatting differences 
df["CONTRIBUTING FACTOR VEHICLE 1"] = df["CONTRIBUTING FACTOR VEHICLE 1"].astype('string').str.strip().str.upper().fillna("UNKNOWN")

# Keep the most common 15 factors and put the remaining factors into OTHER 
# Maintains significant factors while not introducing high sparsity 
top_cf = df["CONTRIBUTING FACTOR VEHICLE 1"].value_counts().head(15).index
df["CF1_TOP"] = df["CONTRIBUTING FACTOR VEHICLE 1"].where(df["CONTRIBUTING FACTOR VEHICLE 1"].isin(top_cf), "OTHER")

# Use one hot encoding on the top 15 Categories and OTHER 
# Creates binary attributes showing presence for the top 15 contributing factors 
cf1_dummies = pd.get_dummies(df["CF1_TOP"], prefix="CF1")

# Concatenate the created DataFrame onto the original dataframe and drop the original attribute
df = pd.concat([df, cf1_dummies], axis=1)
df.drop(columns=["CONTRIBUTING FACTOR VEHICLE 1", "CF1_TOP"], inplace=True)


#---------------------------------------------
# Cleaning and encoding of VEHICLE TYPE CODE 1
#---------------------------------------------

# Cast all values to string, remove whitespace, set case to upper, and fill missing values with UNKNOWN
# Prevents multiple instances of the same attribute due to formatting differences 
df["VEHICLE TYPE CODE 1"] = df["VEHICLE TYPE CODE 1"].astype('string').str.strip().str.upper().fillna("UNKNOWN")

# Keep only the 15 most common vehicle codes and put remaining types into OTHER
# Maintains significant factors while not introducing high sparsity 
top_vt = df["VEHICLE TYPE CODE 1"].value_counts().head(15).index
df["VT1_TOP"] = df["VEHICLE TYPE CODE 1"].where(df["VEHICLE TYPE CODE 1"].isin(top_vt), "OTHER")

# Use one hot encoding on the top 15 Vehicle types and OTHER
# Creates binary attributes showing presence for the top 15 vehicle types 
vt1_dummies = pd.get_dummies(df["VT1_TOP"], prefix="VT1")

# Concatenate the created DataFrame onto the original dataframe and drop the original attribute
df = pd.concat([df, vt1_dummies], axis=1)
df.drop(columns=["VEHICLE TYPE CODE 1", "VT1_TOP"], inplace=True)


