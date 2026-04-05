import pandas as pd
import numpy as np

df = pd.read_csv("fraudTest.csv")

df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'], format='%d-%m-%Y %H:%M')

df['hour'] = df['trans_date_trans_time'].dt.hour
df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek

df['is_night'] = df['hour'].apply(lambda x: 1 if x <= 5 or x >= 23 else 0)
df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

# AGE
df['dob'] = pd.to_datetime(df['dob'], format='%d-%m-%Y')
df['age'] = 2026 - df['dob'].dt.year

# 3. HAVERSINE DISTANCE
def haversine_distance(lat1, lon1, lat2, lon2):
    r = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1-a))

df['distance_km'] = haversine_distance(
    df['lat'], df['long'],
    df['merch_lat'], df['merch_long']
)

# 4. ECONOMIC FEATURE
df['amt_relative_pop'] = df['amt'] / (df['city_pop'] + 1)

# 5. DROP COLUMNS
df = df.drop([
    'sn','first','last','street','trans_num','cc_num',
    'trans_date_trans_time','dob','unix_time',
    'lat','long','merch_lat','merch_long'
], axis=1, errors='ignore')

df.to_csv("fraudTest_optimized.csv", index=False)