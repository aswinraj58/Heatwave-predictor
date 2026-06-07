import os
import numpy as np
import pandas as pd

def calculate_heat_index(t_c, rh):
    """
    Calculates the Heat Index using the standard NOAA/NWS formula (Rothfusz regression).
    t_c: Temperature in Celsius
    rh: Relative Humidity in percentage (0-100)
    Returns: Heat Index in Celsius
    """
    T = t_c * 1.8 + 32
    HI = 0.5 * (T + 61.0 + ((T - 68.0) * 1.2) + (rh * 0.094))
    
    if HI >= 80:
        c1 = -42.379
        c2 = 2.04901523
        c3 = 10.14333127
        c4 = -0.22475541
        c5 = -0.00683783
        c6 = -0.05481717
        c7 = 0.00122874
        c8 = 0.00085282
        c9 = -0.00000199
        
        HI_reg = (c1 + c2*T + c3*rh + c4*T*rh + c5*T**2 + c6*rh**2 + 
                  c7*T**2*rh + c8*T*rh**2 + c9*T**2*rh**2)
        
        if rh < 13 and (80 <= T <= 112):
            adjustment = ((13 - rh) / 4) * np.sqrt((17 - np.abs(T - 95.0)) / 17)
            HI_reg -= adjustment
        elif rh > 85 and (80 <= T <= 87):
            adjustment = ((rh - 85) / 10) * ((87 - T) / 5)
            HI_reg += adjustment
            
        HI = HI_reg
            
    return (HI - 32) / 1.8

def generate_dataset():
    csv_path = os.path.join('data', 'heatwave_dataset.csv')
    if os.path.exists(csv_path):
        print(f"Dataset already exists at '{csv_path}'. Per requirements, the dataset will not be changed/regenerated.")
        return
    print("Generating synthetic heatwave dataset...")
    regions = [
        "Chennai-North", "Chennai-South", "Chennai-Central", "Tambaram", "Avadi",
        "Porur", "Sholinganallur", "Ambattur", "Velachery", "Adyar"
    ]
    
    # 5000 rows
    n_rows = 5000
    date_range = pd.date_range(start='2020-01-01', periods=n_rows, freq='D')
    
    np.random.seed(42)
    
    # 1. Pre-generate daily temp_max for each region to correctly compute consecutive days heatwave flags
    temp_max_dict = {}
    for r in regions:
        day_of_year = date_range.dayofyear
        sine_val = np.sin(2 * np.pi * (day_of_year - 105) / 365.25)
        # Spatial offsets
        region_offset = {
            "Chennai-North": 1.0, "Chennai-South": -1.5, "Chennai-Central": 1.5, 
            "Tambaram": 0.0, "Avadi": 0.5, "Porur": -0.5, "Sholinganallur": -2.0, 
            "Ambattur": 0.2, "Velachery": -1.0, "Adyar": -1.8
        }
        # Lower baseline temp so that admissions can go lower in winter/cooler days
        base_temp = 32.5 + region_offset[r]  
        noise = np.random.normal(0, 1.5, size=n_rows)
        temp_max_dict[r] = np.clip(base_temp + 5.5 * sine_val + noise, 28.0, 48.0)
        
    temp_max_df = pd.DataFrame(temp_max_dict, index=date_range)
    
    # Calculate heatwave flag: 1 if temp_max > 40 for 3+ consecutive days per region
    heatwave_flag_df = pd.DataFrame(0, index=date_range, columns=regions)
    for r in regions:
        is_hot = temp_max_df[r] > 40.0
        h1 = is_hot & is_hot.shift(1, fill_value=False) & is_hot.shift(2, fill_value=False)
        h2 = is_hot & is_hot.shift(1, fill_value=False) & is_hot.shift(-1, fill_value=False)
        h3 = is_hot & is_hot.shift(-1, fill_value=False) & is_hot.shift(-2, fill_value=False)
        heatwave_flag_df[r] = (h1 | h2 | h3).astype(int)
        
    # 2. Assemble cycled rows
    df_data = []
    for i in range(n_rows):
        d = date_range[i]
        r = regions[i % 10]
        t_max = temp_max_df.loc[d, r]
        hw = heatwave_flag_df.loc[d, r]
        df_data.append({
            'date': d,
            'region': r,
            'temp_max': t_max,
            'heatwave_flag': hw
        })
        
    df = pd.DataFrame(df_data)
    
    # 3. Vectorized feature generation
    # DTR: 5 to 15
    dtr_noise = np.random.normal(8.0, 2.0, size=n_rows)
    df['DTR'] = np.clip(dtr_noise, 4.0, 16.0)
    df['temp_min'] = df['temp_max'] - df['DTR']
    df['temp_mean'] = (df['temp_max'] + df['temp_min']) / 2.0
    df['DTR'] = df['temp_max'] - df['temp_min'] # exact
    
    # humidity: 20-95%, inversely correlated with temp_max
    humidity_noise = np.random.normal(0, 5, size=n_rows)
    df['humidity'] = 90.0 - (df['temp_max'] - 28.0) * (65.0 / 20.0) + humidity_noise
    df['humidity'] = np.clip(df['humidity'], 20.0, 95.0)
    
    # heat_index
    df['heat_index'] = [calculate_heat_index(df['temp_mean'].iloc[idx], df['humidity'].iloc[idx]) for idx in range(n_rows)]
    
    # wind_speed
    df['wind_speed'] = np.clip(np.random.normal(12.0, 5.0, size=n_rows), 0.0, 30.0)
    
    # AQI: 50-400, positively correlated with temp_max
    aqi_noise = np.random.normal(-30, 20, size=n_rows) # negative bias to lower average AQI contribution
    df['AQI'] = 50.0 + (df['temp_max'] - 28.0) * (350.0 / 20.0) + aqi_noise
    df['AQI'] = np.clip(df['AQI'], 50.0, 400.0)
    
    # Particulates & other pollutants correlated with AQI
    df['PM2_5'] = np.clip(10.0 + (df['AQI'] - 50.0) * (240.0 / 350.0) + np.random.normal(0, 10, size=n_rows), 10.0, 250.0)
    df['PM10'] = np.clip(20.0 + (df['AQI'] - 50.0) * (330.0 / 350.0) + np.random.normal(0, 15, size=n_rows), 20.0, 350.0)
    df['ozone_ppb'] = np.clip(10.0 + (df['temp_max'] - 28.0) * (110.0 / 20.0) + np.random.normal(0, 8, size=n_rows), 10.0, 120.0)
    df['NO2_ppb'] = np.clip(5.0 + (df['AQI'] - 50.0) * (75.0 / 350.0) + np.random.normal(0, 4, size=n_rows), 5.0, 80.0)
    
    # Demographics (shifted lower to lower admissions baseline)
    region_elderly_base = {'Chennai-North': 8.0, 'Chennai-South': 16.0, 'Chennai-Central': 12.0, 'Tambaram': 10.0, 'Avadi': 7.0, 'Porur': 9.0, 'Sholinganallur': 5.0, 'Ambattur': 8.0, 'Velachery': 14.0, 'Adyar': 18.0}
    region_poverty_base = {'Chennai-North': 35.0, 'Chennai-South': 12.0, 'Chennai-Central': 25.0, 'Tambaram': 18.0, 'Avadi': 30.0, 'Porur': 22.0, 'Sholinganallur': 10.0, 'Ambattur': 28.0, 'Velachery': 15.0, 'Adyar': 8.0}
    region_minority_base = {'Chennai-North': 45.0, 'Chennai-South': 20.0, 'Chennai-Central': 40.0, 'Tambaram': 25.0, 'Avadi': 35.0, 'Porur': 30.0, 'Sholinganallur': 15.0, 'Ambattur': 38.0, 'Velachery': 22.0, 'Adyar': 18.0}
    region_no_ac_base = {'Chennai-North': 70.0, 'Chennai-South': 35.0, 'Chennai-Central': 55.0, 'Tambaram': 45.0, 'Avadi': 65.0, 'Porur': 50.0, 'Sholinganallur': 30.0, 'Ambattur': 60.0, 'Velachery': 40.0, 'Adyar': 25.0}
    region_social_base = {'Chennai-North': 0.4, 'Chennai-South': 0.6, 'Chennai-Central': 0.7, 'Tambaram': 0.5, 'Avadi': 0.4, 'Porur': 0.5, 'Sholinganallur': 0.6, 'Ambattur': 0.4, 'Velachery': 0.6, 'Adyar': 0.7}
    
    df['elderly_pct'] = [np.clip(region_elderly_base[r] + np.random.normal(0, 1.0), 5.0, 35.0) for r in df['region']]
    df['poverty_rate'] = [np.clip(region_poverty_base[r] + np.random.normal(0, 2.0), 5.0, 50.0) for r in df['region']]
    df['minority_pct'] = [np.clip(region_minority_base[r] + np.random.normal(0, 2.0), 10.0, 60.0) for r in df['region']]
    df['no_ac_pct'] = [np.clip(region_no_ac_base[r] + np.random.normal(0, 3.0), 20.0, 80.0) for r in df['region']]
    df['social_isolation_score'] = [np.clip(region_social_base[r] + np.random.normal(0, 0.05), 0.1, 0.9) for r in df['region']]
    
    # 4. Target: hospital_admissions
    # base 10 + 0.8*temp_max + 1.5*DTR + 0.3*AQI + 2.0*elderly_pct + 5*heatwave_flag + noise
    # We increase the noise standard deviation to 45 to ensure a broader spread of admissions (allowing Low and Medium risks to appear)
    admissions_noise = np.random.normal(0, 45, size=n_rows)
    df['hospital_admissions'] = (10.0 + 
                                 0.8 * df['temp_max'] + 
                                 1.5 * df['DTR'] + 
                                 0.3 * df['AQI'] + 
                                 2.0 * df['elderly_pct'] + 
                                 5.0 * df['heatwave_flag'] + 
                                 admissions_noise)
    df['hospital_admissions'] = np.clip(df['hospital_admissions'], 0.0, None).round().astype(int)
    
    # 5. Target: mortality_risk
    def get_risk(adm):
        if adm < 40:
            return 'Low'
        elif adm <= 80:
            return 'Medium'
        else:
            return 'High'
            
    df['mortality_risk'] = df['hospital_admissions'].apply(get_risk)
    
    # Ensure correct columns order and format
    cols_order = [
        'date', 'region', 'temp_max', 'temp_min', 'temp_mean', 'DTR', 'humidity', 
        'heat_index', 'wind_speed', 'heatwave_flag', 'AQI', 'PM2_5', 'PM10', 
        'ozone_ppb', 'NO2_ppb', 'elderly_pct', 'poverty_rate', 'minority_pct', 
        'no_ac_pct', 'social_isolation_score', 'hospital_admissions', 'mortality_risk'
    ]
    df = df[cols_order]
    
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/heatwave_dataset.csv', index=False)
    print(f"Dataset successfully created and saved to 'data/heatwave_dataset.csv'. Shape: {df.shape}")
    print("Class distribution of mortality_risk:")
    print(df['mortality_risk'].value_counts())

if __name__ == "__main__":
    generate_dataset()
