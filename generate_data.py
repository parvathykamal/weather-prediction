"""
Weather Data Generator
======================
This script generates realistic sample weather data for demonstration purposes.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_weather_data(num_days=1095, start_date='2021-01-01', save_file='weather_data.csv'):
    """
    Generate synthetic weather data with realistic patterns.
    
    Parameters:
        num_days (int): Number of days of data to generate (default: 1095 = 3 years)
        start_date (str): Start date in 'YYYY-MM-DD' format
        save_file (str): Output CSV filename
        
    Returns:
        pd.DataFrame: Generated weather data
    """
    print("=" * 70)
    print("GENERATING SAMPLE WEATHER DATA")
    print("=" * 70)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate date range
    start = pd.to_datetime(start_date)
    dates = [start + timedelta(days=i) for i in range(num_days)]
    
    # Initialize lists for weather data
    min_temps = []
    max_temps = []
    avg_temps = []
    
    # Base temperature (in Celsius)
    base_temp = 20
    
    for i, date in enumerate(dates):
        # Calculate day of year for seasonal variation
        day_of_year = date.timetuple().tm_yday
        
        # Seasonal component (sinusoidal pattern)
        # Higher in summer (day 172 ≈ June 21), lower in winter (day 355 ≈ Dec 21)
        seasonal_variation = 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        
        # Long-term trend (slight warming)
        trend = i * 0.0005  # Very slight upward trend
        
        # Random daily variation
        daily_variation = np.random.normal(0, 2)
        
        # Calculate average temperature
        avg_temp = base_temp + seasonal_variation + trend + daily_variation
        
        # Min and Max temperatures (with some spread)
        temp_range = np.random.uniform(5, 12)  # Daily temperature range
        min_temp = avg_temp - (temp_range / 2) + np.random.normal(0, 1)
        max_temp = avg_temp + (temp_range / 2) + np.random.normal(0, 1)
        
        # Ensure min < avg < max
        if min_temp >= avg_temp:
            min_temp = avg_temp - 2
        if max_temp <= avg_temp:
            max_temp = avg_temp + 2
        
        # Add to lists
        min_temps.append(round(min_temp, 2))
        max_temps.append(round(max_temp, 2))
        avg_temps.append(round(avg_temp, 2))
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Min_Temp': min_temps,
        'Max_Temp': max_temps,
        'Avg_Temp': avg_temps
    })
    
    # Save to CSV
    df.to_csv(save_file, index=False)
    
    print(f"\n✓ Generated {num_days} days of weather data")
    print(f"✓ Date range: {dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")
    print(f"✓ Data saved to: {save_file}")
    print(f"\nDataset Preview:")
    print(df.head(10))
    print(f"\nDataset Statistics:")
    print(df.describe())
    print("=" * 70)
    
    return df

if __name__ == "__main__":
    # Generate 3 years of data (1095 days)
    generate_weather_data(num_days=1095, start_date='2021-01-01')
