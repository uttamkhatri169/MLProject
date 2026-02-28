import pandas as pd
import numpy as np
import os

# Create Datasets directory if it doesn't exist
if not os.path.exists('Datasets'):
    os.makedirs('Datasets')

# 1. Classification: Heart Disease Prediction
def generate_heart_disease(n=500):
    np.random.seed(42)
    # Features
    age = np.random.randint(29, 78, n)
    cholesterol = np.random.randint(150, 564, n)
    max_hr = np.random.randint(71, 202, n)
    sex = np.random.choice([0, 1], n) # 0: Female, 1: Male
    
    # Target Logic (Probability based on features)
    # Higher age, higher cholesterol, lower max_hr -> higher chance of heart disease
    prob = (age / 100) + (cholesterol / 600) - (max_hr / 300) + (sex * 0.1)
    # Normalize prob roughly between 0 and 1
    prob = (prob - prob.min()) / (prob.max() - prob.min())
    
    target = []
    for p in prob:
        target.append(np.random.choice([0, 1], p=[1-p, p]))
        
    data = {
        'Age': age,
        'Sex': ['Male' if s==1 else 'Female' for s in sex],
        'Cholesterol': cholesterol,
        'Max_Heart_Rate': max_hr,
        'Exercise_Angina': np.random.choice(['Yes', 'No'], n),
        'Target': target # 1: Disease, 0: Healthy
    }
    df = pd.DataFrame(data)
    # Add nulls
    df.loc[np.random.choice(df.index, 10), 'Cholesterol'] = np.nan
    df.to_csv('Datasets/heart_disease.csv', index=False)
    print("Generated heart_disease.csv")

# 2. Regression: House Price Prediction
def generate_house_prices(n=500):
    np.random.seed(42)
    sq_ft = np.random.randint(500, 5000, n)
    bedrooms = np.random.randint(1, 6, n)
    year_built = np.random.randint(1950, 2024, n)
    
    # Price Formula: Base + SqFt*Price + Bedroom*Value + Age Factor + Noise
    base_price = 50000
    price = (base_price + 
             (sq_ft * 150) + 
             (bedrooms * 10000) + 
             (year_built * 200) + 
             np.random.normal(0, 20000, n))
    
    data = {
        'Square_Feet': sq_ft,
        'Bedrooms': bedrooms,
        'Bathrooms': np.random.randint(1, 4, n),
        'Year_Built': year_built,
        'Neighborhood': np.random.choice(['Urban', 'Suburban', 'Rural'], n),
        'Price': price.astype(int)
    }
    df = pd.DataFrame(data)
    df.loc[np.random.choice(df.index, 5), 'Year_Built'] = np.nan
    df.to_csv('Datasets/house_prices.csv', index=False)
    print("Generated house_prices.csv")

# 3. Clustering: Mall Customer Segmentation
def generate_mall_customers(n=500):
    np.random.seed(42)
    # Create 5 distinct clusters
    # Cluster 1: Low Income, Low Spend
    c1 = pd.DataFrame({
        'Annual_Income_k$': np.random.randint(15, 40, 100),
        'Spending_Score_1_100': np.random.randint(5, 40, 100),
        'Age': np.random.randint(30, 60, 100)
    })
    
    # Cluster 2: High Income, High Spend
    c2 = pd.DataFrame({
        'Annual_Income_k$': np.random.randint(70, 140, 100),
        'Spending_Score_1_100': np.random.randint(70, 100, 100),
        'Age': np.random.randint(25, 40, 100)
    })
    
    # Cluster 3: Medium Income, Medium Spend
    c3 = pd.DataFrame({
        'Annual_Income_k$': np.random.randint(40, 70, 300),
        'Spending_Score_1_100': np.random.randint(40, 60, 300),
        'Age': np.random.randint(20, 70, 300)
    })
    
    df = pd.concat([c1, c2, c3])
    df['CustomerID'] = range(1, len(df)+1)
    df['Gender'] = np.random.choice(['Male', 'Female'], len(df))
    
    # Shuffle
    df = df.sample(frac=1).reset_index(drop=True)
    
    df.to_csv('Datasets/mall_customers.csv', index=False)
    print("Generated mall_customers.csv")

# 4. Classification: Flower Species (Clean Separation)
def generate_flower_species(n=300):
    np.random.seed(42)
    # Setosa: Small petals
    setosa = pd.DataFrame({
        'PetalLengthCm': np.random.normal(1.5, 0.2, 100),
        'PetalWidthCm': np.random.normal(0.2, 0.05, 100),
        'Species': 'Setosa'
    })
    # Versicolor: Medium petals
    versicolor = pd.DataFrame({
        'PetalLengthCm': np.random.normal(4.5, 0.5, 100),
        'PetalWidthCm': np.random.normal(1.3, 0.2, 100),
        'Species': 'Versicolor'
    })
    # Virginica: Large petals
    virginica = pd.DataFrame({
        'PetalLengthCm': np.random.normal(5.5, 0.5, 100),
        'PetalWidthCm': np.random.normal(2.0, 0.2, 100),
        'Species': 'Virginica'
    })
    
    df = pd.concat([setosa, versicolor, virginica])
    df['SepalLengthCm'] = np.random.normal(5.8, 0.8, 300) # Noise features
    df['SepalWidthCm'] = np.random.normal(3.0, 0.4, 300)
    
    df = df.sample(frac=1).reset_index(drop=True)
    df.to_csv('Datasets/flower_species.csv', index=False)
    print("Generated flower_species.csv")

# 5. Regression: Startup Profit (Linear Relationship)
def generate_startup_profit(n=500):
    np.random.seed(42)
    rd_spend = np.random.uniform(1000, 165000, n)
    admin = np.random.uniform(50000, 180000, n)
    marketing = np.random.uniform(1000, 470000, n)
    
    # Profit strongly correlated with R&D and Marketing
    profit = 40000 + (0.85 * rd_spend) + (0.05 * marketing) + np.random.normal(0, 5000, n)
    
    data = {
        'R&D_Spend': rd_spend,
        'Administration': admin,
        'Marketing_Spend': marketing,
        'State': np.random.choice(['New York', 'California', 'Florida'], n),
        'Profit': profit
    }
    df = pd.DataFrame(data)
    df.to_csv('Datasets/startup_profit.csv', index=False)
    print("Generated startup_profit.csv")

if __name__ == "__main__":
    generate_heart_disease()
    generate_house_prices()
    generate_mall_customers()
    generate_flower_species()
    generate_startup_profit()
