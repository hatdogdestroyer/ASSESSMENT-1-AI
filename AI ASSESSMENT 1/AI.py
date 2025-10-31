import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('climate_change_dataset.csv')

# Display basic info
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Select relevant features
features = ['Avg Temperature (°C)', 'CO2 Emissions (Tons/Capita)', 'Extreme Weather Events']
df_selected = df[features].copy()

# Create a rule-based classification function
def classify_risk(row):
    if (
        row['CO2 Emissions (Tons/Capita)'] > 15 or
        row['Avg Temperature (°C)'] > 30 or
        row['Extreme Weather Events'] > 10
    ):
        return 'High Risk'
    else:
        return 'Low Risk'

# Apply classification
df['ClimateRisk'] = df.apply(classify_risk, axis=1)

# Show sample results
print("\nSample classified rows:")
print(df[['Year', 'Country', 'ClimateRisk']].head())

# Count of each risk category
risk_counts = df['ClimateRisk'].value_counts()
print("\nRisk category distribution:")
print(risk_counts)

# Plot distribution of risk categories using Matplotlib
plt.figure(figsize=(6, 4))
plt.bar(risk_counts.index, risk_counts.values, color=['tomato', 'skyblue'])
plt.title('Climate Risk Classification')
plt.xlabel('Risk Level')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Correlation matrix using Matplotlib
correlation = df_selected.corr()
plt.figure(figsize=(6, 5))
plt.imshow(correlation, cmap='coolwarm', interpolation='none')
plt.colorbar(label='Correlation')
plt.xticks(range(len(correlation)), correlation.columns, rotation=45)
plt.yticks(range(len(correlation)), correlation.columns)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.show()

# Save the updated dataset
df.to_csv('climate_risk_classified.csv', index=False)
print("\nUpdated dataset saved as 'climate_risk_classified.csv'")


