import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load your data
df = pd.read_csv('Cleaned_Data_Maternity_Risk.csv')

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# 1. Age Distribution Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='RiskLevel', y='Age', data=df, order=['low risk', 'mid risk', 'high risk'])
plt.title('Distribution of Maternal Age Across Risk Levels', fontsize=14, fontweight='bold')
plt.xlabel('Risk Level', fontsize=12)
plt.ylabel('Age (years)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('age_risk_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Blood Pressure Boxplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

sns.boxplot(x='RiskLevel', y='SystolicBP', data=df, order=['low risk', 'mid risk', 'high risk'], ax=ax1)
ax1.set_title('Systolic Blood Pressure by Risk Level', fontweight='bold')
ax1.set_xlabel('Risk Level')
ax1.set_ylabel('Systolic BP (mmHg)')
ax1.tick_params(axis='x', rotation=45)

sns.boxplot(x='RiskLevel', y='DiastolicBP', data=df, order=['low risk', 'mid risk', 'high risk'], ax=ax2)
ax2.set_title('Diastolic Blood Pressure by Risk Level', fontweight='bold')
ax2.set_xlabel('Risk Level')
ax2.set_ylabel('Diastolic BP (mmHg)')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('bp_risk_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Glucose Levels Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='RiskLevel', y='BS', data=df, order=['low risk', 'mid risk', 'high risk'])
plt.title('Blood Glucose Levels Across Risk Categories', fontsize=14, fontweight='bold')
plt.xlabel('Risk Level', fontsize=12)
plt.ylabel('Blood Glucose Level', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('glucose_risk_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Vital Signs Boxplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

sns.boxplot(x='RiskLevel', y='BodyTemp', data=df, order=['low risk', 'mid risk', 'high risk'], ax=ax1)
ax1.set_title('Body Temperature by Risk Level', fontweight='bold')
ax1.set_xlabel('Risk Level')
ax1.set_ylabel('Body Temperature (°F)')
ax1.tick_params(axis='x', rotation=45)

sns.boxplot(x='RiskLevel', y='HeartRate', data=df, order=['low risk', 'mid risk', 'high risk'], ax=ax2)
ax2.set_title('Heart Rate by Risk Level', fontweight='bold')
ax2.set_xlabel('Risk Level')
ax2.set_ylabel('Heart Rate (bpm)')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('vital_signs_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. All Features Combined Boxplot Matrix
features = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
titles = ['Age (years)', 'Systolic BP (mmHg)', 'Diastolic BP (mmHg)', 
          'Blood Glucose', 'Body Temp (°F)', 'Heart Rate (bpm)']

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

for i, (feature, title) in enumerate(zip(features, titles)):
    sns.boxplot(x='RiskLevel', y=feature, data=df, 
                order=['low risk', 'mid risk', 'high risk'], ax=axes[i])
    axes[i].set_title(f'{title} Distribution', fontweight='bold')
    axes[i].set_xlabel('Risk Level')
    axes[i].set_ylabel(title)
    axes[i].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('all_features_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Risk Level Distribution (Bar chart)
plt.figure(figsize=(8, 6))
risk_counts = df['RiskLevel'].value_counts().reindex(['low risk', 'mid risk', 'high risk'])
risk_counts.plot(kind='bar', color=['lightgreen', 'orange', 'red'])
plt.title('Distribution of Pregnancy Risk Levels', fontsize=14, fontweight='bold')
plt.xlabel('Risk Level', fontsize=12)
plt.ylabel('Number of Cases', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('risk_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("All boxplot images have been generated successfully!")
print("Generated files:")
print("- age_risk_boxplot.png")
print("- bp_risk_boxplot.png") 
print("- glucose_risk_boxplot.png")
print("- vital_signs_boxplot.png")
print("- all_features_boxplot.png")
print("- risk_distribution.png")