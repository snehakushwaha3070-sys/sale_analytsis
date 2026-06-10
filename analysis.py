# ============================================================
# SALES DATA ANALYTICS PROJECT
# By: Sneha Kushwaha
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Set beautiful style for all charts
sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("   SALES DATA ANALYTICS - LOADING DATA")
print("=" * 60)

# ─────────────────────────────────────────────
# STEP 1: LOAD THE DATA
# ─────────────────────────────────────────────
df = pd.read_csv('sales_data.csv')

# Convert date column to proper date format
df['date'] = pd.to_datetime(df['date'])

# Extract month and month name from date
df['month'] = df['date'].dt.month
df['month_name'] = df['date'].dt.strftime('%B')

print("\n✅ Data loaded successfully!")
print(f"   Total records: {len(df)}")
print(f"   Columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# STEP 2: EXPLORE THE DATA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("   DATA OVERVIEW")
print("=" * 60)
print(df.head())

print("\n📊 Basic Statistics:")
print(df[['quantity', 'unit_price', 'total_sales']].describe())

print("\n📋 Data Info:")
print(f"   Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"   Products: {df['product'].unique()}")
print(f"   Regions: {df['region'].unique()}")
print(f"   Total Revenue: Rs {df['total_sales'].sum():,.0f}")

# ─────────────────────────────────────────────
# STEP 3: KEY INSIGHTS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("   KEY BUSINESS INSIGHTS")
print("=" * 60)

# Best selling product
best_product = df.groupby('product')['total_sales'].sum().idxmax()
best_product_sales = df.groupby('product')['total_sales'].sum().max()
print(f"\n🏆 Best Selling Product: {best_product} (Rs {best_product_sales:,.0f})")

# Best region
best_region = df.groupby('region')['total_sales'].sum().idxmax()
best_region_sales = df.groupby('region')['total_sales'].sum().max()
print(f"🌍 Best Region: {best_region} (Rs {best_region_sales:,.0f})")

# Best salesperson
best_person = df.groupby('salesperson')['total_sales'].sum().idxmax()
best_person_sales = df.groupby('salesperson')['total_sales'].sum().max()
print(f"👤 Top Salesperson: {best_person} (Rs {best_person_sales:,.0f})")

# Best month
best_month = df.groupby('month_name')['total_sales'].sum().idxmax()
best_month_sales = df.groupby('month_name')['total_sales'].sum().max()
print(f"📅 Best Month: {best_month} (Rs {best_month_sales:,.0f})")

# ─────────────────────────────────────────────
# STEP 4: CHART 1 - Monthly Sales Trend
# ─────────────────────────────────────────────
print("\n📈 Creating Chart 1: Monthly Sales Trend...")

monthly_sales = df.groupby('month')['total_sales'].sum().reset_index()

plt.figure(figsize=(10, 6))
plt.plot(monthly_sales['month'], monthly_sales['total_sales'],
         marker='o', color='#6366f1', linewidth=3, markersize=8)
plt.fill_between(monthly_sales['month'], monthly_sales['total_sales'],
                 alpha=0.3, color='#6366f1')
plt.title('Monthly Sales Trend (2024)', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Total Sales (Rs)', fontsize=12)
plt.xticks([1,2,3,4,5], ['January','February','March','April','May'])
plt.tight_layout()
plt.savefig('chart1_monthly_trend.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Chart 1 saved!")

# ─────────────────────────────────────────────
# STEP 5: CHART 2 - Sales by Category
# ─────────────────────────────────────────────
print("📊 Creating Chart 2: Sales by Category...")

category_sales = df.groupby('category')['total_sales'].sum()

plt.figure(figsize=(8, 8))
colors = ['#6366f1', '#f59e0b']
plt.pie(category_sales.values, labels=category_sales.index,
        autopct='%1.1f%%', colors=colors, startangle=90,
        textprops={'fontsize': 14})
plt.title('Sales by Category', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('chart2_category_sales.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Chart 2 saved!")

# ─────────────────────────────────────────────
# STEP 6: CHART 3 - Sales by Region
# ─────────────────────────────────────────────
print("🌍 Creating Chart 3: Sales by Region...")

region_sales = df.groupby('region')['total_sales'].sum().sort_values(ascending=False)

plt.figure(figsize=(10, 6))
bars = plt.bar(region_sales.index, region_sales.values,
               color=['#6366f1','#f59e0b','#10b981','#ef4444'])
plt.title('Total Sales by Region', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Region', fontsize=12)
plt.ylabel('Total Sales (Rs)', fontsize=12)

# Add value labels on top of bars
for bar, value in zip(bars, region_sales.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'Rs {value:,.0f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('chart3_region_sales.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Chart 3 saved!")

# ─────────────────────────────────────────────
# STEP 7: CHART 4 - Top Products
# ─────────────────────────────────────────────
print("🏆 Creating Chart 4: Top Products...")

product_sales = df.groupby('product')['total_sales'].sum().sort_values(ascending=True)

plt.figure(figsize=(10, 7))
bars = plt.barh(product_sales.index, product_sales.values, color='#6366f1')
plt.title('Sales by Product', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Total Sales (Rs)', fontsize=12)

for bar, value in zip(bars, product_sales.values):
    plt.text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
             f'Rs {value:,.0f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('chart4_product_sales.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Chart 4 saved!")

# ─────────────────────────────────────────────
# STEP 8: CHART 5 - Salesperson Performance
# ─────────────────────────────────────────────
print("👤 Creating Chart 5: Salesperson Performance...")

person_sales = df.groupby('salesperson')['total_sales'].sum().sort_values(ascending=False)

plt.figure(figsize=(10, 6))
bars = plt.bar(person_sales.index, person_sales.values,
               color=['#6366f1','#f59e0b','#10b981','#ef4444'])
plt.title('Salesperson Performance', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Salesperson', fontsize=12)
plt.ylabel('Total Sales (Rs)', fontsize=12)

for bar, value in zip(bars, person_sales.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
             f'Rs {value:,.0f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('chart5_salesperson.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Chart 5 saved!")

# ─────────────────────────────────────────────
# STEP 9: PREDICTION - Next Month Sales
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("   SALES PREDICTION (Next Month)")
print("=" * 60)

# Use month numbers to predict next month
X = monthly_sales['month'].values.reshape(-1, 1)
y = monthly_sales['total_sales'].values

# Train simple linear regression model
model = LinearRegression()
model.fit(X, y)

# Predict month 6 (June)
next_month = np.array([[6]])
prediction = model.predict(next_month)[0]

print(f"\n🔮 Predicted Sales for June 2024: Rs {prediction:,.0f}")
print(f"   (Based on trend from January to May)")

# Plot prediction chart
plt.figure(figsize=(10, 6))
plt.plot(monthly_sales['month'], monthly_sales['total_sales'],
         marker='o', color='#6366f1', linewidth=3,
         markersize=8, label='Actual Sales')
plt.scatter([6], [prediction], color='#ef4444', s=150, zorder=5,
            label=f'Predicted June: Rs {prediction:,.0f}')
plt.plot([5, 6], [monthly_sales['total_sales'].iloc[-1], prediction],
         '--', color='#ef4444', linewidth=2)
plt.title('Sales Trend + June Prediction', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Total Sales (Rs)', fontsize=12)
plt.xticks([1,2,3,4,5,6], ['Jan','Feb','Mar','Apr','May','Jun(Pred)'])
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('chart6_prediction.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Prediction chart saved!")

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("   FINAL SUMMARY REPORT")
print("=" * 60)
print(f"""
📦 Total Orders Analyzed : {len(df)}
💰 Total Revenue         : Rs {df['total_sales'].sum():,.0f}
📈 Average Order Value   : Rs {df['total_sales'].mean():,.0f}
🏆 Best Product          : {best_product}
🌍 Best Region           : {best_region}
👤 Top Salesperson       : {best_person}
📅 Best Month            : {best_month}
🔮 June Prediction       : Rs {prediction:,.0f}

Charts saved:
  ✅ chart1_monthly_trend.png
  ✅ chart2_category_sales.png
  ✅ chart3_region_sales.png
  ✅ chart4_product_sales.png
  ✅ chart5_salesperson.png
  ✅ chart6_prediction.png
""")
print("=" * 60)
print("   ANALYSIS COMPLETE! 🎉")
print("=" * 60)