import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load dataset
data = pd.read_csv("customers.csv")

# Step 2: Select features
features = ["Age", "AnnualIncome", "SpendingScore", "PurchaseFrequency"]
X = data[features]

# Step 3: Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Apply KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
data["Cluster"] = kmeans.fit_predict(X_scaled)

# Step 5: Visualize clusters
plt.figure(figsize=(8,6))
sns.scatterplot(x=data["AnnualIncome"], y=data["SpendingScore"],
                hue=data["Cluster"], palette="viridis", s=80)
plt.title("Customer Segmentation by Income & Spending")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend(title="Cluster")
plt.show()

# Step 6: Print cluster summaries
print("\nCluster Summary:")
print(data.groupby("Cluster")[features].mean())

print("\nCluster Preferences:")
print(data.groupby("Cluster")["PreferredCategory"].value_counts())
