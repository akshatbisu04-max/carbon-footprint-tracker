import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
data = pd.read_csv("dataset/carbon_data.csv")

# Select numerical activity columns
features = data[["distance", "electricity", "lpg"]]

# Scale the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# Apply K-Means clustering
model = KMeans(n_clusters=3, random_state=42, n_init=10)
data["cluster"] = model.fit_predict(scaled_data)

# Save trained model and scaler
joblib.dump(model, "model/kmeans_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("Clustering completed!")
print(data[["transport", "distance", "electricity", "lpg", "cluster"]])