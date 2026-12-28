"""K-Means lifestyle profile model. Trains a local model if model artifacts are absent."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / 'model'
MODEL_PATH, SCALER_PATH = MODEL_DIR/'kmeans_model.pkl', MODEL_DIR/'scaler.pkl'
FEATURES = ['monthly_travel_km','electricity_kwh','lpg_kg','food_index','weekly_waste_kg']
FOOD_INDEX = {'vegan':1.0,'vegetarian':2.0,'non_vegetarian':3.0}

def _train():
    rng = np.random.default_rng(42)
    centers = np.array([[35,90,3,1,1],[120,180,6,2,3],[260,320,12,3,6]],dtype=float)
    data = np.vstack([rng.normal(c, [12,25,1.2,.25,.8], size=(120,5)) for c in centers])
    data = np.clip(data, 0, None)
    scaler = StandardScaler().fit(data)
    model = KMeans(n_clusters=3, random_state=42, n_init=10).fit(scaler.transform(data))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH); joblib.dump(scaler, SCALER_PATH)
    return model, scaler

def _load():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists(): return _train()
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

def predict_cluster(distance,electricity,lpg,food='vegetarian',waste=0):
    model,scaler = _load()
    print("Cluster centres:", scaler.inverse_transform(model.cluster_centers_))
    row = np.array([[float(distance)*4.345,float(electricity),float(lpg),FOOD_INDEX.get(food,2.0),float(waste)]])
    return int(model.predict(scaler.transform(row))[0])

def cluster_label(cluster):
    return {
        0: 'Moderate activity profile',
        1: 'Higher activity profile',
        2: 'Lower activity profile'
    }.get(int(cluster), 'Activity profile')