import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

out = Path("outputs")
out.mkdir(exist_ok=True)

df = pd.read_csv("data/raw/sold.csv")
counts = df["property_type"].value_counts()
rare = counts[counts < 20].index
df["property_type"] = df["property_type"].where(~df["property_type"].isin(rare), "Other")

features = ["suburb", "property_type", "beds", "baths"]
X = df[features]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df["suburb"]
)

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
     ["suburb", "property_type"]),
    ("num", "passthrough", ["beds", "baths"]),
])
model = Pipeline([("prep", prep), ("model", LinearRegression())])
model.fit(X_train, np.log(y_train))
pred = np.exp(model.predict(X_test))

typical = median_absolute_error(y_test, pred)
average = mean_absolute_error(y_test, pred)
print(f"Typical error ${typical:,.0f}")
print(f"Average error ${average:,.0f}")
print("Negative predictions", int((pred < 0).sum()))

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test / 1e6, pred / 1e6, c="#1f4e79", alpha=0.75)
top = max(y_test.max(), pred.max()) / 1e6
ax.plot([0, top], [0, top], color="#c45c26", linewidth=1)
ax.set_xlabel("Actual sale price ($ million)")
ax.set_ylabel("Predicted price ($ million)")
ax.set_title("Test sales: predicted vs actual")
fig.tight_layout()
fig.savefig(out / "predicted_vs_actual.png", dpi=150)
print("Saved outputs/predicted_vs_actual.png")