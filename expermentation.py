import pandas as pd 
df = pd.read_csv("Secondproject.py/house.csv")
#print(df.head())
#print(df.info())
numeric_df = df.select_dtypes(include=["int64", "float64"])

corr = numeric_df.corr()

print(
    corr["SalePrice"]
    .sort_values(ascending=False)
    .head(15)
)
features = [ "OverallQual", "GrLivArea", "GarageCars", "GarageArea",
             "TotalBsmtSF", "1stFlrSF", "FullBath",
               "TotRmsAbvGrd", "YearBuilt", "YearRemodAdd", "MasVnrArea", "Fireplaces"]
X = df[features]
X = X.fillna(X.median())
y = df["SalePrice"]
#print(X.shape)
#print(y.shape)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
from sklearn.linear_model import LinearRegression 
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
print(y_pred[:10])
"""comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print(comparison.head(10))"""
from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor(
          max_depth = 5,
    random_state=42
)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred_dt)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_dt))
r2 = r2_score(y_test, y_pred_dt)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)
print("Train Score:", dt.score(X_train, y_train))
print("Test Score:", dt.score(X_test, y_test))
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test) 
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred_dt)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2 = r2_score(y_test, y_pred_rf)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)
print("Train Score rf:", rf.score(X_train, y_train))
print("Test Score rf:", rf.score(X_test, y_test))
import pandas as pd

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)



