from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error 

from operator import itemgetter

training_path = Path("Weather Training Data.csv")
training_data = pd.read_csv(training_path)

testing_path = Path("Weather Test Data.csv")
testing_data = pd.read_csv(testing_path) 

# prediction target and features
rainfall = training_data["Rainfall"]
features = ["MinTemp", "MaxTemp", "WindGustSpeed", "WindSpeed9am", 
            "WindSpeed3pm", "Humidity9am", "Humidity3pm", "Pressure9am", 
            "Pressure3pm", "Temp9am", "Temp3pm"]
weather_features = training_data[features].dropna()
rainfall_clean = rainfall.loc[weather_features.index].dropna()
weather_features_clean = weather_features.loc[rainfall_clean.index]

# prediction target and features for test data
rainfall_test = testing_data["Rainfall"]
weather_features_test = testing_data[features].dropna()
rainfall_clean_test = rainfall_test.loc[weather_features_test.index].dropna() 
weather_features_clean_test = weather_features_test.loc[rainfall_clean_test.index] 

# defining model and fitting 
def get_optimal_leaf_nodes(max_leaf_nodes):
    """Training model based on max_leaf_nodes and finding out optimal amount."""
    weather_model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=1)
    weather_model.fit(weather_features_clean, rainfall_clean) 

    # validate model
    prediction = weather_model.predict(weather_features_clean_test)
    mae = mean_absolute_error(rainfall_clean_test, prediction)
    return [mae, max_leaf_nodes]

results = []
for leaf_nodes in range(200, 320):
    result = get_optimal_leaf_nodes(leaf_nodes)
    results.append(result) 


results_sorted = sorted(results, key=itemgetter(0))
print(results_sorted) 

# range(10, 100_000, 10) => max_leaf_nodes: 210 with mae: 2.821008416720394
# range(200, 320) => max_leaf_nodes: 208 with mae: 2.8185504449034773 