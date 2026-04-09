import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


# 1. Load the dataset
housing = pd.read_csv('housing.csv')

# 2. Stratified Shuufle and Split

housing['income_cat'] = pd.cut(housing['median_income'] , bins = [0,1.5,3.0,4.5,6.0,np.inf], labels = [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)

for train_index , test_index in split.split(housing,housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat',axis = 1)
    strat_test_set = housing.loc[test_index].drop('income_cat',axis = 1)

# 3. Now, we will work on the copy of training data

housing = strat_train_set.copy()

# 4. Seperate Predictors(Features) and Labels

housing_features = housing.drop("median_house_value",axis = 1)
housing_labels = housing["median_house_value"].copy()

print(housing_features,housing_labels)

# 5. Seperate Numerical and Categorical Value
num_attributes = housing_features.drop('ocean_proximity',axis = 1).columns.tolist()
cat_attributes = ['ocean_proximity']

# 6. Making Pipelines

# Now make a pipeline for numerical columns

num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy = "median")),
    ("scaler",StandardScaler()),
])

# Now make a pipeline for categorical data

cat_pipeline = Pipeline([
    ("encoder",OneHotEncoder(handle_unknown = "ignore"))
])

# Construct the full pipeline

full_pipeline = ColumnTransformer([
    ("num",num_pipeline,num_attributes),
    ("cat",cat_pipeline,cat_attributes)
])

# 7. Transform the data

housing_prepared = full_pipeline.fit_transform(housing_features)
print(housing_prepared)

# 8. Training the model

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_pred = lin_reg.predict(housing_prepared)

lin_rmses = -cross_val_score(lin_reg,housing_prepared,housing_labels,scoring = "neg_root_mean_squared_error",cv = 10)
print(pd.Series(lin_rmses).describe())

#lin_rmse = root_mean_squared_error(housing_labels,lin_pred)
#print(f"The RMSE For Linear Regression Model is: {lin_rmse}\n")

# Decision Tree Regressor

dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared,housing_labels)
dec_reg_pred = dec_reg.predict(housing_prepared)
#dec_reg_rmse = root_mean_squared_error(housing_labels,dec_reg_pred)

dec_rmses = -cross_val_score(dec_reg,housing_prepared,housing_labels,scoring = "neg_root_mean_squared_error",cv = 10)
print(pd.Series(dec_rmses).describe())
#print(f"The RMSE For Decision Tree Regressor is: {dec_reg_rmse}\n")

# Random Forest Regressor

random_forest_reg = RandomForestRegressor()
random_forest_reg.fit(housing_prepared,housing_labels)
random_forest_reg_pred = random_forest_reg.predict(housing_prepared)
#random_forest_reg_rmse = root_mean_squared_error(housing_labels,random_forest_reg_pred)

random_rmses = -cross_val_score(random_forest_reg,housing_prepared,housing_labels,scoring = "neg_root_mean_squared_error",cv = 10)
print(pd.Series(random_rmses).describe())
#print(f"The RMSE For Random Forest Regressor is: {random_forest_reg_rmse}\n")