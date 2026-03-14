#import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#import dataset
df=pd.read_csv("Linear regression\icecream.csv",encoding="latin-1")
print(df.head)

print("Missing values:",df.isna().sum())
print("Duplicates:",df.duplicated().sum())
#Feature selection
x=df[['Temperature']]
y=df['IceCreamsSold']
#Split dataset
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,random_state=1,test_size=0.2)
print("X train:",x_train)
print("X-test :",x_test)

#train model
from sklearn.linear_model import LinearRegression
ice= LinearRegression()
ice.fit(x_train,y_train)
#predict
print("Predictions:\n")
y_pred=ice.predict(x_test)
print(y_pred)
print("y test:\n",y_test)
#Evaluate
from sklearn.metrics import mean_squared_error,r2_score
print("R squared:",r2_score(y_test,y_pred))
print("mean squared error:",mean_squared_error(y_test,y_pred))
print("mean squared error:",np.sqrt(mean_squared_error(y_test,y_pred)))

#graphical
plt.scatter(x_test, y_test, color='blue', label='Actual')
plt.plot(x_test, y_pred, color='red', label='Regression Line')
plt.title("Linear Regression model")
plt.xlabel("Temperature")
plt.ylabel("IceCreamsSold")
plt.legend()
plt.show()









