import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


import sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

exer = pd.read_csv('dailyActivity_merged.csv')
print(exer.head(), '\n')
print(exer.describe(), '\n')
print(exer.info(), '\n')

sns.pairplot(exer)
plt.show()

print(exer.shape, '\n')


numeric_exer = exer.select_dtypes(include=['number'])
corr = numeric_exer.corr()

print('This is the correlation coefficient: \n', corr)

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()

#These values were rounded to get a more succinct picture of the relation
#between these values and the dependent value, Calories
roundTrDis = round(exer['TrackerDist'])
roundVAD = round(exer['VeryActiveDist'])
roundMAD = round(exer['ModActiveDist'])
roundLAD = round(exer['LightActiveDist'])

plt.subplots(figsize=(15,5))
for i, col in enumerate([roundTrDis, roundVAD]):
    plt.subplot(1, 2,i+1)
    x = numeric_exer.groupby(col).mean()['Calories']
    x.plot.bar()
    plt.xticks(rotation = 0)
plt.tight_layout()
plt.show()

plt.subplots(figsize=(15,5))
for i, col in enumerate([roundMAD, roundLAD]):
    plt.subplot(1,2,i+1)
    x = numeric_exer.groupby(col).mean()['Calories']
    x.plot.bar()
    plt.xticks(rotation = 0)
plt.tight_layout()
plt.show()


target = exer['Calories'].values
features = exer[['TotalSteps', 'TrackerDist', 'VeryActiveDist', 'ModActiveDist', 'LightActiveDist', 'LightActiveDist']]
#features = exer[['TrackerDist', 'VeryActiveDist', 'ModActiveDist', 'LightActiveDist', 'LightActiveDist']]
#features = exer.drop(['ActivityDate', 'TotalSteps', 'Calories'], axis = 1)

X_train, X_val, y_train, y_val = train_test_split(features, target, test_size = 0.2, random_state = 22)

X_train.shape, X_val.shape

AUTO = tf.data.experimental.AUTOTUNE

train_ds = (
    tf.data.Dataset
    .from_tensor_slices((X_train, y_train))
    .batch(32)
    .prefetch(AUTO)
)

val_ds = (
    tf.data.Dataset
    .from_tensor_slices((X_val, y_val))
    .batch(32)
    .prefetch(AUTO)
)

model = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=[6]),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(1, activation='relu'),
])

model.compile(
    loss= 'mae',
    optimizer='adam',
    metrics=['mape']
)

print(model.summary())

history = model.fit(train_ds,
                    epochs=50,
                    validation_data=val_ds)

history_df = pd.DataFrame(history.history)
print(history_df.head())

history_df.loc[:,['loss', 'val_loss']].plot()
history_df.loc[:,['mape', 'val_mape']].plot()
plt.show()

