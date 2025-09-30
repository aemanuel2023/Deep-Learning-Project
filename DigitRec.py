
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import sklearn

from sklearn.model_selection import train_test_split


import tensorflow.keras.backend as K
import warnings
warnings.filterwarnings('ignore')

autodev = pd.read_csv('auto-mpg.csv')
print('This is the first rowa:\n', autodev.head())

print('This is the shape: \n', autodev.shape, '\n')

print('This is the info:\n')
print(autodev.info())

#the horsepower is the wrong datatype
print('\n This is the description:\n')
print(autodev.describe())

print(autodev['horsepower'].unique())

#since the number of entries, the entries with question marks were removed in excel
autodev1 = pd.read_csv('auto-mpg1.csv')
autodev1.info()
print(autodev1.shape)



#Select only the numeric columns for correlation colculation
numeric_auto = autodev1.select_dtypes(include=[np.number])

plt.subplots(figsize = (15, 5))
for i, col in enumerate(['cylinders', 'origin']):
    plt.subplot(1, 2, i + 1)
    x = numeric_auto.groupby(col)['mpg'].mean()
    x.plot.bar()
    plt.xticks(rotation = 0)
plt.tight_layout()
plt.show()

#correlation analysis
plt.figure(figsize=(8,8))
sns.heatmap(numeric_auto.corr() > 0.9,
           annot=True,
           cbar = False)
plt.show()

"""
displacement has a strong correlation with the 
number of cylinders and with the weight, so it 
needs to be removed
"""
autodev1.drop('displacement', axis = 1, inplace = True)

#Splitting the data into independent variables and
#the dependent variable
features = autodev1.drop(['mpg','car name'], axis = 1)
target = autodev1['mpg'].values

X_train, X_val, y_train, y_val = train_test_split(features, target,
                                                    test_size = 0.2,
                                                    random_state = 22)
X_train.shape, X_val.shape, y_train.shape, y_val.shape

#Use tensorflow to create a data pipeline for training and validation
AUtO = tf.data.experimental.AUTOTUNE

train_ds = (tf.data.Dataset
            .from_tensor_slices((X_train, y_train))
            .batch(64)
            .prefetch(AUtO)
            )
val_ds = (tf.data.Dataset
          .from_tensor_slices((X_val, y_val))
          .batch(64)
          .prefetch(AUtO))

train_ds1 = (tf.data.Dataset
            .from_tensor_slices((X_train, y_train))
            .batch(32)
            .prefetch(AUtO)
            )

val_ds1 = (tf.data.Dataset
          .from_tensor_slices((X_val, y_val))
          .batch(32)
          .prefetch(AUtO))

model = keras.Sequential([
    layers.Dense(256, activation = 'relu', input_shape = [6]),
    layers.BatchNormalization(),
    layers.Dense(256, activation = 'relu'),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(1, activation = 'relu'),
])

model.compile(
    loss = 'mae',
    optimizer= 'adam',
    metrics = ['mape']
)

model.summary()

history = model.fit(train_ds,
                    epochs = 50,
                    validation_data = val_ds)

history1 = model.fit(train_ds,
                    epochs = 50,
                    validation_data = val_ds1)

history_df = pd.DataFrame(history.history)
print(history_df.head())
print('\n')

history1_df = pd.DataFrame(history1.history)
print(history1_df.head())

history_df.loc[:, ['loss','val_loss']].plot()
history_df.loc[:, ['mape', 'val_mape']].plot()
plt.show()

history1_df.loc[:, ['loss','val_loss']].plot()
history1_df.loc[:, ['mape', 'val_mape']].plot()
plt.show()
