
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

seadat= pd.read_csv('MarineData.csv')
print(seadat.head())

seadat.shape

seadat.info()

seadat.describe()


# Select only numeric columns for correlation calculation
numeric_seadat = seadat.select_dtypes(include=['number'])

plt.subplots(figsize=(15, 5))
for i, col in enumerate(['WIND_SPEED', 'AIR_TEMP']):
    plt.subplot(1, 2, i+1)
    x = numeric_seadat.groupby(col).mean()['SEA_LVL_PRES']
    x.plot.bar()
    plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 8))
sns.heatmap(numeric_seadat.corr() > 0.9,
		annot=True,
		cbar=False)
plt.show()

#from sklearn.model_selection import train_test_split
features = seadat[['WIND_DIR', 'WIND_SPEED', 'AIR_TEMP', 'AIR_TEMP', 'DEW_PT_TEMP', 'SEA_SURF_TEMP']]
target = seadat['SEA_LVL_PRES']

X_train, X_val, \
    Y_train, Y_val = train_test_split(features, target,
                                      test_size=0.2,
                                      random_state=22)
X_train.shape, X_val.shape

AUTO = tf.data.experimental.AUTOTUNE

train_ds = (
    tf.data.Dataset
    .from_tensor_slices((X_train, Y_train))
    .batch(32)
    .prefetch(AUTO)
)

val_ds = (
    tf.data.Dataset
    .from_tensor_slices((X_val, Y_val))
    .batch(32)
    .prefetch(AUTO)
)


model = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=[6]),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(1, activation='relu')
])


model.compile(
    loss='mae',
    optimizer='adam',
    metrics=['mape']
)

print('This is the model', model.summary())

history = model.fit(train_ds,
                    epochs=50,
                    validation_data=val_ds)


history_seadat = pd.DataFrame(history.history)
print(history_seadat.head())

history_seadat.loc[:, ['loss', 'val_loss']].plot()
history_seadat.loc[:, ['mape', 'val_mape']].plot()
plt.show()