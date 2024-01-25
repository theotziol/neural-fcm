import tensorflow as tf 
import numpy as np 
import pandas as pd 
import os
from tensorflow import keras
from matplotlib import pyplot as plt

timeseries_folder = 'Dispense excel data'
csv = pd.read_csv(os.path.join(timeseries_folder, 'Dispense trial 2.csv'), names = ['variable', 'value', 'timestamp'],header = None, index_col=-1, parse_dates=True, na_values=['false', 'true', 'FALSE', 'TRUE'])


values = csv['value'].dropna().to_numpy()
values = values/values.max()

#Το σχήμα των δεδομένων θα δοθεί από αυτή τη μέθοδο
def create_time_window(array, n_past = 6):
    n_future = 1   
    trainX = []

    for i in range(n_past, len(array) - n_future +1):
        trainX.append(array[i - n_past:i])
    trainX = np.array(trainX)

    trainY =trainX[1:]
    trainX = trainX[:-1]
    return trainX, trainY

def sigmoid(x,l = 1):
    return 1/(1 + tf.math.exp(-x *l))

def custom_loss(true, predicted):
    attributes = true.shape[-1]//2
    x = true[:, :attributes]
    y = true[:, attributes:]
    for i in tf.range(2):

        x = x + tf.linalg.matmul(x,predicted[:, :, :, 0])
        x = sigmoid(x, 5)
        x = x[0]

    w1 = tf.constant(0.95)
    w2 = tf.constant(10.0)
    w3 = tf.constant(1.0)

    diagonal = tf.linalg.diag_part(predicted[:, :, :, 0])
    exp_diagonal = tf.constant(0.0, shape = (x.shape))


    error1 = tf.losses.MSE(x, y)
    error2 = tf.losses.MSE(x[:,-1], y[:, -1] )
    error3 = tf.losses.MSE(diagonal, exp_diagonal)
    return (w1*error1)+(w2*error2)+(w3*error3)


def predict_value(nn_output, test_tensor, l = 5, n_iter = 1):
    '''
    Args: 
    nn_output : The matrix output of the NN. The matrix output has shape (batch, rows, columns , value).
    test_tensor: The tensor containing the testing data that has shape (batch, columns) 
    l : the sigmoid slope
    '''
    predictions = []
    for i in range(len(test_tensor)):
        concepts = test_tensor[i][None, :]
        for n in range(n_iter):
            concepts = concepts + tf.linalg.matmul(concepts,nn_output[i, :, :, 0])
            concepts = sigmoid(concepts, l)
        predictions.append(concepts[0,-1])
    return predictions


train_x , train_y = create_time_window(values)

xs_train = train_x[:int(len(train_x)*0.9)]
xs_test = train_x[int(len(train_x)*0.9):]

ys_train = train_y[:int(len(train_y)*0.9)]
ys_test = train_y[int(len(train_y)*0.9):]

ys_train = np.concatenate([xs_train, ys_train], axis = -1)


inpt = keras.layers.Input(shape = (train_x.shape[-1],)) #(6,) 6 neurwnes eisodos
x1 = keras.layers.Dense(train_x.shape[-1], activation = 'relu')(inpt)
x1 = keras.layers.Dense(train_x.shape[-1]**2, activation = 'relu')(x1) #(36, neurwnes)
r1 = keras.layers.Reshape((train_x.shape[-1], train_x.shape[-1], 1))(x1) #
x1 = keras.layers.Conv2D(train_x.shape[-1]**2, (3,3), padding = 'same', activation = 'relu')(r1)
x1 = keras.layers.Conv2D(train_x.shape[-1], (1,1), padding = 'same', activation = 'tanh')(x1)
out = keras.layers.Conv2D(1, (1,1), padding = 'same', activation = 'tanh')(x1)
model = keras.Model(inputs = inpt, outputs = out)


model.compile(optimizer = tf.keras.optimizers.Adam(), loss = custom_loss)
callbacks = [keras.callbacks.EarlyStopping(monitor = 'val_loss', patience = 10, restore_best_weights=True)]
history = model.fit(xs_train, ys_train, batch_size=1, epochs = 500, validation_split = 0.2, callbacks = callbacks)

preds = model.predict(xs_test)
predictions = predict_value(preds, xs_test, n_iter =2)
error = tf.losses.MSE(predictions,ys_test[:, -1])


# plt.plot(ys_test[:, -1], label = 'actual')
# plt.plot(predictions, label = 'predicted')
# plt.legend()