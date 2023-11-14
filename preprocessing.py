import pandas as pd 
import numpy as np 

def min_max_scaling(df):
    # copy the dataframe
    df_norm = df.copy()
    # apply min-max scaling
    for column in df_norm.columns:
        df_norm[column] = (df_norm[column] - df_norm[column].min()) / (df_norm[column].max() - df_norm[column].min())

    return df_norm

def split_df(df_normalized, ratio = 0.8):
    index = int(ratio * len(df))
    df_training = df_normalized.iloc[:index].to_numpy()
    df_testing = df_normalized.iloc[index:].to_numpy()
    return df_training, df_testing

def split_train_test(x_array, y_array, ratio = 0.8):
    '''
    returns:
        x_train, x_test, y_train, y_test arrays
    '''
    x_train = x_array[:int(ratio*len(x_array))]
    x_test = x_array[int(ratio*len(x_array)):]
    y_train = y_array[:int(ratio*len(y_array))]
    y_test = y_array[int(ratio*len(y_array)):]
    return x_train, x_test, y_train, y_test



def split_input_target(df, timesteps = 1, fcm_concat = True):
    '''
    Recieves a df and splits it into input output
    Args:
        df : type pd.DataFrame
        timesteps: int, the time distance to predict
        fcm_concat: boolean, whether to concat x and y in order to be used with the neural fcm
    Returns:
        x, y numpy arrays
    '''
    y = df.iloc[timesteps:].to_numpy()
    x = df.iloc[:-timesteps].to_numpy()
    if fcm_concat:
        y = np.concatenate([x,y], axis = -1)
    return x,y



