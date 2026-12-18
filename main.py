# Import libraries and folders
from dynamic_fcm import *
from preprocessing import *
import os
import pandas as pd
import numpy as np
import time
from matplotlib import pyplot as plt
from datetime import datetime
from graphs import *

data_folder = "data"
fig_folder = "figures"


data_water = os.path.join(data_folder,'skiathos','data_water.csv') # private dataset, not included
data_panama = os.path.join(data_folder, "panama", "continuous dataset.csv")
data_etd = os.path.join(data_folder, "ETDataset", "ETT-small")


df = pd.read_csv(data_water,sep=';',decimal=',') # private dataset, not included
indx = df["day"].astype(str) +'-'+ df["Month"].astype(str)
indx = indx.to_numpy()


df2 = pd.read_csv(data_panama, index_col="datetime")
df3_h1 = pd.read_csv(os.path.join(data_etd, "ETTh1.csv"), index_col="date")
df3_h2 = pd.read_csv(os.path.join(data_etd, "ETTh2.csv"), index_col="date")


split_ratio = 0.8
steps_ahead = [1]  # [1, 2, 4]
batch_sizes = [64]  # [64, 128]#[1, 64, 128]
l_slops = [1]  # [1,5, 10]

# x,y = split_input_target(df_norm)
# train_x, test_x, train_y, test_y = split_train_test(x,y)
# nfcm = neural_fcm(train_x.shape[-1],)
# nfcm.initialize_loss_and_compile('regression')
# callbacks = [keras.callbacks.EarlyStopping(monitor = 'val_loss', patience = 12, restore_best_weights=True)]
# history = nfcm.model.fit(train_x, train_y, batch_size=1, epochs = 500, validation_split = 0.2, callbacks = callbacks)
# predictions = nfcm.predict_regression(test_x)

# Assesment based-on multiple parameters
path = os.getcwd()
print("Path:", path, "\n"*3)
now = datetime.now()
dt_string = now.strftime("%d-%m-%Y-%H-%M")
os.makedirs(os.path.join("experiments", dt_string), exist_ok=True)
for r in range(2):
    os.chdir(path)
    folder_name = f"run {r}"
    os.mkdir(os.path.join("experiments", dt_string, folder_name))

    path_water = os.path.join("experiments", dt_string, folder_name, "water")
    os.mkdir(path_water)

    path_panama = os.path.join("experiments", dt_string, folder_name, "panama")
    os.mkdir(path_panama)

    # path_etd1 = os.path.join("experiments", dt_string, folder_name, "etd1")
    # os.mkdir(path_etd1)

    # path_etd2 = os.path.join("experiments", dt_string, folder_name, "etd2")
    # os.mkdir(path_etd2)
    for step in steps_ahead:
        for batch in batch_sizes:
            for l in l_slops:

                # data water (private)
                print(f'\nRun {r}, Step (fcm-iter) {step}, Batch {batch}, l {l}\nWater Dataset\n\n')
                df_norm = min_max_scaling(df)
                x, y = split_input_target(df_norm, step)
                train_x, test_x, train_y, test_y = split_train_test(x,y)
                nfcm = neural_fcm(train_x.shape[-1],fcm_iter=step, l_slope=l)
                nfcm.initialize_loss_and_compile('regression')
                time_callback = TimeHistory()
                callbacks = [keras.callbacks.EarlyStopping(monitor = 'val_loss', patience = 10, restore_best_weights=True), time_callback]
                history = nfcm.model.fit(train_x, train_y, batch_size=batch, epochs = 500, validation_split = 0.2, callbacks = callbacks)
                predictions = nfcm.predict_regression(test_x)
                nfcm.statistics_regression(df[df.columns[-1]].iloc[-len(test_y):].to_numpy(), df[df.columns[-1]].to_numpy())
                nfcm.statistics_regression_norm(test_y[:, -1])
                os.chdir(path)
                os.chdir(path_water)
                learning_plot(history, title = "Water Demand Training", name = f'step{step}_batch{batch}_l{l}',show = False)
                xticks = []
                for i in range(0, len(test_y), 50):
                    xticks.append(i)
                prediction_plot(test_y[:, -1], predictions, xticks, indx[-len(test_y):][xticks], 'water $m^3$ norm', True, f'step{step}_batch{batch}_l{l}',show = False)

                with open(f'stats_step{step}_batch{batch}_l{l}.txt', 'w') as f:
                    f.write(f'MSE = {nfcm.mse}\n')
                    f.write(f'MAE = {nfcm.mae}\n')
                    f.write(f'MAPE = {nfcm.mape}\n')
                    f.write(f'MSE (norm)= {nfcm.mse_norm}\n')
                    f.write(f'MAE (norm)= {nfcm.mae_norm}\n')
                    f.write(f'mean time per epoch = {np.mean(time_callback.times)} ms\n')
                    f.write(f'Epochs = {len(history.history["loss"])}')
                np.save(f'step{step}_batch{batch}_l{l}_{r}.npy', nfcm.predicted_matrices)
                

                os.chdir(path)
                
                # data panama
                print(
                    f"\nRun {r}, Step (fcm-iter) {step}, Batch {batch}, l {l}\nPanama Dataset\n\n"
                )
                df_norm = min_max_scaling(df2)
                default_cols = df_norm.columns
                columns_arrange = list(default_cols[1:])
                columns_arrange.append(default_cols[0])
                df_norm = df_norm[columns_arrange]

                x, y = split_input_target(df_norm, step)
                train_x, test_x, train_y, test_y = split_train_test(x, y)
                nfcm = neural_fcm(train_x.shape[-1], fcm_iter=step, l_slope=l)
                nfcm.initialize_loss_and_compile("regression")
                time_callback = TimeHistory()
                callbacks = [
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=10, restore_best_weights=True
                    ),
                    time_callback,
                ]
                history = nfcm.model.fit(
                    train_x,
                    train_y,
                    batch_size=batch,
                    epochs=500,
                    validation_split=0.2,
                    callbacks=callbacks,
                )
                predictions = nfcm.predict_regression(test_x)
                nfcm.statistics_regression(
                    df2[df2.columns[0]].iloc[-len(test_y) :].to_numpy(),
                    df2[df2.columns[0]].to_numpy(),
                )
                nfcm.statistics_regression_norm(test_y[:, -1])

        
                os.chdir(path_panama)
                learning_plot(history, name=f"step{step}_batch{batch}_l{l}", show=False)
                xticks = []
                for i in range(0, len(test_y[:500]), 50):
                    xticks.append(i)

                df2.index = pd.to_datetime(df2.index)
                prediction_plot(
                    test_y[:500, -1],
                    predictions[:500],
                    xticks,
                    df2.index[-len(test_y) :][xticks].strftime("%m-%d"),
                    "MWh norm",
                    True,
                    f"step{step}_batch{batch}_l{l}",
                    show=False,
                )

                with open(f"stats_step{step}_batch{batch}_l{l}.txt", "w") as f:
                    f.write(f"MSE = {nfcm.mse}\n")
                    f.write(f"MAE = {nfcm.mae}\n")
                    f.write(f"MAPE = {nfcm.mape}\n")
                    f.write(f"MSE (norm)= {nfcm.mse_norm}\n")
                    f.write(f"MAE (norm)= {nfcm.mae_norm}\n")
                    f.write(
                        f"mean time per epoch = {np.mean(time_callback.times)} ms\n"
                    )
                    f.write(f'Epochs = {len(history.history["loss"])}')
                np.save(f"step{step}_batch{batch}_l{l}_{r}.npy", nfcm.predicted_matrices)

                # data etd1
                # print(
                #     f"\nRun {r}, Step (fcm-iter) {step}, Batch {batch}, l {l}\nETD Dataset 1\n\n"
                # )
                # df_norm = min_max_scaling(df3_h1)
                # x, y = split_input_target(df_norm, step)
                
                # train_x, test_x, train_y, test_y = split_train_test(x, y)
                # nfcm = neural_fcm(train_x.shape[-1], fcm_iter=step, l_slope=l)
                # nfcm.initialize_loss_and_compile("regression")
                # time_callback = TimeHistory()
                # callbacks = [
                #     keras.callbacks.EarlyStopping(
                #         monitor="val_loss", patience=10, restore_best_weights=True
                #     ),
                #     time_callback,
                # ]
                # history = nfcm.model.fit(
                #     train_x,
                #     train_y,
                #     batch_size=batch,
                #     epochs=500,
                #     validation_split=0.2,
                #     callbacks=callbacks,
                # )
                # predictions = nfcm.predict_regression(test_x)
                # nfcm.statistics_regression(
                #     df3_h1[df3_h1.columns[-1]].iloc[-len(test_y) :].to_numpy(),
                #     df3_h1[df3_h1.columns[-1]].to_numpy(),
                # )
                # nfcm.statistics_regression_norm(test_y[:, -1])

                # os.chdir(path)
                # os.chdir(path_etd1)
                # learning_plot(history, name=f"step{step}_batch{batch}_l{l}", show=False)
                # xticks = []
                # for i in range(0, len(test_y[:5000]), 500):
                #     xticks.append(i)
                # df3_h1.index = pd.to_datetime(df3_h1.index)
                # prediction_plot(
                #     test_y[:5000, -1],
                #     predictions[:5000],
                #     xticks,
                #     df3_h1.index[-len(test_y) :][xticks].strftime("%m-%d"),
                #     "MWh norm",
                #     True,
                #     f"step{step}_batch{batch}_l{l}",
                #     show=False,
                # )

                # with open(f"stats_step{step}_batch{batch}_l{l}.txt", "w") as f:
                #     f.write(f"MSE = {nfcm.mse}\n")
                #     f.write(f"MAE = {nfcm.mae}\n")
                #     f.write(f"MAPE = {nfcm.mape}\n")
                #     f.write(f"MSE (norm)= {nfcm.mse_norm}\n")
                #     f.write(f"MAE (norm)= {nfcm.mae_norm}\n")
                #     f.write(
                #         f"mean time per epoch = {np.mean(time_callback.times)} ms\n"
                #     )
                #     f.write(f'Epochs = {len(history.history["loss"])}')
                # np.save(f"step{step}_batch{batch}_l{l}.npy", nfcm.predicted_matrices)

                # data etd2
                # print(
                #     f"\nRun {r}, Step (fcm-iter) {step}, Batch {batch}, l {l}\nETD Dataset 2\n\n"
                # )
                # df_norm = min_max_scaling(df3_h2)
                # x, y = split_input_target(df_norm, step)
                # train_x, test_x, train_y, test_y = split_train_test(x, y)
                # nfcm = neural_fcm(train_x.shape[-1], fcm_iter=step, l_slope=l)
                # nfcm.initialize_loss_and_compile("regression")
                # time_callback = TimeHistory()
                # callbacks = [
                #     keras.callbacks.EarlyStopping(
                #         monitor="val_loss", patience=10, restore_best_weights=True
                #     ),
                #     time_callback,
                # ]
                # history = nfcm.model.fit(
                #     train_x,
                #     train_y,
                #     batch_size=batch,
                #     epochs=500,
                #     validation_split=0.2,
                #     callbacks=callbacks,
                # )
                # predictions = nfcm.predict_regression(test_x)
                # nfcm.statistics_regression(
                #     df3_h2[df3_h2.columns[-1]].iloc[-len(test_y) :].to_numpy(),
                #     df3_h2[df3_h2.columns[-1]].to_numpy(),
                # )
                # nfcm.statistics_regression_norm(test_y[:, -1])

                # os.chdir(path)
                # os.chdir(path_etd2)
                # learning_plot(history, name=f"step{step}_batch{batch}_l{l}", show=False)
                # xticks = []
                # for i in range(0, len(test_y[:5000]), 500):
                #     xticks.append(i)

                # df3_h2.index = pd.to_datetime(df3_h2.index)
                # prediction_plot(
                #     test_y[:5000, -1],
                #     predictions[:5000],
                #     xticks,
                #     df3_h2.index[-len(test_y) :][xticks].strftime("%m-%d"),
                #     "MWh norm",
                #     True,
                #     f"step{step}_batch{batch}_l{l}",
                #     show=False,
                # )

                # with open(f"stats_step{step}_batch{batch}_l{l}.txt", "w") as f:
                #     f.write(f"MSE = {nfcm.mse}\n")
                #     f.write(f"MAE = {nfcm.mae}\n")
                #     f.write(f"MAPE = {nfcm.mape}\n")
                #     f.write(f"MSE (norm)= {nfcm.mse_norm}\n")
                #     f.write(f"MAE (norm)= {nfcm.mae_norm}\n")
                #     f.write(
                #         f"mean time per epoch = {np.mean(time_callback.times)} ms\n"
                #     )
                #     f.write(f'Epochs = {len(history.history["loss"])}')
                # np.save(f"step{step}_batch{batch}_l{l}.npy", nfcm.predicted_matrices)


# columns = df_norm.columns[2:]
# ys = df_norm[columns].iloc[1:].to_numpy()
# xs = df_norm[columns].iloc[:-1].to_numpy()
# ys2 = np.concatenate([xs, ys], axis = -1)


# train_x = xs[:int(len(xs)*0.7)]
# test_x = xs[int(len(xs)*0.7):]

# train_y = ys2[:int(len(ys)*0.7)]
# test_y = ys[int(len(ys)*0.7):]

# nfcm = neural_fcm(train_x.shape[-1], )
# nfcm.initialize_loss_and_compile('regression')
# callbacks = [keras.callbacks.EarlyStopping(monitor = 'val_loss', patience = 15, restore_best_weights=True)]
# history = nfcm.model.fit(train_x, train_y, batch_size=1, epochs = 500, validation_split = 0.2, callbacks = callbacks)
# predictions = nfcm.predict(test_x)


# xticks = []
# for i in range(0, len(test_y), 50):
#     xticks.append(i)
# prediction_plot(test_y[:, -1], predictions, xticks, df['period'].iloc[int(len(ys)*0.7):].iloc[xticks], 'water $m^3$ norm', False)

# df_norm2 = min_max_scaling(df2)
# default_cols = df_norm2.columns
# columns_arrange = list(default_cols[1:])
# columns_arrange.append(default_cols[0])
# df_norm2 = df_norm2[columns_arrange]

# ys_pnm = df_norm2.iloc[1:].to_numpy()
# xs_pnm = df_norm2.iloc[:-1].to_numpy()
# ys2_pnm = np.concatenate([xs_pnm, ys_pnm], axis = -1)


# train_x_pnm = xs_pnm[:int(len(xs_pnm)*0.7)]
# test_x_pnm = xs_pnm[int(len(xs_pnm)*0.7):]

# train_y_pnm = ys2_pnm[:int(len(ys_pnm)*0.7)]
# test_y_pnm = ys_pnm[int(len(ys_pnm)*0.7):]

# nfcm2 = neural_fcm(train_x_pnm.shape[-1], )
# nfcm2.initialize_loss_and_compile('regression')
# callbacks = [keras.callbacks.EarlyStopping(monitor = 'val_loss', patience = 15, restore_best_weights=True)]
# history = nfcm2.model.fit(train_x_pnm, train_y_pnm, batch_size=1, epochs = 500, validation_split = 0.2, callbacks = callbacks)
# predictions = nfcm2.predict(test_x_pnm)

# water_matrices = np.load('step1_batch1_l1.npy')


# fig, ((ax, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 9))

# im, cbar = heatmap(water_matrices[1,:,:,0], df.columns, df.columns,ax = ax, cmap = 'coolwarm')
# texts = annotate_heatmap(im, size = 8)
# ax.set_title('May')

# im, cbar = heatmap(water_matrices[60,:,:,0], df.columns, df.columns,ax = ax2, cmap = 'coolwarm')
# texts = annotate_heatmap(im, size = 8)
# ax2.set_title('July')

# im, cbar = heatmap(water_matrices[120,:,:,0], df.columns, df.columns,ax = ax3, cmap = 'coolwarm')
# texts = annotate_heatmap(im, size = 8)
# ax3.set_title('September')

# im, cbar = heatmap(water_matrices[200,:,:,0], df.columns, df.columns,ax = ax4, cmap = 'coolwarm')
# texts = annotate_heatmap(im, size = 8)
# ax4.set_title('December')

# plt.tight_layout()
# plt.savefig('weight_matrices.png', dpi = 600)
# plt.show()
