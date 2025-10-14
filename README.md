# Dynamic Fuzzy Cognitive Map Optimization for Time Series Forecasting via Neural-FCM

This work focuses on time series forecasting, and is an extension of the application of Neural-FCM in [pattern recognition tasks](https://github.com/theotziol/neural-fcm). It is currently under revision for publishing in Soft Computing. 

## Table of Contents

- [Abstract](#abstract)
- [Installation](#instalation)
- [Usage](#usage)
- [License](#license)


## Abstract

Fuzzy Cognitive Map (FCM) learning commonly relies on evolutionary and swarm intelligence algorithms that utilize historical system data to estimate the weight matrix. Recent research has explored the integration of deep learning principles to overcome the limitations of traditional approaches. This study investigates the Neural-FCM framework for FCM learning and structural modeling in time series forecasting. Neural-FCM employs an ANN-based decoder comprising dense and convolutional layers to predict instance-specific weight matrices. The model is trained by embedding FCM reasoning within the loss function, penalizing matrix outputs that yield high inference errors, thereby encouraging the network to more accurately approximate concept dependencies. Both proprietary and publicly available energy-related benchmark datasets are used to evaluate multivariate time series forecasting performance. In the water demand forecasting task, Neural-FCM reduces the Mean Absolute Error (MAE) from 0.0414 to 0.0337, corresponding to an 18.6% improvement over baseline FCM approaches. Experimental results show that Neural-FCM offers notable improvements over state-of-the-art FCM methods, particularly in addressing static modeling constraints and capturing dynamic dependencies through instance-specific weight matrices. Moreover, the proposed method enhances forecasting accuracy while preserving the inherent interpretability of FCM reasoning, which is often lost in other FCM–ANN hybrid architectures. 

## Instalation

1. Clone the repository:

```bash
 git clone https://github.com/theotziol/neural-fcm.git
```

2. Download as a zip file

3. To use this project you must install the packages of **requirements.txt** file and having a **python 3.10 version (recommended)** installed on your machine. Once python and pip are installed run:

```bash
pip install -r requirements.txt
```

## Usage

### Folders

This repository contains the following folders:

1. In *data* folder are the open datasets and are imported in the [main.py](main.py) script. The employed datasets, besides the Water Demand dataset, can be also found online [Panama dataset](https://data.mendeley.com/datasets/byx7sztj59/1) and [ETT dataset](https://github.com/zhouhaoyi/ETDataset).
2. The *experiments* folder is used for storing the results as subfolders using the current datetime as folder's name.

### Code explanation

Information about python scripts:

1. [main.py](main.py): Is the main script that handles the experiments. It imports the Neural-FCM algorithm along with all the other necessary libraries for preprocessing, learning, post-processing and results storing.
2. [dynamic_fcm.py](dynamic_fcm.py): Contains the code for Neural-FCM. It handles the tf model creation, the loss function initialization and FCM inference.
3. [preprocessing.py](preprocessing.py): Contains the code for data preparation.
4. [fcm_libr_tensorflow.py](fcm_libr_tensorflow.py): Contains the tensorflow code for FCM supportive functions such as sigmoid.


## License

This project is licensed under the [MIT License](LICENSE.txt).

For more information you should contact the corresponding author/developer [**Theodoros Tziolas**](https://scholar.google.gr/citations?user=ww_3OmIAAAAJ&hl=el).
Email: <ttziolas@uth.gr>
