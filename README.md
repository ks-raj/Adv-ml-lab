# Adv-ml-lab

Advanced Machine Learning Lab programs — Part A and Part B.

Short, easy-to-learn, exam-oriented Python programs. Each program uses only the
imports given in the lab script, runs from the terminal, and has its output
screenshot saved in the [`screenshots/`](screenshots/) folder with the lab number.

## Part A

| Lab | Program | File | Dataset | Output |
|---|---|---|---|---|
| A-1 | Decision Tree classifier, pruning, performance evaluation | [`PartA_1_decision_tree.py`](PartA_1_decision_tree.py) | Wine | Accuracy 0.963 before and after pruning (max_depth=3), confusion matrix |
| A-2 | k-NN classification, experiment with different k | [`PartA_2_knn.py`](PartA_2_knn.py) | Breast Cancer | k = 1 to 11, best accuracy 0.9766 at k = 11 |
| A-3 | Linear Regression using gradient descent | [`PartA_3_linear_regression.py`](PartA_3_linear_regression.py) | Diabetes (BMI) | Slope, intercept, MSE, R2 score |
| A-4 | Logistic Regression for binary classification | [`PartA_4_logistic_regression.py`](PartA_4_logistic_regression.py) | Iris | Accuracy 1.0, confusion matrix |
| A-5 | Binary logistic regression, odds and odds ratios | [`PartA_5_logistic_odds.py`](PartA_5_logistic_odds.py) | Titanic | Accuracy 0.7321, coefficient and odds ratio per feature |
| A-6 | Naive Bayes classifier | [`PartA_6_naive_bayes.py`](PartA_6_naive_bayes.py) | Iris | Accuracy, confusion matrix, classification report |
| A-7 | Support Vector Machine with different kernels | [`PartA_7_svm.py`](PartA_7_svm.py) | Breast Cancer | linear 0.9561, poly 0.8684, rbf 0.9825 |
| A-8 | Support Vector Regression with different kernels | [`PartA_8_svr.py`](PartA_8_svr.py) | Diabetes | MSE, RMSE and R2 for linear / poly / rbf kernels |

## Part B

| Lab | Program | File | Dataset | Output |
|---|---|---|---|---|
| B-1 | Ensemble learning: Random Forest and Gradient Boosting | [`PartB_1_ensemble.py`](PartB_1_ensemble.py) | Iris | Both accuracy 1.0, confusion-matrix heatmaps, feature importance plot |
| B-2 | Clustering using k-Means and DBSCAN, visualize clusters | [`PartB_2_clustering.py`](PartB_2_clustering.py) | make_blobs | Cluster labels, noise points, cluster plot |
| B-3 | Feedforward ANN for handwritten digit recognition | [`PartB_3_ann_digits.py`](PartB_3_ann_digits.py) | MNIST | Test accuracy 97.53%, accuracy plot |
| B-4 | RNN/LSTM model for sentiment analysis | [`PartB_4_rnn_sentiment.py`](PartB_4_rnn_sentiment.py) | IMDB movie reviews | Test accuracy 0.8469, predicted sentiment, accuracy/loss plot |
| B-5 | MLP with backpropagation, effect of learning rate and hidden-layer size | [`PartB_5_mlp.py`](PartB_5_mlp.py) | Iris | Accuracy table for learning rates 0.001 / 0.01 / 0.1 and hidden neurons 5 / 10 / 20 |

## Output Screenshots

Every program output is saved in [`screenshots/`](screenshots/), named by lab
number, for example:

- `screenshots/PartA_1_decision_tree_output.png`
- `screenshots/PartB_3_ann_digits_output.png`
- `screenshots/PartB_4_rnn_sentiment_output.png`

Plots are also saved there, for example `PartB_1_confusion_matrix.png`,
`PartB_2_clusters.png`, `PartB_3_accuracy.png` and
`PartB_4_accuracy_loss.png`.

![Part B-4 LSTM IMDB output](screenshots/PartB_4_rnn_sentiment_output.png)

## Requirements

Install all imports used in the lab programs:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

## How to Run

Open a terminal in this folder and run any program:

```bash
python3 PartA_1_decision_tree.py
python3 PartB_4_rnn_sentiment.py
```

Programs were created and run in the terminal using the `nano` editor:

```bash
nano PartA_1_decision_tree.py
python3 PartA_1_decision_tree.py
```

> Note: TensorFlow needs a CPU with AVX support. On a virtual machine without
> AVX flags it crashes with an illegal-instruction error. On such a machine the
> TensorFlow programs (Part B-3 and Part B-4) can be run under QEMU emulation:
>
> ```bash
> qemu-x86_64 -cpu max /usr/bin/python3 PartB_4_rnn_sentiment.py
> ```
