# Framingham Heart Disease Prediction

A Streamlit demo that predicts the `TenYearCHD` label from Framingham patient data. It includes the paper's MLP architecture and a smaller baseline model.

## Reference paper

The project follows the MLP architecture in ["Cardiovascular diagnostic detection using multilayer perceptron approach"](https://doi.org/10.1016/j.sasc.2026.200490) by R. B. Z. Auvee et al., published in *Systems and Soft Computing* in 2026.

The paper compares seven traditional machine-learning models with an MLP and a 1D-CNN on the 70,000-record Ulianova dataset. Its three-layer, 300-unit tanh MLP reports 94.5% mean accuracy and 0.99 ROC-AUC in five-fold cross-validation. This project uses that MLP architecture on Framingham data.

## Datasets

| | Paper | This project |
| --- | --- | --- |
| Dataset | [Sulianova Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) | [Framingham Heart Study dataset](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset) |
| Records | 70,000 | 4,240 |
| Target | `cardio` | `TenYearCHD` |

The paper's `cardio` label represents CVD present at examination. This project predicts a 10-year coronary heart disease outcome. Results from the two datasets are not directly comparable.

## Model architecture

Each model takes 15 features and returns one sigmoid score for `TenYearCHD`.

| **Model** | **Layer flow** | **Parameters** |
| :--- | :--- | ---: |
| **Paper MLP** | `15 → 300 tanh → 300 tanh → 300 tanh → 1 sigmoid` | 185,701 |
| **Baseline MLP** | `15 → 32 ReLU → 1 sigmoid` | 545 |

The Paper MLP applies L2 regularization (`0.001`) to its hidden layers. Both models use binary cross-entropy, Adam (`0.001`), batches of 32, and early stopping (up to 500 epochs, patience 10). Training uses balanced class weights.

## Data preparation

The notebook splits `data/framingham.csv` into stratified train, validation, and test sets (70/15/15, seed `42`). It imputes missing values, caps continuous-feature outliers using training-set IQR bounds, and standardizes the features. The final cell in `notebooks/framingham_mlp_final.ipynb` saves the trained models and preprocessing objects to `models/`.

## Test results

Held-out Framingham test results at a `0.50` classification threshold. Precision and recall are for the positive `TenYearCHD` class.

| Model | Accuracy | ROC-AUC | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Paper MLP | 65.41% | 0.7057 | 0.2520 | 0.6562 |
| Baseline MLP | 64.94% | 0.6701 | 0.2251 | 0.5417 |

The paper's reported scores were measured on the Ulianova dataset, not the Framingham data used here.

## Run

Python 3.12 is recommended. From the project root in PowerShell, create a local environment and install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Open `http://localhost:8501`, enter the patient fields, choose a model, and select **Compute score**. The class label uses a `0.50` threshold.

## Project layout

```text
app/app.py                    Streamlit app and prediction pipeline
requirements.txt               Project dependencies
data/framingham.csv           Framingham data used by the project
models/                       Saved models and preprocessing
notebooks/framingham_mlp_final.ipynb  Training and evaluation
```
