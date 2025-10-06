# Loan Prediction Model Report

## Overview

This report summarizes the performance of various machine learning models for loan approval prediction.

## Model Comparison

| Model               |   Accuracy |   Precision |   Recall |   F1-Score |   ROC-AUC |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|
| logistic_regression |      0.62  |      0.5254 |   0.3924 |     0.4493 |    0.6646 |
| random_forest       |      0.595 |      0.4839 |   0.3797 |     0.4255 |    0.6171 |
| svm                 |      0.685 |      0.6538 |   0.4304 |     0.5191 |    0.6577 |
| xgboost             |      0.57  |      0.4521 |   0.4177 |     0.4342 |    0.6089 |
| lightgbm            |      0.58  |      0.4667 |   0.443  |     0.4545 |    0.633  |

## Detailed Results

### logistic_regression

#### Metrics

- **accuracy**: 0.6200
- **precision**: 0.5254
- **recall**: 0.3924
- **f1**: 0.4493
- **roc_auc**: 0.6646

#### Classification Report

```
{'0': {'precision': 0.6595744680851063, 'recall': 0.768595041322314, 'f1-score': 0.7099236641221374, 'support': 121.0}, '1': {'precision': 0.5254237288135594, 'recall': 0.3924050632911392, 'f1-score': 0.4492753623188406, 'support': 79.0}, 'accuracy': 0.62, 'macro avg': {'precision': 0.5924990984493328, 'recall': 0.5805000523067266, 'f1-score': 0.579599513220489, 'support': 200.0}, 'weighted avg': {'precision': 0.6065849260728453, 'recall': 0.62, 'f1-score': 0.6069675849098352, 'support': 200.0}}
```

### random_forest

#### Metrics

- **accuracy**: 0.5950
- **precision**: 0.4839
- **recall**: 0.3797
- **f1**: 0.4255
- **roc_auc**: 0.6171

#### Classification Report

```
{'0': {'precision': 0.644927536231884, 'recall': 0.7355371900826446, 'f1-score': 0.6872586872586872, 'support': 121.0}, '1': {'precision': 0.4838709677419355, 'recall': 0.379746835443038, 'f1-score': 0.425531914893617, 'support': 79.0}, 'accuracy': 0.595, 'macro avg': {'precision': 0.5643992519869098, 'recall': 0.5576420127628413, 'f1-score': 0.5563953010761521, 'support': 200.0}, 'weighted avg': {'precision': 0.5813101916783543, 'recall': 0.595, 'f1-score': 0.5838766121744845, 'support': 200.0}}
```

### svm

#### Metrics

- **accuracy**: 0.6850
- **precision**: 0.6538
- **recall**: 0.4304
- **f1**: 0.5191
- **roc_auc**: 0.6577

#### Classification Report

```
{'0': {'precision': 0.6959459459459459, 'recall': 0.8512396694214877, 'f1-score': 0.7657992565055762, 'support': 121.0}, '1': {'precision': 0.6538461538461539, 'recall': 0.43037974683544306, 'f1-score': 0.5190839694656488, 'support': 79.0}, 'accuracy': 0.685, 'macro avg': {'precision': 0.6748960498960499, 'recall': 0.6408097081284654, 'f1-score': 0.6424416129856125, 'support': 200.0}, 'weighted avg': {'precision': 0.6793165280665281, 'recall': 0.685, 'f1-score': 0.668346718124805, 'support': 200.0}}
```

### xgboost

#### Metrics

- **accuracy**: 0.5700
- **precision**: 0.4521
- **recall**: 0.4177
- **f1**: 0.4342
- **roc_auc**: 0.6089

#### Classification Report

```
{'0': {'precision': 0.6377952755905512, 'recall': 0.6694214876033058, 'f1-score': 0.6532258064516129, 'support': 121.0}, '1': {'precision': 0.4520547945205479, 'recall': 0.4177215189873418, 'f1-score': 0.4342105263157895, 'support': 79.0}, 'accuracy': 0.57, 'macro avg': {'precision': 0.5449250350555496, 'recall': 0.5435715032953238, 'f1-score': 0.5437181663837012, 'support': 200.0}, 'weighted avg': {'precision': 0.5644277855678999, 'recall': 0.57, 'f1-score': 0.5667147707979626, 'support': 200.0}}
```

### lightgbm

#### Metrics

- **accuracy**: 0.5800
- **precision**: 0.4667
- **recall**: 0.4430
- **f1**: 0.4545
- **roc_auc**: 0.6330

#### Classification Report

```
{'0': {'precision': 0.648, 'recall': 0.6694214876033058, 'f1-score': 0.6585365853658537, 'support': 121.0}, '1': {'precision': 0.4666666666666667, 'recall': 0.4430379746835443, 'f1-score': 0.45454545454545453, 'support': 79.0}, 'accuracy': 0.58, 'macro avg': {'precision': 0.5573333333333333, 'recall': 0.556229731143425, 'f1-score': 0.5565410199556541, 'support': 200.0}, 'weighted avg': {'precision': 0.5763733333333333, 'recall': 0.58, 'f1-score': 0.577960088691796, 'support': 200.0}}
```

