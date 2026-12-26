# Driver Drowsiness Detection

Classifies a short video clip of a driver's face as drowsy or not drowsy. Built for the Data Slayer data science competition.

![Illustration of the four kinds of clips: focus, talking, yawning, microsleep](docs/images/drowsy.jpg)

*Illustration. The dataset is not included.*

## Data

120 training clips from 15 people, 30 face frames per clip. Each person was recorded from the front and the side while focusing, talking, yawning and in microsleep. Yawning and microsleep count as drowsy.

## Method

```mermaid
flowchart LR
    V["30 face frames"] --> C["ResNet18<br/>features per frame"] --> L["LSTM<br/>over time"] --> M["Max over time"] --> O["Drowsy or not"]
```

- ResNet18 with ImageNet weights, early layers frozen
- Augmentation on training clips only: flip, crop, brightness and contrast, blur, noise, rotation
- **Split by person:** nobody in the validation set appears in training

## Results

| Split | Validation F1 |
|---|---:|
| 1 | 1.00 |
| 2 | 0.79 |
| 3 | 0.92 |
| **Mean** | **0.90 ± 0.09** |

Each split holds out 3 people (24 clips).

## Limitations

- The validation set is small, and each score is the best epoch, so the numbers are optimistic. The spread between splits shows how much they depend on who is held out.
- The notebook was run interactively on Kaggle and does not run cleanly from top to bottom.
- It also contains a variant with extra heads for action and camera angle that has no recorded results.

## Run

The notebook [`drowsiness_resnet18_lstm.ipynb`](drowsiness_resnet18_lstm.ipynb) expects a Kaggle GPU with the frame folders and a label CSV; change the paths to use your own data.

## Tech stack

Python, PyTorch, torchvision, OpenCV, scikit-learn.
