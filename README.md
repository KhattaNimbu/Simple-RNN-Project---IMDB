# IMDb Sentiment Analysis with SimpleRNN

A Streamlit web application that predicts whether a movie review expresses
positive or negative sentiment. The app uses a TensorFlow/Keras SimpleRNN
model trained on the IMDb movie-review dataset.

## Features

- Analyze custom movie-review text through a web interface
- Predict positive or negative sentiment
- Display the model confidence and positive-sentiment score
- Validate missing input and invalid model output
- Use cached model and IMDb word-index resources

## Project Structure

```text
.
├── app.py                   # Streamlit application
├── simplernn.ipynb          # Data preparation and model training
├── embedding.ipynb          # Word-embedding experimentation
├── prediction.ipynb         # Model loading and prediction examples
├── simplernn_model.h5       # Trained Keras model
├── requirements.txt         # Python dependencies
└── README.md
```

## Model

The trained model uses:

- IMDb dataset with a 10,000-word vocabulary
- 500-token sequence length
- 128-dimensional embedding layer
- 64-unit `SimpleRNN` layer with `tanh` activation
- Sigmoid output for binary sentiment classification
- Adam optimizer and binary cross-entropy loss

Training is configured for up to 50 epochs with batch size 32 and a 20%
validation split. Early stopping monitors validation loss with a patience of
3 epochs and restores the best weights.

## Requirements

- Python 3.10 or 3.11
- `pip`
- Internet access on the first run, when the app downloads the IMDb
  word-index data

## Installation

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run the Application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually
<http://localhost:8501>. Enter a review and select **Analyze sentiment**.

## Retrain the Model

Open `simplernn.ipynb` in Jupyter or VS Code and run the cells. The notebook
saves the trained model as `simplernn_model.h5` in the project directory.
Restart the Streamlit app after replacing the model file.

```bash
pip install jupyter
jupyter notebook simplernn.ipynb
```

## How Prediction Works

1. The review is converted into lowercase word tokens.
2. Each token is mapped to an IMDb vocabulary index.
3. Unknown words are assigned the unknown-token index.
4. The sequence starts with the start token and is padded or truncated to
   500 tokens.
5. The model returns a score between 0 and 1. Scores at or above 0.5 are
   classified as positive; scores below 0.5 are classified as negative.
