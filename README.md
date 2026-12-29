# Moodline — Emotion Classification Using Deep Learning

Moodline is a Deep Learning and Natural Language Processing (NLP) application that identifies emotions expressed in text. It classifies user input into six different emotion categories using a trained **Bidirectional GRU (Gated Recurrent Unit)** model.

The project explores and compares different recurrent neural network architectures — Simple RNN, LSTM, and GRU — before developing an advanced stacked Bidirectional GRU model for emotion classification.

The trained model is deployed using **FastAPI**, with an interactive web interface that allows users to enter text and receive real-time emotion predictions along with confidence scores.

## 🚀 Live Demo

**[Try Moodline — Live Application](https://sentiment-analysis-wqkl.onrender.com)**

**[View Source Code on GitHub](https://github.com/anshikait/Sentiment-Analysis)**

## 🎯 Emotion Categories

The model classifies text into six emotion categories:

| Emotion | Description |
|---|---|
| 😢 Sadness | Expressions of sadness or disappointment |
| 😄 Joy | Happiness, excitement, and positive feelings |
| ❤️ Love | Affection, care, and emotional attachment |
| 😠 Anger | Frustration, irritation, or anger |
| 😨 Fear | Expressions of anxiety or fear |
| 😲 Surprise | Unexpected events or astonishment |

## 🧠 Project Workflow

The project follows a two-phase model development approach.

### Phase 1: Foundational RNN Architectures

Implemented and evaluated three recurrent neural network architectures to understand their performance in sequential text classification.

**1. Simple RNN**
- Implemented stacked SimpleRNN layers.
- Explored sequential information processing.
- Established a foundational baseline.

**2. LSTM (Long Short-Term Memory)**
- Implemented stacked LSTM layers.
- Used gated memory mechanisms to capture longer-term dependencies.
- Compared its performance against the Simple RNN.

**3. GRU (Gated Recurrent Unit)**
- Implemented stacked GRU layers.
- Explored a computationally efficient gated recurrent architecture.
- Evaluated its classification performance.

### Phase 2: Advanced Bidirectional GRU

Based on the foundational model comparison, an advanced stacked Bidirectional GRU architecture was developed.

**Architecture:**

- Embedding Layer (300-dimensional embeddings)
- Bidirectional GRU (128 units, return sequences enabled)
- Dropout (0.5)
- Bidirectional GRU (64 units)
- Dropout (0.5)
- Dense Output Layer (6 neurons, Softmax activation)

The Bidirectional GRU processes text sequences in both forward and backward directions, allowing the model to capture contextual information from both sides of a sequence.

The final Softmax layer produces probability scores for all six emotion categories, and the emotion with the highest predicted probability is selected.

## ⚙️ Dataset & Preprocessing

**Dataset:** [Dair-AI Emotion Dataset — Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)

The dataset contains text samples annotated with six emotion labels.

Preprocessing pipeline:

1. Loaded training and testing data using Hugging Face Datasets.
2. Converted numerical labels into their corresponding emotion categories.
3. Performed exploratory data analysis (EDA) to understand class distribution.
4. Tokenized text using the Keras Tokenizer.
5. Configured a vocabulary limit of 10,000 words.
6. Converted text into numerical sequences.
7. Applied padding and truncation to a fixed sequence length of 50.
8. Converted labels into NumPy arrays.

**Additional training techniques:**
- Balanced class weights to address class imbalance.
- Early stopping to monitor validation loss and restore the best model weights.
- Dropout regularization to reduce overfitting.

## 📊 Model Evaluation

The foundational models were compared using test loss and classification accuracy.

The final Bidirectional GRU model was further evaluated using:

- Test loss and accuracy.
- Confusion matrix.
- Normalized confusion matrix for class-wise prediction analysis.
- Sample predictions on unseen sentences.
- Prediction confidence scores.

This evaluation helped examine class-wise performance and identify potential classification biases.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| NLP | Keras Tokenizer, Hugging Face Datasets |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning Utilities | Scikit-learn |
| Backend | FastAPI |
| API Validation | Pydantic |
| Model Serialization | Keras, Pickle |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Render |

## 🔌 FastAPI Backend & Deployment

After training, the Bidirectional GRU model and tokenizer were exported as reusable artifacts.

FastAPI was used to build a backend that loads the trained model and tokenizer when the application starts.

### Prediction Workflow

1. User enters a sentence through the web interface.
2. The frontend sends the text to the FastAPI backend.
3. The backend preprocesses and tokenizes the input.
4. The resulting sequence is padded to a fixed length of 50.
5. The trained Bidirectional GRU model generates predictions.
6. The API returns the predicted emotion, confidence score, and probability distribution across all six emotions.
7. The frontend displays the prediction.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web application |
| GET | `/health` | Checks server and model status |
| POST | `/predict` | Predicts emotion from input text |

### Example API Request

```json
{
  "text": "I am extremely happy today!"
}
```

### Example API Response

```json
{
  "text": "I am extremely happy today!",
  "predicted_emotion": "joy",
  "confidence": 0.92,
  "all_probabilites": {
    "sadness": 0.01,
    "joy": 0.92,
    "love": 0.03,
    "anger": 0.01,
    "fear": 0.01,
    "surprise": 0.02
  }
}
```

*The response values above are illustrative.*

## 📁 Project Structure

```text
Sentiment-Analysis/
│
├── Artifacts/
│   ├── BiGRU_Model.keras
│   └── tokenizer.pkl
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── Sentimental_Analysis.ipynb
├── main.py
├── requirements.txt
├── pyproject.toml
├── runtime.txt
└── README.md
```

## 💻 Running Locally

**1. Clone the repository**

```bash
git clone https://github.com/anshikait/Sentiment-Analysis.git
cd Sentiment-Analysis
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Start the FastAPI server**

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

**5. Open the application**

Visit:

```text
http://localhost:8000
```

FastAPI API documentation:

```text
http://localhost:8000/docs
```

*Ensure that the trained model and tokenizer artifacts are present in the `Artifacts/` directory before starting the server.*

## 🔮 Future Improvements

- Experiment with Transformer-based architectures such as BERT.
- Improve classification performance for underrepresented emotion classes.
- Perform more extensive hyperparameter tuning.
- Explore multilingual emotion classification.
- Introduce more comprehensive model evaluation and error analysis.

## 👩‍💻 Author

**Anshika Sharma**

[GitHub](https://github.com/anshikait) | [Project Repository](https://github.com/anshikait/Sentiment-Analysis) | [Live Application](https://sentiment-analysis-wqkl.onrender.com)
