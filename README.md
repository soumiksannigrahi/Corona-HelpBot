# 🦠 Corona HelpBot

A COVID-19 FAQ chatbot powered by a neural network, trained on **WHO (World Health Organization)** data. Ask questions about coronavirus and get accurate, WHO-sourced answers instantly.

## How It Works

The chatbot uses a **2-hidden-layer neural network** (built with TensorFlow 2 + Keras) that predicts which category best matches your question, then responds with an appropriate answer from the training data.

### Architecture

```
Input (Bag of Words) → Dense(8, ReLU) → Dense(8, ReLU) → Dense(num_tags, Softmax) → Output
```

### Key Concepts

- **Bag of Words**: Converts your question into a numerical vector by checking which known words are present
- **Word Stemming**: Uses Lancaster Stemmer to reduce words to their root form (e.g., "running" → "run"), so you don't need to ask the exact same question as in the training data
- **Confidence Threshold**: Only responds when the model is >70% confident; otherwise asks you to rephrase

## Prerequisites

- Python 3.9+
- pip

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the chatbot**:
   ```bash
   python chatbot.py
   ```

   On first run, the model will train for 1000 epochs (takes ~1-2 minutes). After training, the model is saved and can be loaded on subsequent runs.

3. **Start chatting**! Ask questions like:
   - "What is coronavirus?"
   - "What are the symptoms of COVID-19?"
   - "How does the virus spread?"
   - "How can I prevent infection?"
   - "Should I wear a mask?"
   - "Is there a vaccine?"
   - "How long does recovery take?"

   Type `quit` to exit.

## Project Structure

```
Corona HelpBot/
├── chatbot.py          # Main chatbot script (training + inference)
├── WHO.json            # Training data (intents, patterns, responses)
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── data.pickle         # (Generated) Cached preprocessed training data
└── model.keras         # (Generated) Trained model weights
```

## Customizing

### Adding More Questions & Answers

Edit `WHO.json` to add new intents:

```json
{
    "tag": "your_new_topic",
    "patterns": [
        "Question variation 1",
        "Question variation 2",
        "Question variation 3"
    ],
    "responses": [
        "Answer 1 for this topic.",
        "Answer 2 for this topic."
    ]
}
```

After editing, **delete `data.pickle` and `model.keras`** so the chatbot retrains with the new data:

```bash
del data.pickle model.keras   # Windows
rm data.pickle model.keras    # Linux/Mac
python chatbot.py              # Retrain
```

### Improving Accuracy

- Add more **pattern variations** for each tag — the more diverse the training patterns, the better the model generalizes
- Increase `epochs` in `chatbot.py` if accuracy is low
- Add more training data to `WHO.json`

## Skipping Retraining

Once you're satisfied with the model's accuracy, uncomment the `try/except` block in `chatbot.py` to load the saved model instead of retraining every time:

```python
try:
    model = keras.models.load_model(MODEL_PATH)
    print("[INFO] Loaded saved model from", MODEL_PATH)
except:
    # training code here
```

## Data Source

All COVID-19 information is sourced from the [World Health Organization (WHO)](https://www.who.int/).

## License

This project is for educational purposes.
