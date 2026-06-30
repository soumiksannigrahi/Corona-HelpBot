"""
Corona HelpBot - COVID-19 FAQ Chatbot
======================================
A chatbot that answers COVID-19 related questions using a neural network
trained on WHO (World Health Organization) data.

Architecture:
    - Input layer: Bag-of-words vector
    - Hidden layer 1: Dense(8 neurons)
    - Hidden layer 2: Dense(8 neurons)
    - Output layer: Dense(num_tags, softmax)

Uses TensorFlow 2 + Keras (migrated from TFLearn/TF1).
"""

import nltk
import numpy
import pickle
import random
import json
import os

# Suppress TensorFlow info/warning logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.stem.lancaster import LancasterStemmer
stemmer = LancasterStemmer()

# ─── Load Training Data ─────────────────────────────────────────────────────────

with open("WHO.json") as file:
    data = json.load(file)

# ─── Preprocess Data (or load from cache) ────────────────────────────────────────

try:
    with open("data.pickle", "rb") as f:
        words, l, training, output = pickle.load(f)
    print("[INFO] Loaded preprocessed data from cache (data.pickle)")
except:
    print("[INFO] Preprocessing training data...")

    words = []
    l = []
    docs_x = []
    docs_y = []

    # Convert each pattern into a list of words using nltk.word_tokenize
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            wrds = nltk.word_tokenize(pattern)
            words.extend(wrds)
            docs_x.append(wrds)
            docs_y.append(intent["tag"])

            if intent["tag"] not in l:
                l.append(intent["tag"])

    # Word Stemming — normalize words to their root form
    words = [stemmer.stem(w.lower()) for w in words if w != "?"]
    words = sorted(list(set(words)))
    l = sorted(l)

    # Create bag-of-words training vectors
    training = []
    output = []
    out_empty = [0 for _ in range(len(l))]

    for x, doc in enumerate(docs_x):
        bag = []
        wrds = [stemmer.stem(w) for w in doc]

        for w in words:
            if w in wrds:
                bag.append(1)
            else:
                bag.append(0)

        output_row = out_empty[:]
        output_row[l.index(docs_y[x])] = 1

        training.append(bag)
        output.append(output_row)

    # Convert to numpy arrays
    training = numpy.array(training)
    output = numpy.array(output)

    # Cache the preprocessed data
    with open("data.pickle", "wb") as f:
        pickle.dump((words, l, training, output), f)

    print(f"[INFO] Vocabulary size: {len(words)} words")
    print(f"[INFO] Number of tags: {len(l)}")
    print(f"[INFO] Training samples: {len(training)}")

# ─── Build the Neural Network Model ─────────────────────────────────────────────

MODEL_PATH = "model.keras"


def build_model(input_size, output_size):
    """Build a 2-hidden-layer neural network matching the original TFLearn architecture."""
    inputs = keras.Input(shape=(input_size,))
    x = keras.layers.Dense(8, activation="relu")(inputs)
    x = keras.layers.Dense(8, activation="relu")(x)
    outputs = keras.layers.Dense(output_size, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


model = build_model(len(training[0]), len(output[0]))

# ─── Train or Load the Model ────────────────────────────────────────────────────

try:
    model = keras.models.load_model(MODEL_PATH)
    print(f"[INFO] Loaded saved model from {MODEL_PATH}")
except:
    print("\n[INFO] Training the model...")
    print("=" * 60)

    model.fit(
        training,
        output,
        epochs=1000,
        batch_size=8,
        verbose=2  # Show one line per epoch
    )

    model.save(MODEL_PATH)
    print(f"\n[INFO] Model saved to {MODEL_PATH}")

# ─── Bag of Words Helper ────────────────────────────────────────────────────────


def bag_of_words(s, words):
    """Convert a sentence into a bag-of-words vector."""
    bag = [0 for _ in range(len(words))]

    s_words = nltk.word_tokenize(s)
    s_words = [stemmer.stem(word.lower()) for word in s_words]

    for se in s_words:
        for i, w in enumerate(words):
            if w == se:
                bag[i] = 1

    return numpy.array(bag)

# ─── Chat Loop ──────────────────────────────────────────────────────────────────


def chat():
    """Main chat loop — interact with the Corona HelpBot."""
    print("\n" + "=" * 60)
    print("  [*] Corona HelpBot - COVID-19 FAQ Assistant")
    print("  Based on WHO (World Health Organization) guidelines")
    print("=" * 60)
    print("Start talking with the bot and ask your")
    print("queries about Coronavirus (type 'quit' to stop)!")
    print("-" * 60 + "\n")

    while True:
        inp = input("You: ")
        if inp.lower() == "quit":
            print("\nStay safe! Goodbye.")
            break

        # Predict the tag
        bow = bag_of_words(inp, words)
        results = model.predict(bow.reshape(1, -1), verbose=0)[0]
        results_index = numpy.argmax(results)
        tag = l[results_index]

        # Only respond if confidence exceeds threshold
        if results[results_index] > 0.7:
            for tg in data["intents"]:
                if tg['tag'] == tag:
                    responses = tg['responses']
            print(f"Bot: {random.choice(responses)}\n")
        else:
            print("Bot: I am sorry but I can't understand. "
                  "Try rephrasing your question.\n")


if __name__ == "__main__":
    chat()
