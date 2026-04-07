# 🚀 Spam Detection System - Naive Bayes (From Scratch)

A Spam Detection system built completely from scratch in pure Python.

This project implements:

- Naive Bayes Classification
- Probability Theory
- Laplace Smoothing
- Log-space computation for numerical stability
- No machine learning libraries used

---

## 🧠 How It Works

1. The model learns word frequencies from labeled messages.
2. It calculates:
   - P(word | spam)
   - P(word | ham)
3. Uses Bayes theorem to compute final probability.
4. Compares spam score vs ham score to classify the message.

---

## 📚 Training Data

The model is trained using sample spam and ham messages.

Example spam:
- "win money now"
- "exclusive offer"

Example ham:
- "hello how are you"
- "let's meet tomorrow"

---

## 🧪 Features

- Training phase
- Testing phase
- Interactive mode
- Confidence score display
- Fully object-oriented implementation

--- -------

## ▶️ Run the Project

```bash
python main.py -----
