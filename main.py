"""
🚀 SPAM DETECTION SYSTEM - Naive Bayes Classifier
Ek pure Python based spam detector jo probability use karta hai
"""

import re
from collections import defaultdict, Counter
import math
from dataclasses import dataclass


@dataclass
class ConfusionMatrix:
    """Track predictions for accuracy metrics"""
    true_positive = 0    # Spam predicted as Spam
    true_negative = 0    # Ham predicted as Ham
    false_positive = 0   # Ham predicted as Spam
    false_negative = 0   # Spam predicted as Ham
    
    def accuracy(self):
        """Calculate accuracy"""
        total = self.true_positive + self.true_negative + self.false_positive + self.false_negative
        if total == 0:
            return 0
        return (self.true_positive + self.true_negative) / total
    
    def precision(self):
        """Kitne % spam predictions actually spam the"""
        denominator = self.true_positive + self.false_positive
        if denominator == 0:
            return 0
        return self.true_positive / denominator
    
    def recall(self):
        """Kitne % actual spam ko catch kiya"""
        denominator = self.true_positive + self.false_negative
        if denominator == 0:
            return 0
        return self.true_positive / denominator
    
    def f1_score(self):
        """Harmonic mean of precision and recall"""
        p = self.precision()
        r = self.recall()
        if p + r == 0:
            return 0
        return 2 * (p * r) / (p + r)


class SpamDetector:
    """
    Naive Bayes Spam Filter
    
    Concept:
    - Learn word probabilities from training data
    - Calculate P(word|spam) and P(word|ham)
    - For new message: multiply all word probabilities
    - Compare final scores to decide
    """
    
    def __init__(self):
        self.spam_words = Counter()      # Spam me kitne words aaye
        self.ham_words = Counter()       # Ham me kitne words aaye
        self.spam_total = 0              # Total spam words count
        self.ham_total = 0               # Total ham words count
        self.spam_messages = 0           # Kitne spam messages dekhe
        self.ham_messages = 0            # Kitne ham messages dekhe
        
    def preprocess(self, text):
        """
        Message ko clean karo:
        - Lowercase karo
        - Special characters hata do
        - Words me split karo
        """
        text = text.lower()
        # Sirf letters aur numbers rakho
        text = re.sub(r'[^a-z0-9\s]', '', text)
        words = text.split()
        return words
    
    def train(self, messages, labels):
        """
        Training data se learn karo
        
        Args:
            messages: List of text messages
            labels: List of labels ('spam' or 'ham')
        
        Process:
        1. Har message ko preprocess karo
        2. Word count karo
        3. Stats save karo
        """
        for message, label in zip(messages, labels):
            words = self.preprocess(message)
            
            if label == 'spam':
                self.spam_messages += 1
                self.spam_total += len(words)
                self.spam_words.update(words)
            else:  # ham
                self.ham_messages += 1
                self.ham_total += len(words)
                self.ham_words.update(words)
    
    def get_word_probability(self, word, label):
        """
        P(word|label) calculate karo
        
        Formula:
        P(word|spam) = (spam_word_count + 1) / (total_spam_words + vocab_size)
        
        +1 (Laplace smoothing) -> agar koi word naye dataset me nahi aaya
        to zero probability na ho, thoda chance rakho
        
        vocab_size = spam_words ∪ ham_words (combined vocabulary)
        Kyuki smoothing ke liye total vocabulary use hona chahiye
        """
        # Combined vocabulary size (spam words + ham words)
        vocab_size = len(set(self.spam_words.keys()) | set(self.ham_words.keys()))
        
        if label == 'spam':
            word_count = self.spam_words.get(word, 0)
            total = self.spam_total
        else:  # ham
            word_count = self.ham_words.get(word, 0)
            total = self.ham_total
        
        # Laplace smoothing with combined vocabulary
        probability = (word_count + 1) / (total + vocab_size + 1)
        return probability
    
    def get_message_probability(self, words, label):
        """
        Complete message ke liye probability multiply karo
        
        Score = P(word1|label) × P(word2|label) × P(word3|label) ...
        
        Log multiplication use karte hain (numerical stability ke liye)
        """
        if not words:  # Empty message edge case
            return 0.0
        
        log_probability = 0.0
        for word in words:
            word_prob = self.get_word_probability(word, label)
            log_probability += math.log(word_prob)
        
        return log_probability
    
    def get_class_probability(self, label):
        """
        Prior probability: P(label) - class frequency
        """
        total = self.spam_messages + self.ham_messages
        if total == 0:
            return 0.5
        
        if label == 'spam':
            return self.spam_messages / total
        else:
            return self.ham_messages / total
    
    def classify(self, message):
        """
        Message ko 'spam' ya 'ham' me classify karo
        
        Process:
        1. Message preprocess karo
        2. Spam score calculate karo
        3. Ham score calculate karo
        4. Compare karke result de do
        """
        words = self.preprocess(message)
        
        # Prior probabilities
        p_spam = self.get_class_probability('spam')
        p_ham = self.get_class_probability('ham')
        
        # Final scores with Naive Bayes formula
        spam_score = math.log(p_spam) + self.get_message_probability(words, 'spam')
        ham_score = math.log(p_ham) + self.get_message_probability(words, 'ham')
        
        # Jiska score bada → wahi result
        if spam_score > ham_score:
            return 'SPAM', spam_score, ham_score
        else:
            return 'NOT SPAM', spam_score, ham_score


def print_header(text):
    """Pretty print function"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)


def main():
    print("\n")
    print("MAILSHIELD - Spam Detection System")
    print("\n")
    
    # Initialize detector
    detector = SpamDetector()
    
    # Training and Testing Dataset
    all_messages = [
        "win money now claim your prize",        # Spam (0)
        "limited offer win cash today",          # Spam (1)
        "hello how are you",                     # Ham (2)
        "let's meet tomorrow",                   # Ham (3)
        "click here to win big",                 # Spam (4)
        "hey bhai kal milte hai",               # Ham (5)
        "congratulations you won",              # Spam (6)
        "good morning dear friend",             # Ham (7)
        "exclusive offer get free cash",        # Spam (8)
        "thank god i found you",                # Ham (9)
    ]
    
    all_labels = [
        'spam', 'spam', 'ham', 'ham',
        'spam', 'ham', 'spam', 'ham', 'spam', 'ham'
    ]
    
    # STEP 1: Train/Test Split (70% / 30%)
    split_index = int(len(all_messages) * 0.7)
    train_messages = all_messages[:split_index]
    train_labels = all_labels[:split_index]
    test_messages = all_messages[split_index:]
    test_labels = all_labels[split_index:]
    
    print_header("TRAINING PHASE (70% DATA)")
    print(f"Training with {len(train_messages)} messages...")
    print(f"  • Spam messages: {train_labels.count('spam')}")
    print(f"  • Ham messages: {train_labels.count('ham')}\n")
    
    detector.train(train_messages, train_labels)
    
    print("Training Complete!\n")
    print("Learned Statistics:")
    print(f"  • Total SPAM words learned: {detector.spam_total}")
    print(f"  • Total HAM words learned: {detector.ham_total}")
    print(f"  • Unique SPAM words: {len(detector.spam_words)}")
    print(f"  • Unique HAM words: {len(detector.ham_words)}\n")
    
    # STEP 2 & 3: Testing Phase with Confusion Matrix
    print_header("TESTING PHASE (30% DATA)")
    print(f"Testing with {len(test_messages)} messages:\n")
    
    cm = ConfusionMatrix()
    
    for i, (message, actual_label) in enumerate(zip(test_messages, test_labels), 1):
        predicted_label, spam_score, ham_score = detector.classify(message)
        predicted_label = predicted_label.lower().replace('not spam', 'ham').replace('spam', 'spam')
        
        # Update confusion matrix
        if predicted_label == 'spam' and actual_label == 'spam':
            cm.true_positive += 1
        elif predicted_label == 'ham' and actual_label == 'ham':
            cm.true_negative += 1
        elif predicted_label == 'spam' and actual_label == 'ham':
            cm.false_positive += 1
        elif predicted_label == 'ham' and actual_label == 'spam':
            cm.false_negative += 1
        
        print(f"Test {i}:")
        print(f"   Message: \"{message}\"")
        print(f"   Expected: {actual_label.upper()} | Got: {predicted_label.upper()}")
        print(f"   Status: {'CORRECT' if (predicted_label == 'spam' and actual_label == 'spam') or (predicted_label == 'ham' and actual_label == 'ham') else 'WRONG'}")
        print()
    
    # 📊 Display Metrics
    print_header("PERFORMANCE METRICS")
    print(f"True Positive (Spam predicted as Spam): {cm.true_positive}")
    print(f"True Negative (Ham predicted as Ham): {cm.true_negative}")
    print(f"False Positive (Ham predicted as Spam): {cm.false_positive}")
    print(f"False Negative (Spam predicted as Ham): {cm.false_negative}\n")
    
    print(f"ACCURACY:  {cm.accuracy():.2%}")
    print(f"PRECISION: {cm.precision():.2%} (How accurate are spam predictions)")
    print(f"RECALL:    {cm.recall():.2%} (How many actual spams caught)")
    print(f"F1 SCORE:  {cm.f1_score():.4f} (Balance between Precision & Recall)\n")
    
    # STEP 4: Edge Case Testing
    print_header("EDGE CASE TESTING")
    edge_cases = [
        ("", "Empty message"),
        ("12345", "Only numbers"),
        ("xyz qwe abc", "Unknown words"),
        ("win", "Single word"),
    ]
    
    print("Testing edge cases:\n")
    for test_msg, case_name in edge_cases:
        try:
            result, spam_score, ham_score = detector.classify(test_msg)
            print(f"{case_name}: '{test_msg}'")
            print(f"   Result: {result}")
            print(f"   Status: Handled gracefully\n")
        except Exception as e:
            print(f"{case_name}: '{test_msg}'")
            print(f"   Error: {e}\n")
    
    # Interactive Mode
    print_header("INTERACTIVE MODE")
    print("Apna message likho (aur dekho AI kaise decide karta hai):")
    print("(Exit karne ke liye 'quit' likho)\n")
    
    while True:
        user_input = input("Your message: ").strip()
        
        if user_input.lower() == 'quit':
            print("\nThank you! Program closing...")
            break
        
        if not user_input:
            print("Please enter a message!\n")
            continue
        
        result, spam_score, ham_score = detector.classify(user_input)
        
        print(f"\nAI's Decision:")
        print(f"   Result: {result}")
        print(f"   Spam Score: {spam_score:.4f}")
        print(f"   Ham Score: {ham_score:.4f}")
        print(f"   Confidence: {abs(spam_score - ham_score):.4f}\n")


if __name__ == "__main__":
    main()
