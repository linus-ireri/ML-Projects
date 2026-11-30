"""
Week 11 HPC Assignment
University Enquiry Classification
Algorithm: Multinomial Naive Bayes
Uses Python standard library only.
"""

from collections import Counter, defaultdict
import math
import socket
import sys

training_data = [
    ("How do I apply for admission?", "admissions"),
    ("What are the admission requirements?", "admissions"),
    ("When does university admission open?", "admissions"),
    ("How can I submit my application?", "admissions"),
    ("What documents are needed for admission?", "admissions"),
    ("How do I check my admission status?", "admissions"),
    ("How much are the tuition fees?", "fees"),
    ("Where can I pay my semester fees?", "fees"),
    ("Can I get a fee structure?", "fees"),
    ("How do I check my fee balance?", "fees"),
    ("What is the accommodation fee?", "fees"),
    ("When is the fee payment deadline?", "fees"),
    ("Which degree programmes are available?", "programmes"),
    ("Does the university offer computer science?", "programmes"),
    ("What courses are available in engineering?", "programmes"),
    ("Tell me about mathematics programmes.", "programmes"),
    ("Can I study information technology?", "programmes"),
    ("What undergraduate courses are offered?", "programmes"),
    ("Where can I get student support?", "services"),
    ("How do I obtain my student identification card?", "services"),
    ("Where is the student support office?", "services"),
    ("How can I access the library?", "services"),
    ("How do I contact the student welfare office?", "services"),
    ("Where can I get academic assistance?", "services"),
]

test_data = [
    ("How can I join the university?", "admissions"),
    ("What is my outstanding fee balance?", "fees"),
    ("Tell me about available degree courses.", "programmes"),
    ("How can I access student welfare services?", "services"),
]

def tokenize(text):
    # Simple whitespace tokenisation, with punctuation removed.
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return cleaned.split()

class_counts = Counter()
word_counts = defaultdict(Counter)
vocabulary = set()

for sentence, label in training_data:
    class_counts[label] += 1
    for word in tokenize(sentence):
        word_counts[label][word] += 1
        vocabulary.add(word)

total_documents = len(training_data)
classes = sorted(class_counts)

def predict(sentence):
    scores = {}
    for label in classes:
        score = math.log(class_counts[label] / total_documents)
        total_words = sum(word_counts[label].values())
        for word in tokenize(sentence):
            probability = (word_counts[label][word] + 1) / (
                total_words + len(vocabulary)
            )
            score += math.log(probability)
        scores[label] = score
    return max(scores, key=scores.get)

print("=" * 58)
print("UNIVERSITY ENQUIRY CLASSIFICATION")
print("Week 11 HPC Assignment")
print("=" * 58)
print(f"Execution host: {socket.gethostname()}")
print(f"Python version: {sys.version.split()[0]}")
print("Algorithm: Multinomial Naive Bayes")
print(f"Training samples: {len(training_data)}")
print(f"Testing samples: {len(test_data)}")
print(f"Categories: {', '.join(classes)}")
print("\nPREDICTIONS")
print("-" * 58)

correct = 0
for sentence, actual in test_data:
    predicted = predict(sentence)
    correct += int(predicted == actual)
    print(f"Enquiry: {sentence}")
    print(f"Actual category: {actual}")
    print(f"Predicted category: {predicted}")
    print()

accuracy = 100 * correct / len(test_data)
print("-" * 58)
print(f"Correct predictions: {correct}/{len(test_data)}")
print(f"Test accuracy: {accuracy:.2f}%")
print("Program completed successfully.")
print("=" * 58)
