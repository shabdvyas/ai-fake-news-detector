"""AI Fake News Detector — Naive Bayes classifier trained from scratch on
built-in real vs fake headline examples. Stdlib only."""
import argparse, math, re
from collections import Counter, defaultdict

TRAIN = [
    ("real", "scientists discover new species of frog in the amazon rainforest"),
    ("real", "government announces new funding for public schools this year"),
    ("real", "local team wins regional football tournament after final match"),
    ("real", "researchers publish study on climate change and ocean temperatures"),
    ("real", "city council approves plan to build a new public library"),
    ("fake", "shocking aliens landed in your city last night you wont believe"),
    ("fake", "secret miracle cure doctors dont want you to know about"),
    ("fake", "breaking celebrity gives away free money click now to claim"),
    ("fake", "unbelievable one trick to get rich overnight guaranteed"),
    ("fake", "warning this drink will change your life forever doctors hate it"),
]

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())

class Detector:
    def __init__(self):
        self.counts = defaultdict(Counter); self.labels = Counter(); self.vocab = set()
    def fit(self, data):
        for label, text in data:
            self.labels[label] += 1; words = tokenize(text)
            self.counts[label].update(words); self.vocab.update(words)
        self.total = sum(self.labels.values())
    def predict(self, text):
        words = tokenize(text); scores = {}
        for label in self.labels:
            logp = math.log(self.labels[label] / self.total)
            total = sum(self.counts[label].values())
            for w in words:
                logp += math.log((self.counts[label][w] + 1) / (total + len(self.vocab)))
            scores[label] = round(logp, 3)
        best = max(scores, key=scores.get)
        return best, scores

def main():
    p = argparse.ArgumentParser(description="AI Fake News Detector")
    p.add_argument("--headline", default="scientists publish new study on ocean temperatures")
    args = p.parse_args()
    d = Detector(); d.fit(TRAIN)
    label, scores = d.predict(args.headline)
    print("AI Fake News Detector (Naive Bayes)")
    print(f"Headline: {args.headline}")
    print(f"Prediction: {label.upper()}")
    print(f"Scores: {scores}")

if __name__ == "__main__":
    main()
