# AI Fake News Detector

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![AI](https://img.shields.io/badge/AI-Machine%20Learning-orange)

Flag suspicious headlines as real or fake with a Naive Bayes classifier trained from scratch on built-in real and fake headline examples.

## Features

- Naive Bayes classifier implemented from scratch
- Built-in real vs fake headline training set
- Log-probability scores for both classes
- Check any headline from the command line

## How to Run

```bash
python3 ai_fake_news_detector.py
python3 ai_fake_news_detector.py --headline "secret miracle cure doctors dont want you to know"
```

No extra packages are needed — Python 3.8+ standard library only. No API keys required.

## Example Output

```
AI Fake News Detector (Naive Bayes)
Headline: scientists publish new study on ocean temperatures
Prediction: REAL
Scores: {'real': -29.274, 'fake': -34.978}
```

## Author

**Shabd Vyas** — Junior AI Engineer

- GitHub: [github.com/shabdvyas](https://github.com/shabdvyas)
- Portfolio: [shabdvyas.in](https://shabdvyas.in)
