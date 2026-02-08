# ArXiv Research Paper Classifier API

A Django REST API that classifies research paper abstracts into academic categories using a fine-tuned BERT model.

## Categories
- Physics
- Mathematics
- Computer Science
- Biology
- Social Sciences

## Project Overview

This project was built following a complete ML pipeline:
1. **EDA** - Explored 50,000 ArXiv paper abstracts
2. **Preprocessing** - Text cleaning, tokenization, lemmatization
3. **Model Training** - Fine-tuned BERT (bert-base-uncased) achieving 91.84% accuracy
4. **Evaluation** - Precision, Recall, F1-score analysis
5. **API Development** - Django REST Framework

## Installation

### Prerequisites
- Python 3.10+
- pip

### Setup

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/arxiv-classifier-api.git
cd arxiv-classifier-api
```

2. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```
## Notebook model (!Important)
https://www.kaggle.com/code/velickovski/arxiv-iris 

4. Download the model files:
   - Download `bert_arxiv_classifier` folder from [Google Drive/Kaggle link]
   - Place it in `ml_model/bert_arxiv_classifier/`

5. Run migrations:
```bash
python manage.py migrate
```

6. Start the server:
```bash
python manage.py runserver
```

## API Usage

### Classify Abstract
**Endpoint:** `POST /api/classify/`

**Request:**
```json
{
    "abstract": "We present a novel deep learning approach for natural language processing using transformer architectures."
}
```

**Response:**
```json
{
    "success": true,
    "abstract_preview": "We present a novel deep learning...",
    "prediction": {
        "category": "computer_science",
        "confidence": 85.32,
        "confidence_scores": {
            "biology": 2.15,
            "computer_science": 85.32,
            "mathematics": 5.21,
            "physics": 6.18,
            "social_sciences": 1.14
        }
    }
}
```

### Health Check
**Endpoint:** `GET /api/health/`

## Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 91.84% |
| F1-Score (weighted) | 92.38% |
| Precision (weighted) | 93.48% |
| Recall (weighted) | 91.84% |

## Tech Stack
- **Backend:** Django, Django REST Framework
- **ML:** PyTorch, HuggingFace Transformers, BERT
- **Training:** TensorFlow/Keras (Kaggle)
- **Data:** ArXiv dataset (Cornell University)

## Project Structure
```
arxiv_classifier_api/
├── config/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── classifier/
│   ├── views.py
│   ├── urls.py
│   └── serializers.py
├── ml_model/
│   └── bert_arxiv_classifier/
│       ├── config.json
│       ├── vocab.txt
│       ├── label_config.json
│       └── pytorch_model.bin (download separately)
├── manage.py
├── requirements.txt
└── README.md
```
