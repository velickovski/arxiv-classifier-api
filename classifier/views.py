"""
API Views for ArXiv Abstract Classification
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.conf import settings

import json
import os
import numpy as np

# Global variables for model (loaded once)
_model = None
_tokenizer = None
_label_config = None


def load_model():
    """Load the BERT model and tokenizer (singleton pattern)"""
    global _model, _tokenizer, _label_config

    if _model is None:
        print("Loading model for the first time...")

        from transformers import BertTokenizer, BertForSequenceClassification
        import torch

        model_path = settings.ML_MODEL_PATH

        # Load label config first
        config_path = os.path.join(model_path, 'label_config.json')
        with open(config_path, 'r') as f:
            _label_config = json.load(f)

        num_labels = _label_config['num_classes']

        # Load tokenizer from saved files
        _tokenizer = BertTokenizer.from_pretrained(model_path)
        print("Tokenizer loaded!")

        # Check if PyTorch model exists
        pytorch_model_path = os.path.join(model_path, 'pytorch_model.bin')
        safetensors_path = os.path.join(model_path, 'model.safetensors')

        if os.path.exists(pytorch_model_path) or os.path.exists(safetensors_path):
            print("Loading fine-tuned PyTorch model...")
            _model = BertForSequenceClassification.from_pretrained(model_path)
        else:
            print("PyTorch model not found. Loading base BERT and TF weights...")

            # Load base BERT model
            _model = BertForSequenceClassification.from_pretrained(
                'bert-base-uncased',
                num_labels=num_labels
            )

            # Try to load classifier weights from TF model
            try:
                import tensorflow as tf
                import h5py

                h5_path = os.path.join(model_path, 'tf_model.h5')
                print(f"Loading classifier weights from: {h5_path}")

                with h5py.File(h5_path, 'r') as f:
                    # Navigate the h5 structure to find classifier weights
                    def print_structure(name, obj):
                        print(name)

                    # Find classifier weights - typical path in TF BERT
                    classifier_kernel = None
                    classifier_bias = None

                    def find_classifier(name, obj):
                        nonlocal classifier_kernel, classifier_bias
                        if 'classifier' in name.lower() and 'kernel' in name.lower():
                            classifier_kernel = np.array(obj)
                        if 'classifier' in name.lower() and 'bias' in name.lower():
                            classifier_bias = np.array(obj)

                    f.visititems(find_classifier)

                    if classifier_kernel is not None and classifier_bias is not None:
                        print(f"Found classifier kernel: {classifier_kernel.shape}")
                        print(f"Found classifier bias: {classifier_bias.shape}")

                        # Apply weights to PyTorch model
                        with torch.no_grad():
                            _model.classifier.weight.copy_(torch.tensor(classifier_kernel.T))
                            _model.classifier.bias.copy_(torch.tensor(classifier_bias))

                        print("Classifier weights loaded from TensorFlow model!")

                        # Save as PyTorch for future use
                        _model.save_pretrained(model_path)
                        print(f"Model saved in PyTorch format for future use")
                    else:
                        print("Warning: Could not find classifier weights in h5 file")
                        print("Using base BERT model (accuracy may be lower)")

            except Exception as e:
                print(f"Warning: Could not load TF weights: {e}")
                print("Using base BERT model (accuracy may be lower)")

        _model.eval()  # Set to evaluation mode
        print("Model loaded successfully!")

    return _model, _tokenizer, _label_config


def predict_category(abstract_text):
    """
    Predict the category of a research abstract
    """
    import torch
    import torch.nn.functional as F

    model, tokenizer, label_config = load_model()

    # Tokenize the input
    max_length = label_config.get('max_length', 256)
    inputs = tokenizer(
        abstract_text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors='pt'
    )

    # Get prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Convert to probabilities
    probabilities = F.softmax(logits, dim=-1).numpy()[0]

    # Get predicted class
    predicted_label = int(np.argmax(probabilities))

    # Map label to category name
    label_to_category = {int(k): v for k, v in label_config['label_to_category'].items()}
    predicted_category = label_to_category[predicted_label]

    # Build confidence scores for all categories
    confidence_scores = {}
    for label_id, category_name in label_to_category.items():
        confidence_scores[category_name] = float(probabilities[label_id])

    return {
        'predicted_category': predicted_category,
        'confidence': float(probabilities[predicted_label]),
        'all_scores': confidence_scores
    }


class ClassifyAbstract(APIView):
    """
    API endpoint to classify research paper abstracts

    POST /api/classify/
    Body: {"abstract": "Your research abstract text here..."}
    """

    def post(self, request):
        abstract = request.data.get('abstract', '').strip()

        if not abstract:
            return Response(
                {'error': 'Abstract text is required. Send {"abstract": "your text"}'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if len(abstract) < 50:
            return Response(
                {'error': 'Abstract too short. Please provide at least 50 characters.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            result = predict_category(abstract)

            return Response({
                'success': True,
                'abstract_preview': abstract[:200] + '...' if len(abstract) > 200 else abstract,
                'prediction': {
                    'category': result['predicted_category'],
                    'confidence': round(result['confidence'] * 100, 2),
                    'confidence_scores': {
                        k: round(v * 100, 2)
                        for k, v in result['all_scores'].items()
                    }
                }
            })

        except Exception as e:
            import traceback
            traceback.print_exc()
            return Response(
                {'error': f'Prediction failed: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

    def get(self, request):
        return Response({
            'endpoint': '/api/classify/',
            'method': 'POST',
            'description': 'Classify research paper abstracts into categories',
            'categories': ['biology', 'computer_science', 'mathematics', 'physics', 'social_sciences'],
            'usage': {
                'body': {'abstract': 'Your research paper abstract text here...'},
                'content_type': 'application/json'
            },
            'example': {
                'abstract': 'We present a novel deep learning approach for image classification using convolutional neural networks...'
            }
        })


class HealthCheck(APIView):
    """Health check endpoint"""

    def get(self, request):
        try:
            model, tokenizer, config = load_model()
            model_status = 'loaded'
        except Exception as e:
            model_status = f'error: {str(e)}'

        return Response({
            'status': 'healthy',
            'model_status': model_status,
            'categories': ['biology', 'computer_science', 'mathematics', 'physics', 'social_sciences']
        })