"""
Serializers for the classifier API
"""

from rest_framework import serializers


class AbstractInputSerializer(serializers.Serializer):
    """Serializer for input abstract text"""
    abstract = serializers.CharField(
        min_length=50,
        max_length=10000,
        help_text="Research paper abstract text (minimum 50 characters)"
    )


class PredictionOutputSerializer(serializers.Serializer):
    """Serializer for prediction output"""
    category = serializers.CharField()
    confidence = serializers.FloatField()
    confidence_scores = serializers.DictField(
        child=serializers.FloatField()
    )


class ClassificationResponseSerializer(serializers.Serializer):
    """Serializer for full classification response"""
    success = serializers.BooleanField()
    abstract_preview = serializers.CharField()
    prediction = PredictionOutputSerializer()