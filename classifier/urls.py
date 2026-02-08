from django.urls import path
from . import views

urlpatterns = [
    path('classify/', views.ClassifyAbstract.as_view(), name='classify'),
    path('health/', views.HealthCheck.as_view(), name='health'),
]