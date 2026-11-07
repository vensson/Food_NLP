"""Intent Classification Module (Section 7.2).

Supported intents:
- GREETING
- GOODBYE
- FIND_FOOD
- ASK_PRICE
- ASK_INGREDIENTS
- ASK_DESCRIPTION
- ASK_SPICY_LEVEL
- ASK_FOOD_CATEGORY
- ASK_AVAILABILITY
- ASK_ALLERGENS
- RECOMMEND_FOOD
- RECOMMEND_COMBO
- ADD_TO_CART
- REMOVE_FROM_CART
- VIEW_CART
- CREATE_ORDER
- TRACK_ORDER
- ASK_RESTAURANT_INFO
- UNKNOWN
"""
from nlp.intent_classification.classifier import IntentClassifier, MultiIntentClassifier

__all__ = ["IntentClassifier", "MultiIntentClassifier"]

