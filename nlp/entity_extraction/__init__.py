"""Named Entity Recognition & Slot Extraction Module (Section 7.3).

Explicitly separates:
1. RuleBasedEntityExtractor (Lexicon + Gazetteer + Regex Money & Negation rules)
2. MLSequenceNERModel (Supervised BIO Token Classification using feature-rich LogisticRegression / Linear chain)
3. HybridEntityExtractor (Combines Rule-based precision for numbers/constraints with ML NER span detection)
"""
from nlp.entity_extraction.rule_extractor import RuleBasedEntityExtractor
from nlp.entity_extraction.ml_ner import MLSequenceNERModel
from nlp.entity_extraction.hybrid_extractor import HybridEntityExtractor

__all__ = [
    "RuleBasedEntityExtractor",
    "MLSequenceNERModel",
    "HybridEntityExtractor",
]

