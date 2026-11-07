"""Hybrid Entity Extractor (Section 7.3).

Combines:
1. RuleBasedEntityExtractor: Deterministic precision for numbers, budgets, person count, negation rules, and gazetteer aliases.
2. MLSequenceNERModel: Machine learning token classifier to discover unseen entity spans and validate ambiguous slots.
"""
from typing import Dict, Any, Optional
from nlp.entity_extraction.rule_extractor import RuleBasedEntityExtractor
from nlp.entity_extraction.ml_ner import MLSequenceNERModel
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor


class HybridEntityExtractor:
    """Combines rule-based gazetteer precision with statistical machine learning NER."""

    def __init__(self, ml_ner_path: Optional[str] = None):
        self.rule_extractor = RuleBasedEntityExtractor()
        self.ml_ner = MLSequenceNERModel(model_path=ml_ner_path)

    def extract(self, text: str) -> Dict[str, Any]:
        prep = VietnameseTextPreprocessor.preprocess(text)
        rule_entities = self.rule_extractor.extract(text)

        # If ML NER is trained, supplement missing slots
        if self.ml_ner.is_trained and prep.tokens:
            ml_entities = self.ml_ner.extract_entities(prep.tokens)
            for k, v in ml_entities.items():
                if k not in rule_entities:
                    rule_entities[k] = v

        return rule_entities

