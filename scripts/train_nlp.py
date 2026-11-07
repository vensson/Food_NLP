"""Training and Evaluation script for Intent Classification and Entity Extraction (Section 12)."""
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from nlp.intent_classification.classifier import IntentClassifier
from nlp.entity_extraction.rule_extractor import RuleBasedEntityExtractor
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor


def train_and_eval_intent_models():
    with open("datasets/train.json", "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open("datasets/val.json", "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("datasets/test.json", "r", encoding="utf-8") as f:
        test_data = json.load(f)

    train_texts = [d["text"] for d in train_data]
    train_labels = [d["intent"] for d in train_data]

    test_texts = [d["text"] for d in test_data]
    test_labels = [d["intent"] for d in test_data]

    results = {}

    # 1. Train Baseline SVM
    print("--- Training Baseline Linear SVM ---")
    svm_clf = IntentClassifier(model_type="baseline_svm")
    svm_clf.fit(train_texts, train_labels)
    svm_preds = [svm_clf.predict(t) for t in test_texts]

    acc_svm = accuracy_score(test_labels, svm_preds)
    p_svm, r_svm, f1_svm, _ = precision_recall_fscore_support(test_labels, svm_preds, average="macro", zero_division=0)
    svm_clf.save("models/intent_baseline_svm.joblib")

    results["baseline_svm"] = {
        "accuracy": round(acc_svm, 4),
        "macro_precision": round(p_svm, 4),
        "macro_recall": round(r_svm, 4),
        "macro_f1": round(f1_svm, 4),
    }

    # 2. Train Baseline Logistic Regression
    print("--- Training Baseline Logistic Regression ---")
    lr_clf = IntentClassifier(model_type="baseline_logreg")
    lr_clf.fit(train_texts, train_labels)
    lr_preds = [lr_clf.predict(t) for t in test_texts]

    acc_lr = accuracy_score(test_labels, lr_preds)
    p_lr, r_lr, f1_lr, _ = precision_recall_fscore_support(test_labels, lr_preds, average="macro", zero_division=0)
    lr_clf.save("models/intent_baseline_logreg.joblib")

    results["baseline_logreg"] = {
        "accuracy": round(acc_lr, 4),
        "macro_precision": round(p_lr, 4),
        "macro_recall": round(r_lr, 4),
        "macro_f1": round(f1_lr, 4),
    }

    # 3. Evaluate Entity Extraction on test set
    print("--- Evaluating Entity Extraction ---")
    extractor = RuleBasedEntityExtractor()
    correct_entities = 0
    total_gold_entities = 0
    total_pred_entities = 0

    for d in test_data:
        gold = d.get("entities", {})
        preds = extractor.extract(d["text"])

        for k, v in gold.items():
            total_gold_entities += 1
            if k in preds:
                # Compare canonical or partial string
                if str(v).lower() in str(preds[k]).lower() or str(preds[k]).lower() in str(v).lower():
                    correct_entities += 1

        total_pred_entities += len(preds)

    p_ner = correct_entities / max(1, total_pred_entities)
    r_ner = correct_entities / max(1, total_gold_entities)
    f1_ner = 2 * (p_ner * r_ner) / max(1e-6, (p_ner + r_ner))

    results["entity_extraction"] = {
        "precision": round(p_ner, 4),
        "recall": round(r_ner, 4),
        "f1": round(f1_ner, 4)
    }

    with open("models/evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("Training and Evaluation finished successfully!")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    train_and_eval_intent_models()

