import os
import sys
import json
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tests.memory_retention_test as mrt
import tests.relationship_inference_test as rit
import tests.conflict_resolution_test as crt


def _slice_list(data, count):
    return data[:count]


def apply_quick_patches():
    # Memory retention: reduce facts/questions/interference
    _orig_facts = mrt.generate_facts
    _orig_questions = mrt.generate_questions
    _orig_interference = mrt.generate_interference

    def _facts_small():
        return _slice_list(_orig_facts(), 3)

    def _questions_small():
        return _slice_list(_orig_questions(), 3)

    def _interference_small(count=50):
        return _orig_interference(min(count, 5))

    mrt.generate_facts = _facts_small
    mrt.generate_questions = _questions_small
    mrt.generate_interference = _interference_small

    # Relationship inference: reduce relations/questions/interference
    _orig_relations = rit.generate_relationships
    _orig_rel_questions = rit.generate_relation_questions
    _orig_rel_interference = rit.generate_interference

    def _relations_small():
        return _slice_list(_orig_relations(), 4)

    def _relation_questions_small():
        direct, indirect = _orig_rel_questions()
        return _slice_list(direct, 2), _slice_list(indirect, 2)

    def _rel_interference_small(count=50):
        return _orig_rel_interference(min(count, 5))

    rit.generate_relationships = _relations_small
    rit.generate_relation_questions = _relation_questions_small
    rit.generate_interference = _rel_interference_small

    # Conflict resolution: reduce interference only
    _orig_conf_interference = crt.generate_interference

    def _conf_interference_small(count=30):
        return _orig_conf_interference(min(count, 5))

    crt.generate_interference = _conf_interference_small


def run_quick_checks():
    apply_quick_patches()

    models = ["base", "vector", "tim", "getm"]
    results = {}

    for model in models:
        results[model] = {
            "model": model,
            "memory_retention": None,
            "relationship_inference": None,
            "conflict_resolution": None,
        }

        try:
            results[model]["memory_retention"] = mrt.run_memory_retention_test(model, interference_level=5)
        except Exception as exc:
            results[model]["memory_retention"] = {"error": str(exc)}

        try:
            results[model]["relationship_inference"] = rit.run_relationship_inference_test(model, interference_level=5)
        except Exception as exc:
            results[model]["relationship_inference"] = {"error": str(exc)}

        try:
            results[model]["conflict_resolution"] = crt.run_conflict_resolution_test(model)
        except Exception as exc:
            results[model]["conflict_resolution"] = {"error": str(exc)}

    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results"))
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(results_dir, f"quick_check_all_models_{timestamp}.json")

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Quick check results saved: {result_path}")
    return result_path


if __name__ == "__main__":
    run_quick_checks()
