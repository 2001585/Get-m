import os
import sys
import json
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tests.relationship_inference_test as rit


def _slice_list(data, count):
    return data[:count]


def apply_quick_patches():
    # Shrink test size
    _orig_rel_interference = rit.generate_interference

    def _relations_small():
        return [
            "John is friends with Mike",
            "Mike works at Acme Corporation",
            "Sarah is John's sister",
            "Sarah is a doctor"
        ]

    def _relation_questions_small():
        direct = [
            ("Who is John friends with?", "Mike"),
            ("Where does Mike work?", "Acme Corporation")
        ]

        indirect = [
            ("What does John's sister do for a living?", "doctor"),
            ("Where does John's friend work?", "Acme Corporation")
        ]

        return direct, indirect

    def _rel_interference_small(count=50):
        return _orig_rel_interference(min(count, 5))

    rit.generate_relationships = _relations_small
    rit.generate_relation_questions = _relation_questions_small
    rit.generate_interference = _rel_interference_small

    # Remove sleeps to speed up the quick check
    rit.time.sleep = lambda *_args, **_kwargs: None


def main():
    apply_quick_patches()

    result = {
        "model": "getm_relationship_quick_check",
        "relationship_inference": None
    }

    try:
        result["relationship_inference"] = rit.run_relationship_inference_test(
            "getm",
            interference_level=5
        )
    except Exception as exc:
        result["relationship_inference"] = {"error": str(exc)}

    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results"))
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(results_dir, f"getm_relationship_quick_check_{timestamp}.json")

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Quick check results saved: {result_path}")


if __name__ == "__main__":
    main()
