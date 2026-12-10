"""Input-handling tests. Run: python tests/test_inputs.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from review_reader import clean_review, InvalidReviewError, word_list_predict

def bad(x, why):
    try: clean_review(x)
    except InvalidReviewError as e: print(f"ok   {why}: {e}"); return
    raise AssertionError(f"accepted bad input: {why}")

def test_all():
    bad(None, "missing review"); bad(42, "a number instead of text"); bad("   ", "blank text")
    bad("!!! 123 ???", "no words"); bad(["good"], "a list instead of a string")
    assert clean_review("  Great   phone \n") == "Great phone"; print("ok   extra spaces cleaned")
    assert len(clean_review("good " * 2000)) == 2000; print("ok   very long review trimmed, not rejected")
    assert word_list_predict(["great", "awful"]) == [1, 0]; print("ok   word list baseline")

if __name__ == "__main__":
    test_all(); print("all tests passed")
