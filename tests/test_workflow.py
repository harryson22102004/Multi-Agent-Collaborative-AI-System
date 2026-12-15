from workflow import route_after_review

def test_approved_review_ends_workflow():
    assert route_after_review({"status": "done", "iteration": 1}) == "done"

def test_unapproved_review_retries():
    assert route_after_review({"status": "coding", "iteration": 1}) == "coding"

def test_retry_limit_stops_workflow():
    assert route_after_review({"status": "coding", "iteration": 3}) == "done"
