"""Smoke test for the prediction service.

Start the container first:
    docker run -it --rm -p 9696:9696 capstone-pm:latest

Then, from the repo root:
    python smoke_test.py
"""
import time

import requests

BASE_URL = "http://localhost:9696"
THRESHOLD = 0.40

# Machine operating within normal parameters -> expect no failure
HEALTHY_SAMPLE = {
    "type": "M",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 25,
}

# OSF-like profile: low quality, low rpm, high torque, worn tool -> expect failure
RISKY_SAMPLE = {
    "type": "L",
    "air_temperature": 299.0,
    "process_temperature": 309.0,
    "rotational_speed": 1350,
    "torque": 52.0,
    "tool_wear": 220,
}


def wait_for_service(timeout_s=60):
    """Poll /health until the service answers or the timeout expires."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=2)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError(f"Service not healthy after {timeout_s}s")


def check_prediction(sample, expected_prediction):
    response = requests.post(f"{BASE_URL}/predict", json=sample, timeout=5)
    assert response.status_code == 200, f"Unexpected status: {response.status_code}"

    result = response.json()
    probability = result["failure_probability"]
    prediction = result["failure_prediction"]

    assert prediction == expected_prediction, (
        f"Expected {expected_prediction}, got {prediction} (p={probability})"
    )
    if expected_prediction == 1:
        assert probability >= THRESHOLD
    else:
        assert probability < THRESHOLD
    return probability


if __name__ == "__main__":
    wait_for_service()

    p_healthy = check_prediction(HEALTHY_SAMPLE, expected_prediction=0)
    p_risky = check_prediction(RISKY_SAMPLE, expected_prediction=1)

    print("SMOKE TEST PASSED")
    print(f"  healthy machine: p(failure) = {p_healthy:.3f} -> prediction 0")
    print(f"  risky machine:   p(failure) = {p_risky:.3f} -> prediction 1")
