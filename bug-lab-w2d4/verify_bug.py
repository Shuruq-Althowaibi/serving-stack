import httpx
import sys

BASE_URL = "http://localhost:8000"

def test_embeddings_guard():
    r = httpx.post(f"{BASE_URL}/v1/embeddings", json={})
    if r.status_code != 400:
        print(f"[FAIL] expected 400 on CPU, got {r.status_code}")
        return False
    detail = r.json().get("detail", "")
    if "GPU" not in detail:
        print(f"[FAIL] expected 'GPU' mentioned in error detail, got: {detail}")
        return False
    print("[PASS] embeddings endpoint correctly blocks CPU execution with 400 and clear message")
    return True

if __name__ == "__main__":
    if test_embeddings_guard():
        print("\nGREEN CHECK: PASS")
        sys.exit(0)
    else:
        print("\nGREEN CHECK: FAIL")
        sys.exit(1)
