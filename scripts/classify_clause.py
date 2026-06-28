"""
Run locally (light dep — requests only).

Calls the demo API exposed by notebooks/serve_demo.py running on Kaggle, via
the Cloudflare quick tunnel URL it prints. Only works while that Kaggle
session is alive — this is a session-lived demo, not a persistent service.

Usage:
    python scripts/classify_clause.py --url https://<random>.trycloudflare.com \\
        --clause "Either party may terminate this Agreement upon 30 days written notice."
"""
import argparse

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Cloudflare tunnel URL printed by serve_demo.py")
    parser.add_argument("--clause", required=True, help="Contract clause text to classify")
    args = parser.parse_args()

    resp = requests.post(f"{args.url.rstrip('/')}/classify", json={"clause": args.clause}, timeout=60)
    resp.raise_for_status()
    result = resp.json()
    print(f"Predicted category: {result['label']}")
    print(f"Latency: {result['latency_sec']:.2f}s")


if __name__ == "__main__":
    main()
