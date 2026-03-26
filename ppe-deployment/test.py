import sys
import requests

URL = "http://localhost:8080/predict"


def main():
    if len(sys.argv) < 2:
        print("Usage: python test.py <image_path>")
        return

    image_path = sys.argv[1]

    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(URL, files=files)

    print(f"Status: {response.status_code}")

    if response.status_code != 200:
        print(response.text)
        return

    data = response.json()

    print("\n--- Site Summary ---")
    summary = data["site_summary"]
    print(f"Workers detected : {summary['total_workers']}")
    print(f"Compliant        : {summary['compliant']}")
    print(f"Non-compliant    : {summary['non_compliant']}")
    print(f"Compliance rate  : {summary['compliance_rate_pct']}%")

    print("\n--- Worker Results ---")

    for idx, worker in enumerate(data["workers"], start=1):
        verdict = worker["verdict"]
        missing_required = worker["missing_required_ppe"]
        missing_optional = worker["missing_optional_ppe"]

        print(f"\nWorker {idx}: {verdict}")

        if missing_required:
            print(f"  Missing required PPE : {missing_required}")
        else:
            print("  Required PPE         : OK")

        if missing_optional:
            print(f"  Missing optional PPE : {missing_optional}")
        else:
            print("  Optional PPE         : OK")


if __name__ == "__main__":
    main()