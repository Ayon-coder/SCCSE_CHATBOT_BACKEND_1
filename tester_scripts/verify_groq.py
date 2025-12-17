import requests
import json
import sys

def verify_chat():
    url = "http://localhost:8001/chat"
    headers = {"Content-Type": "application/json"}
    payload = {
        "message": "Hello from Groq verification!",
        "history": []
    }

    print(f"Sending request to {url}...")
    try:
        with requests.post(url, json=payload, headers=headers, stream=True) as response:
            if response.status_code == 200:
                print("Connection successful! Receiving stream:")
                content_received = False
                for chunk in response.iter_content(chunk_size=None):
                    if chunk:
                        print(chunk.decode("utf-8"), end="", flush=True)
                        content_received = True
                print("\n\nStream finished.")
                if not content_received:
                    print("Error: No content received in stream.")
                    sys.exit(1)
            else:
                print(f"Error: Status Code {response.status_code}")
                print(response.text)
                sys.exit(1)
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to server. Is it running?")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    verify_chat()
