
import requests
import json

from flask import Flask, render_template, request

app = Flask(__name__)

FASTAPI_URL = "http://127.0.0.1:8000/predict"


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None
    json_input = ""

    if request.method == "POST":

        json_input = request.form.get("json_input", "")

        try:
            # Convert text into Python dictionary
            input_data = json.loads(json_input)

            # Send JSON to FastAPI
            response = requests.post(
                FASTAPI_URL,
                json=input_data,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

        except json.JSONDecodeError:
            error = "Invalid JSON. Please check your input."

        except requests.exceptions.ConnectionError:
            error = "FastAPI server is not running."

        except requests.exceptions.RequestException as e:
            error = f"API Error: {e}"

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        result=result,
        error=error,
        json_input=json_input
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
