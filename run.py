"""Start the website locally:  python run.py   ->  http://127.0.0.1:5000"""
import warnings

warnings.filterwarnings("ignore")

from website import create_app  # noqa: E402

if __name__ == "__main__":
    print("Starting FinSight AI - the first launch trains the starter AI model (about 15 seconds)...")
    app = create_app()
    print("Ready:  http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
