from flask import Flask, jsonify, render_template
from eda import run_analysis

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/data")
def data():
    result = run_analysis()
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)