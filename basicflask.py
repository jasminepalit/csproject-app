from flask import Flask, request, jsonify

app = Flask(__name__)

def add_numbers(a, b):
    return a + b

@app.route("/api/add", methods=["POST"])
def add():
    data = request.get_json()
    a = data["a"]
    b = data["b"]

    result = add_numbers(a, b)

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)
