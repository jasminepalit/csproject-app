
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

def main(symbol):
    import json
    import requests
    import pandas as pd
    from io import StringIO
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import r2_score

    import math, time
    import itertools
    from sklearn import preprocessing
    import datetime
    from operator import itemgetter
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_squared_error
    from math import sqrt
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Activation
    from tensorflow.keras.layers import LSTM
    from tensorflow.keras.models import load_model
    import keras
    import h5py
    import requests
    import os
    from datetime import date

    APIKEY = "c5bec8422db142e5bc1fa52753fef605"
    p = True
    look_back= 15
    save_model = False
    
    import json
    import os
    from datetime import date

    PREDICTIONS_FILE = "predictions/predictions.json"


    def load_predictions():
        if not os.path.exists(PREDICTIONS_FILE):
            return {}
        
        with open(PREDICTIONS_FILE, "r") as file:
            return json.load(file)

    def save_predictions(data):
        import os
        import json

        
        os.makedirs("predictions", exist_ok=True)

        temp_file = PREDICTIONS_FILE + ".tmp"

        with open(temp_file, "w") as file:
            json.dump(data, file, indent=4)

        os.replace(temp_file, PREDICTIONS_FILE)

    def save_prediction(symbol, date_str, value):
        data = load_predictions()  

        if symbol not in data:
            data[symbol] = {}


        data[symbol][date_str] = float(value)

        save_predictions(data)


    def get_saved_prediction(symbol):
        data = load_predictions()
        today = str(date.today())

        if symbol in data:
            if today in data[symbol]:
                return data[symbol][today]

        return None



    def build_request(parameters, base_url):
        request_string = base_url

        for key in parameters.keys():
            request_string += f"&{key}={parameters[key]}"

        if(p):
            print(f"Request built: {request_string}")
        return requests.get(request_string).text
    

    def get_data(symbol):
        parameters = {
            "apikey": APIKEY,
            "symbol": symbol,
            "interval": "1day",   
            "outputsize": 2000,
            "format": "json",
            "order": "desc"
        }

        basic_data = json.loads(build_request(parameters, "https://api.twelvedata.com/time_series?"))['values']
        rsi_data = json.loads(build_request(parameters, "https://api.twelvedata.com/rsi?"))['values']
        macd_data = json.loads(build_request(parameters, "https://api.twelvedata.com/macd?"))['values']

        rows = []
        for b, r, m in zip(basic_data, rsi_data, macd_data):
            rows.append([
                float(b['close']),
                float(r['rsi']),
                float(m['macd']),
                float(m['macd_signal']),
                float(m['macd_hist'])
            ])

        df = pd.DataFrame(rows, columns=['close', 'rsi', 'macd', 'macd_signal', 'macd_hist'])

        df = df.iloc[::-1]  

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(df)

        return scaled, scaler


    def create_dataset(dataset, look_back=15):
        dataX, dataY = [], []
        for i in range(len(dataset) - look_back - 1):

            a = dataset[i:(i + look_back), :]
            dataX.append(a)

            dataY.append(dataset[i + look_back, 0])

        return np.array(dataX), np.array(dataY)
    
    def train_model():
        data, scaler = get_data(symbol)

        X, Y = create_dataset(data, look_back)

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        Y_train, Y_test = Y[:split], Y[split:]

        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(look_back, X.shape[2])))
        model.add(LSTM(50))
        model.add(Dense(1))

        model.compile(loss='mean_squared_error', optimizer='adam')
        model.fit(X_train, Y_train, epochs=20, batch_size=1, verbose=1)

        # Predictions on test set
        Y_pred = model.predict(X_test)

        # Inverse transform BOTH y_true and y_pred
        temp_pred = np.zeros((len(Y_pred), data.shape[1]))
        temp_true = np.zeros((len(Y_test), data.shape[1]))

        temp_pred[:, 0] = Y_pred.flatten()
        temp_true[:, 0] = Y_test.flatten()

        Y_pred_inv = scaler.inverse_transform(temp_pred)[:, 0]
        Y_test_inv = scaler.inverse_transform(temp_true)[:, 0]

        # Calculate R^2
        r2 = r2_score(Y_test_inv, Y_pred_inv)

        print(f"R^2 Score: {r2:.4f}")

        if (save_model):
            model.save("models/" + symbol + "_" + str(date.today()) + ".keras")

        last_seq = data[-look_back:]
        last_seq = last_seq.reshape(1, look_back, X.shape[2])

        pred = model.predict(last_seq)
        
        # inverse transform only close
        temp = np.zeros((1, data.shape[1]))
        temp[0][0] = pred[0][0]
        pred_price = scaler.inverse_transform(temp)[0][0]

        save_prediction(symbol, str(date.today()), pred_price)

        return str(pred_price)
        
    
    saved = get_saved_prediction(symbol)
    model_path = symbol + "_" + str(date.today()) + ".keras"
    print(model_path)

    if saved is not None:
        print("Returning cached prediction")
        return str(saved)

    elif os.path.exists("models/" + model_path):
        if(p):
            print("Loading existing model")
        model = load_model("models/" + model_path)

        dataset, min_max_scaler = get_data(symbol)
        last_look_back_values = dataset['close'].values[-look_back:]
        last_look_back_values = last_look_back_values.reshape(1, look_back, 1)

        next_normalized_prediction = model.predict(last_look_back_values)
        next_price_prediction = min_max_scaler.inverse_transform(next_normalized_prediction)

        prediction = float(next_price_prediction[0][0])

        save_prediction(symbol, str(date.today()), prediction)

        return str(prediction)
    else:
        if(p):
            print("Training new model")
        prediction = train_model()
        return prediction





@app.route("/StockPredictor/main", methods=["POST"])
def main_route():
    data = request.get_json()
    symbol = data["symbol"]

    result = main(symbol)

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)