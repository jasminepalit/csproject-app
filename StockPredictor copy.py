
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

'''
def main(symbol):
    return symbol + " prediction"
'''




def main(symbol):
    import json
    import requests
    import pandas as pd
    from io import StringIO
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt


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

        # ensure folder exists
        os.makedirs("predictions", exist_ok=True)

        temp_file = PREDICTIONS_FILE + ".tmp"

        # write to temp file first
        with open(temp_file, "w") as file:
            json.dump(data, file, indent=4)

        # replace original file (atomic write)
        os.replace(temp_file, PREDICTIONS_FILE)

    def save_prediction(symbol, date_str, value):
        data = load_predictions()  # load existing JSON

        # create symbol entry if it doesn't exist
        if symbol not in data:
            data[symbol] = {}

        # store value under that date
        data[symbol][date_str] = float(value)

        # save safely
        save_predictions(data)


    def get_saved_prediction(symbol):
        data = load_predictions()
        today = str(date.today())

        # check if symbol exists
        if symbol in data:
            # check if today's prediction exists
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
            "interval": "1h",
            "outputsize": 5000,
            "format": "json",
            "order": "desc"
        }


        basic_data = json.loads(build_request(parameters, "https://api.twelvedata.com/time_series?"))['values']
        rsi_data = json.loads(build_request(parameters, "https://api.twelvedata.com/rsi?"))['values']
        macd_data = json.loads(build_request(parameters, "https://api.twelvedata.com/macd?"))['values']

        basic_features_names = ['open', 'high', 'low', 'close', 'volume']
        rsi_features_names = ['rsi']
        macd_features_names = ['macd', 'macd_signal', 'macd_hist']

        lines = ""
        for basic_feature_name in basic_features_names:
            lines += basic_feature_name + ','

        for rsi_feature_name in rsi_features_names:
            lines += rsi_feature_name + ','

        for macd_feature_name in macd_features_names:
            lines += macd_feature_name + ','
        lines += '\n'
        for (basic_bar, rsi_bar, macd_bar) in zip(basic_data, rsi_data, macd_data):
            assert basic_bar['datetime']==rsi_bar['datetime']==macd_bar['datetime'],"Dates not aligned"
            current_line = ""
            for basic_feature_name in basic_features_names:
                current_line += basic_bar[basic_feature_name] + ','

            for rsi_feature_name in rsi_features_names:
                current_line += rsi_bar[rsi_feature_name] + ','

            for macd_feature_name in macd_features_names:
                current_line += macd_bar[macd_feature_name] + ','
            current_line += '\n'
            lines += current_line

        with open("Data.txt", "w") as file:
            file.write(lines)
            file.close()

        df = pd.read_csv(StringIO(lines), sep=',')

        if(p):
        # Print the resulting DataFrame
            print(df)



        if(p):
            for val in df['close']:
                print(val)



        min_max_scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
        dataset1 = min_max_scaler.fit_transform(df['close'].values.reshape(-1, 1))

        dataset = pd.DataFrame()
        dataset["close"] = dataset1.flatten()
        if(p):
            print(dataset)
        return dataset, min_max_scaler

    
    #if(p):
       # print(train.size, test.size)

    

    def create_dataset(dataset, look_back=15):
        dataX, dataY = [], []
        for i in range(len(dataset) - look_back - 1):

            a = dataset[i:(i + look_back), :]
            dataX.append(a)

            dataY.append(dataset[i + look_back, 0])

        return np.array(dataX), np.array(dataY)
    
    def train_model():
        import numpy as np

        dataset, min_max_scaler = get_data(symbol)

        x_train, y_train = create_dataset(dataset[['close']].values, look_back=15)
        #x_test, y_test = create_dataset(test[['close']].values, look_back=15)

        model = Sequential()
        model.add(LSTM(20, input_shape=(15, 1)))
        model.add(Dense(1))
        model.compile(loss='mean_squared_error', optimizer='Adamax')
        model.fit(x_train, y_train, epochs=20, batch_size=1, verbose=2)
        model.save("models/" + symbol + "_" + str(date.today()) + ".keras")



        trainPredict = model.predict(x_train)
        #testPredict = model.predict(x_test)

        trainPredict = min_max_scaler.inverse_transform(trainPredict)
        trainY = min_max_scaler.inverse_transform([y_train])
        #testPredict = min_max_scaler.inverse_transform(testPredict)
        #testY = min_max_scaler.inverse_transform([y_test])

        trainScore = math.sqrt(mean_squared_error(trainY[0], trainPredict[:,0]))
        if(p):
            print('Train Score: %.2f RMSE' % (trainScore))

        last_look_back_values = dataset['close'].values[-look_back:]
        last_look_back_values = last_look_back_values.reshape(1, look_back, 1)

        next_normalized_prediction = model.predict(last_look_back_values)
        next_price_prediction = min_max_scaler.inverse_transform(next_normalized_prediction)

        prediction = float(next_price_prediction[0][0])

        save_prediction(symbol, str(date.today()), prediction)

        return str(prediction)

        #testScore = math.sqrt(mean_squared_error(testY[0], testPredict[:,0]))
    #if(p):
        #print(testY[0].shape, testPredict[:,0].shape)



    #metric = keras.metrics.R2Score()
    #metric.update_state(testY[0].reshape(-1, 1), testPredict[:,0].reshape(-1, 1))
    #result = metric.result()
    #if(p):
        #print('Test Score: %.2f R^2' % (result))

        #print('Test Score: %.2f RMSE' % (testScore))
    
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