import pickle
from flask import Flask, request, render_template

from model import dtc_model

app = Flask(__name__)

dtc_model = pickle.load(open('dtc_trained_model.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def predict_customer_churn():
    if request.method == 'GET':
        return render_template('customer_churn_predictor.html')

    elif request.method == 'POST':
        a = int(request.form['age'])
        g = int(request.form['gender'])
        t = int(request.form['tenure'])
        f = int(request.form['frequency'])
        sc = int(request.form['supportcalls'])
        p = int(request.form['paymentdelay'])
        st = int(request.form['subscriptiontype'])
        c = int(request.form['contractlength'])
        ts = int(request.form['totalspend'])
        l = int(request.form['lastinteraction'])

        op_arr = dtc_model.predict([[a,g,t,f,sc,p,st,c,ts,l]])
        op = op_arr[0]
        if op == 0:
            result =  "The customer has remained with the company or did not churn"

        else:
            result = "The customer has left the service, cancelled their subscription, or churned. "

        return render_template("result.html", prediction = result)

if __name__ == '__main__':
    app.run(debug=True)