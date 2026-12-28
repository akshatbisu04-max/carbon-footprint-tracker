import os
import math
from dotenv import load_dotenv
load_dotenv()
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import check_password_hash
from database.db import init_db, save_record, get_latest_record, get_all_records, create_user, get_user_by_email
from carbon_calculator import calculate_emissions
from ml_predict import predict_cluster, cluster_label
from ai_recommendation import generate_recommendation

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'development-only-change-this-key')
init_db()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to continue.', 'warning')
            return redirect(url_for('login'))
        return view(*args, **kwargs)
    return wrapped


def get_insights(results, cluster, records):
    previous = [r['total_emissions'] for r in records[1:]]
    baseline = round(sum(previous) / len(previous), 2) if previous else None
    change = round(results['total_emissions'] - baseline, 2) if baseline is not None else None
    spike = bool(baseline and results['total_emissions'] > baseline * 1.20)
    return baseline, change, spike


@app.route('/')
@login_required
def home():
    records = get_all_records(session['user_id'])
    latest = records[0] if records else None
    ai_text = generate_recommendation(latest) if latest else None
    return render_template('index.html', latest=latest, ai_text=ai_text, records=records[:8])


@app.route('/calculate', methods=['POST'])
@login_required
def calculate():
    try:
        distance = float(request.form.get('distance', ''))
        electricity = float(request.form.get('electricity', ''))
        lpg = float(request.form.get('lpg', ''))
        waste = float(request.form.get('waste', ''))
        transport = request.form.get('transport', '').strip().lower()
        food = request.form.get('food', '').strip().lower()
        values = (distance, electricity, lpg, waste)

        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Enter valid, non-negative numbers.')
        results = calculate_emissions(distance, transport, electricity, lpg, food, waste)
        cluster = predict_cluster(distance, electricity, lpg, food, waste)
        record_id = save_record(session['user_id'], distance, transport, electricity, lpg, food, waste, results, cluster)
        records = get_all_records(session['user_id'])
        record = records[0]

        ai_text = generate_recommendation(record)
        baseline, change, spike = get_insights(results, cluster, records)
        return render_template(
    'result.html',
    results=results,
    cluster=cluster,
    cluster_name=cluster_label(cluster),
    ai_text=ai_text,
    baseline=baseline,
    change=change,
    spike=spike,
    food=food,
    waste=waste
)
    except (ValueError, TypeError, KeyError) as exc:
        flash(f'Please check your entries: {exc}', 'error')
        return redirect(url_for('home') + '#tracker')
    except Exception as exc:
        app.logger.exception('Calculation failed')
        flash('Calculation failed. Check the terminal for details: ' + str(exc), 'error')
        return redirect(url_for('home') + '#tracker')


@app.route('/history')
@login_required
def history():
    return render_template('history.html', records=get_all_records(session['user_id']))


@app.route('/analytics')
@login_required
def analytics():
    records = get_all_records(session['user_id'])
    values = [float(r['total_emissions'] or 0) for r in records]
    baseline = round(sum(values[1:]) / len(values[1:]), 2) if len(values) > 1 else None
    latest = values[0] if values else None
    change = round(latest - baseline, 2) if baseline is not None else None
    percentage = round(change / baseline * 100, 1) if baseline else None
    spike = bool(baseline and latest > baseline * 1.20) if latest is not None else False
    return render_template('analytics.html', records=records, baseline=baseline,
                           latest=latest, change=change, percentage=percentage, spike=spike)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')
        if not name or not email or not password:
            flash('All fields are required.', 'error')
        elif len(password) < 8:
            flash('Password must contain at least 8 characters.', 'error')
        elif password != confirm:
            flash('Passwords do not match.', 'error')
        elif create_user(name, email, password):
            flash('Account created. Please log in.', 'success')
            return redirect(url_for('login'))
        else:
            flash('That email is already registered. Please log in.', 'warning')
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        user = get_user_by_email(email) if email and password else None
        if user and check_password_hash(user['password'], password):
            session.clear()
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            return redirect(url_for('home'))
        flash('Invalid email or password.', 'error')
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True)
