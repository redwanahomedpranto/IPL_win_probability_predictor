import streamlit as st
import pickle
import pandas as pd


with open('pipe.pkl', 'rb') as f:
    pipe = pickle.load(f)


st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="centered")

st.markdown("""
    <style>
    .big-font {
        font-size:30px !important;
        font-weight: bold;
        color: #E03C31;
        text-align: center;
    }
    .sub-header {
        font-size:18px !important;
        color: #1B263B;
        margin-bottom: 10px;
    }
    .input-label {
        font-weight: 600;
        color: #34495E;
    }
    .stButton>button {
        background-color: #E03C31;
        color: white;
        font-size: 18px;
        height: 3em;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-font">🏏 IPL Win Probability Predictor 🏏</div>', unsafe_allow_html=True)
st.write("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="input-label">Batting Team</div>', unsafe_allow_html=True)
    batting_team = st.selectbox("", ['Mumbai Indians', 'Chennai Super Kings', 'Royal Challengers Bangalore',
                                    'Kolkata Knight Riders', 'Delhi Capitals', 'Sunrisers Hyderabad',
                                    'Punjab Kings', 'Rajasthan Royals', 'Gujarat Titans', 'Lucknow Super Giants'],
                               key='batting_team')
    st.markdown('<div class="input-label">Current Runs Scored</div>', unsafe_allow_html=True)
    current_runs = st.number_input("", min_value=0, max_value=400, step=1, key='current_runs')

with col2:
    st.markdown('<div class="input-label">Bowling Team</div>', unsafe_allow_html=True)
    bowling_team = st.selectbox("", ['Mumbai Indians', 'Chennai Super Kings', 'Royal Challengers Bangalore',
                                    'Kolkata Knight Riders', 'Delhi Capitals', 'Sunrisers Hyderabad',
                                    'Punjab Kings', 'Rajasthan Royals', 'Gujarat Titans', 'Lucknow Super Giants'],
                               key='bowling_team')
    st.markdown('<div class="input-label">Current Over (e.g. 12.3)</div>', unsafe_allow_html=True)
    current_over = st.text_input("", key='current_over')

with col3:
    st.markdown('<div class="input-label">City</div>', unsafe_allow_html=True)
    city = st.selectbox("", ['Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Chennai', 'Hyderabad', 'Pune', 'Jaipur',
                            'Abu Dhabi', 'Dubai', 'Sharjah'], key='city')
    st.markdown('<div class="input-label">Wickets Left</div>', unsafe_allow_html=True)
    wickets_left = st.number_input("", min_value=0, max_value=10, step=1, key='wickets_left')

st.markdown('<div class="input-label" style="margin-top:20px;">Target Score</div>', unsafe_allow_html=True)
target = st.number_input("", min_value=0, max_value=400, step=1, key='target')


TOTAL_OVERS = 20
TOTAL_BALLS = TOTAL_OVERS * 6

def parse_over(over_str):
    try:
        parts = over_str.split('.')
        overs = int(parts[0])
        balls = int(parts[1]) if len(parts) > 1 else 0
        if balls >= 6:
            st.error("Balls part of the over should be less than 6")
            return None
        return overs, balls
    except:
        st.error("Invalid over format! Use format like 12.3")
        return None

if st.button("Predict Win Probability"):
    with st.spinner("Calculating..."):
        parsed = parse_over(current_over)
        if parsed is None:
            st.stop()
        overs, balls = parsed
        balls_bowled = overs * 6 + balls
        balls_left = TOTAL_BALLS - balls_bowled
        if balls_left < 0:
            st.error("Current over exceeds total overs.")
            st.stop()

        runs_left = target - current_runs
        runs_left = max(runs_left, 0)

        overs_left = balls_left / 6
        overs_bowled = TOTAL_OVERS - overs_left

        crr = (current_runs / overs_bowled) if overs_bowled > 0 else 0
        rrr = (runs_left / overs_left) if overs_left > 0 else 0

        input_data = pd.DataFrame({
            'batting_team': [batting_team],
            'bowling_team': [bowling_team],
            'city': [city],
            'runs_left': [runs_left],
            'balls_left': [balls_left],
            'wickets_left': [wickets_left],
            'target': [target],
            'crr': [crr],
            'rrr': [rrr]
        })

        proba = pipe.predict_proba(input_data)[0][1]
        st.success(f"Win Probability of {batting_team}: {proba * 100:.2f}%")


        import time
        progress = st.progress(0)
        for i in range(100):
            time.sleep(0.01)
            progress.progress(i + 1)

        st.balloons()
