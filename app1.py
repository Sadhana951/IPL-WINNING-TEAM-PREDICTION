import streamlit as st
import pickle
import pandas as pd

# Teams used during model training
teams = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals'
]

cities = [
    'Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
    'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
    'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
    'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
    'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
    'Sharjah', 'Mohali', 'Bengaluru'
]

# Load trained model
pipe = pickle.load(open('pipe.pkl', 'rb'))

st.title("🏏 IPL WINNING TEAM PREDICTION")

# Team Selection
col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox(
        "Select Batting Team",
        sorted(teams)
    )

with col2:
    bowling_team = st.selectbox(
        "Select Bowling Team",
        sorted(teams)
    )

# Validation
if batting_team == bowling_team:
    st.error("Batting Team and Bowling Team cannot be the same!")
    st.stop()

selected_city = st.selectbox(
    "Select Host City",
    sorted(cities)
)

target = st.number_input(
    "Target Score",
    min_value=1,
    value=180
)

col3, col4, col5 = st.columns(3)

with col3:
    score = st.number_input(
        "Current Score",
        min_value=0,
        value=100
    )

with col4:
    overs = st.number_input(
        "Overs Completed",
        min_value=0.0,
        max_value=20.0,
        value=10.0,
        step=0.1
    )

with col5:
    wickets_out = st.number_input(
        "Wickets Out",
        min_value=0,
        max_value=10,
        value=2
    )

if st.button("Predict Probability"):

    if overs == 0:
        st.warning("Overs cannot be 0 for prediction.")
        st.stop()

    if score > target:
        st.success(f"{batting_team} has already won the match! 🎉")
        st.stop()

    runs_left = target - score
    balls_left = 120 - int(overs * 6)
    wickets_left = 10 - wickets_out

    if balls_left <= 0:
        st.warning("Match Over!")
        st.stop()

    crr = score / overs
    rrr = (runs_left * 6) / balls_left

    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [selected_city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets': [wickets_left],
        'total_runs_x': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    result = pipe.predict_proba(input_df)

    loss = result[0][0]
    win = result[0][1]

    st.subheader("Winning Probability")

    st.success(
        f"{batting_team}: {round(win * 100, 2)}%"
    )

    st.error(
        f"{bowling_team}: {round(loss * 100, 2)}%"
    )

    # Debug information
    with st.expander("Show Match Details"):
        st.write(f"Runs Left: {runs_left}")
        st.write(f"Balls Left: {balls_left}")
        st.write(f"Wickets Left: {wickets_left}")
        st.write(f"Current Run Rate: {round(crr, 2)}")
        st.write(f"Required Run Rate: {round(rrr, 2)}")
