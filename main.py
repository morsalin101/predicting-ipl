from fastapi import FastAPI
import pickle
import pandas as pd
import numpy as np
from pydantic import BaseModel

app = FastAPI(title="IPL Win Predictor API")

# Load the bundle
with open('ipl_model_bundle.pkl', 'rb') as f:
    data = pickle.load(f)

model = data["model"]
scaler = data["scaler"]
team_stats = data["team_stats"]
venue_wr = data["venue_wr"]
features = data["features"]

class PreMatchInput(BaseModel):
    team1: str
    team2: str
    venue: str
    target: int = 170

class LiveInput(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str
    runs_left: int
    balls_left: int
    wickets_left: int
    target: int

@app.post("/predict_pre_match")
def pre_match(input: PreMatchInput):
    t1_wr = team_stats.get(input.team1, 0.5)
    t2_wr = team_stats.get(input.team2, 0.5)
    
    v_wr = 0.5
    if input.venue in venue_wr.index and input.team1 in venue_wr.columns:
        v_wr = venue_wr.loc[input.venue, input.team1]
    
    # Pre-match defaults
    input_df = pd.DataFrame([[t1_wr, t2_wr, v_wr, input.target, 120, 10, input.target, 0, 8.5]], columns=features)
    scaled = scaler.transform(input_df)
    prob = model.predict_proba(scaled)[0][1]
    return {"win_probability": round(float(prob), 4)}

@app.post("/predict_live")
def live_prediction(input: LiveInput):
    t1_wr = team_stats.get(input.batting_team, 0.5)
    t2_wr = team_stats.get(input.bowling_team, 0.5)
    
    v_wr = 0.5
    if input.venue in venue_wr.index and input.batting_team in venue_wr.columns:
        v_wr = venue_wr.loc[input.venue, input.batting_team]
        
    crr = ((input.target - input.runs_left) * 6) / (120 - input.balls_left) if input.balls_left < 120 else 0
    rrr = (input.runs_left * 6) / input.balls_left if input.balls_left > 0 else 0
    
    input_df = pd.DataFrame([[t1_wr, t2_wr, v_wr, input.runs_left, input.balls_left, input.wickets_left, input.target, crr, rrr]], columns=features)
    scaled = scaler.transform(input_df)
    prob = model.predict_proba(scaled)[0][1]
    return {"win_probability": round(float(prob), 4)}