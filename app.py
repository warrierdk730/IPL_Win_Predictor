import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

# ── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Live Win Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f4f6fb; }
    .win-card {
        background: linear-gradient(135deg, #1a2a52 0%, #2d4373 50%, #e85d2c 150%);
        border-radius: 16px; padding: 30px 36px; text-align: center;
        color: white; margin: 12px 0; box-shadow: 0 6px 24px rgba(26,42,82,0.3);
    }
    .win-label { font-size: 14px; font-weight: 500; letter-spacing: 1.5px;
        text-transform: uppercase; opacity: 0.85; margin-bottom: 6px; }
    .win-value { font-size: 48px; font-weight: 800; letter-spacing: -1px; margin: 2px 0; }
    .win-sub { font-size: 15px; opacity: 0.85; margin-top: 4px; }
    [data-testid="metric-container"] {
        background: white; border-radius: 12px; border: 1px solid #e0e6ed;
        padding: 14px 18px; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    [data-testid="metric-container"] label {
        color: #5a6a8a !important; font-size: 12px !important;
        font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.5px;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #1a2a52 !important; font-size: 22px !important; font-weight: 700 !important;
    }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1730 0%, #1a2a52 100%); }
    [data-testid="stSidebar"] * { color: #e8edf8 !important; }
    .section-header {
        background: linear-gradient(90deg, #1a2a52, #e85d2c); color: white;
        padding: 9px 18px; border-radius: 8px; font-size: 15px; font-weight: 600;
        margin: 20px 0 14px 0;
    }
    .insight-box {
        background: #eaf0fb; border-left: 4px solid #2d4373;
        border-radius: 0 8px 8px 0; padding: 12px 16px;
        font-size: 14px; color: #1a2a52; margin: 10px 0; line-height: 1.6;
    }
    .vs-text { font-size: 26px; font-weight: 800; color: #e85d2c; text-align: center; }
    .main-title { font-size: 30px; font-weight: 800; color: #1a2a52; margin-bottom: 2px; }
    .main-sub { font-size: 14px; color: #5a6a8a; margin-bottom: 16px; }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL & DATA ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('ipl_model.pkl', 'rb') as f:
        mdl = pickle.load(f)
    with open('ipl_le_bat.pkl', 'rb') as f:
        le_bat = pickle.load(f)
    with open('ipl_le_bowl.pkl', 'rb') as f:
        le_bowl = pickle.load(f)
    return mdl, le_bat, le_bowl

@st.cache_data
def load_data():
    df = pd.read_csv('ipl_2008_2024_complete.csv')
    df['city'] = df['city'].fillna('Unknown')
    df = df[df['winner'].notna()].copy()
    team_rename = {
        'Delhi Daredevils': 'Delhi Capitals',
        'Kings XI Punjab': 'Punjab Kings',
        'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
        'Rising Pune Supergiant': 'Rising Pune Supergiants',
    }
    for col in ['winner', 'batting_team', 'bowling_team', 'toss_winner']:
        df[col] = df[col].replace(team_rename)
    df = df[df['toss_win_match_win'].notna()].copy()
    df['win'] = (df['winner'] == df['batting_team']).astype(int)
    return df

try:
    model, le_bat, le_bowl = load_model()
    df_data = load_data()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.markdown("Ensure **ipl_model.pkl**, **ipl_le_bat.pkl**, **ipl_le_bowl.pkl**, and **ipl_2008_2024_complete.csv** are in the same folder as app.py.")
    st.stop()

TEAMS = sorted(le_bat.classes_.tolist())
FEATURES = ['batting_team','bowling_team','run_rate','wickets',
            'powerplay_runs','death_over_runs','toss_win_match_win']

TEAM_COLORS = {
    'Mumbai Indians': '#004BA0', 'Chennai Super Kings': '#FFC400',
    'Kolkata Knight Riders': '#3A225D', 'Royal Challengers Bengaluru': '#EC1C24',
    'Delhi Capitals': '#17449B', 'Rajasthan Royals': '#EA1A85',
    'Punjab Kings': '#ED1B24', 'Sunrisers Hyderabad': '#FF822A',
    'Gujarat Titans': '#1B2133', 'Lucknow Super Giants': '#A4DE02',
}
def team_color(t): return TEAM_COLORS.get(t, '#2d4373')

# ── PREDICTION FUNCTION ───────────────────────────────────────────────────────
def predict_win(batting_team, bowling_team, run_rate, wickets,
                powerplay_runs, death_over_runs, won_toss):
    row = pd.DataFrame([{
        'batting_team': le_bat.transform([batting_team])[0],
        'bowling_team': le_bowl.transform([bowling_team])[0],
        'run_rate': run_rate,
        'wickets': wickets,
        'powerplay_runs': powerplay_runs,
        'death_over_runs': death_over_runs,
        'toss_win_match_win': won_toss
    }])[FEATURES]
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0]
    return pred, proba[1], proba[0]

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏏 Match Situation")
    st.markdown("---")

    batting_team = st.selectbox("Batting Team", TEAMS,
                                index=TEAMS.index('Mumbai Indians'))
    bowling_options = [t for t in TEAMS if t != batting_team]
    bowling_team = st.selectbox("Bowling Team", bowling_options,
                                index=bowling_options.index('Chennai Super Kings')
                                if 'Chennai Super Kings' in bowling_options else 0)

    st.markdown("---")
    st.markdown("**Innings Progress**")
    run_rate = st.slider("Run Rate", 2.5, 17.0, 8.5, step=0.1)
    wickets = st.slider("Wickets Lost", 0, 10, 4)
    powerplay_runs = st.slider("Powerplay Runs (Overs 1–6)", 0, 130, 48)
    death_over_runs = st.slider("Death Over Runs (Overs 16–20)", 0, 115, 42)

    st.markdown("---")
    won_toss = st.radio("Did batting team win the toss?", ["Yes", "No"], horizontal=True)
    won_toss_val = 1 if won_toss == "Yes" else 0

    st.markdown("---")
    predict_btn = st.button("🎯 Predict Win Probability", use_container_width=True, type="primary")
    st.markdown("---")
    st.markdown("""
    <small>
    <b>Model info</b><br>
    Algorithm: Random Forest (100 trees)<br>
    Accuracy: 74.5%<br>
    Trained on: 2,217 innings (2008–2024)<br>
    Dataset: Cricsheet via Kaggle
    </small>
    """, unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏏 IPL Live Win Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-sub">Predict win probability from in-match statistics · '
    'Random Forest (74.5% accuracy) · 17 seasons of IPL data (2008–2024)</div>',
    unsafe_allow_html=True)

# ── PREDICTION VIEW ───────────────────────────────────────────────────────────
if predict_btn:
    pred, win_prob, loss_prob = predict_win(
        batting_team, bowling_team, run_rate, wickets,
        powerplay_runs, death_over_runs, won_toss_val
    )

    # Match header — Team A vs Team B
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        st.markdown(f"""
        <div style="background:{team_color(batting_team)};border-radius:12px;
                    padding:18px;text-align:center;color:white;">
            <div style="font-size:12px;opacity:0.85;letter-spacing:1px;">BATTING</div>
            <div style="font-size:20px;font-weight:700;">{batting_team}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="vs-text" style="padding-top:18px;">VS</div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div style="background:{team_color(bowling_team)};border-radius:12px;
                    padding:18px;text-align:center;color:white;">
            <div style="font-size:12px;opacity:0.85;letter-spacing:1px;">BOWLING</div>
            <div style="font-size:20px;font-weight:700;">{bowling_team}</div>
        </div>""", unsafe_allow_html=True)

    # Win probability card
    outcome_text = "LIKELY TO WIN" if pred == 1 else "LIKELY TO LOSE"
    st.markdown(f"""
    <div class="win-card">
        <div class="win-label">{batting_team} is...</div>
        <div class="win-value">{outcome_text}</div>
        <div class="win-sub">Win probability: {win_prob*100:.1f}% &nbsp;·&nbsp; Loss probability: {loss_prob*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)

    # Win probability gauge
    col1, col2 = st.columns([1, 1.3])

    with col1:
        st.markdown('<div class="section-header">🎯 Win Probability Gauge</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=win_prob * 100,
            number={'suffix': '%', 'font': {'size': 36}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': team_color(batting_team), 'thickness': 0.3},
                'steps': [
                    {'range': [0, 35],  'color': '#fde8e8'},
                    {'range': [35, 65], 'color': '#fff8e6'},
                    {'range': [65,100], 'color': '#e8f5e9'},
                ],
                'threshold': {'line': {'color': '#1a2a52', 'width': 3}, 'value': 50}
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=20, b=10, l=20, r=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">📊 Win vs Loss Breakdown</div>', unsafe_allow_html=True)
        fig_pie = go.Figure(go.Pie(
            labels=['Win Probability', 'Loss Probability'],
            values=[win_prob, loss_prob],
            marker_colors=['#1e8449', '#c0392b'],
            hole=0.55,
            textinfo='label+percent',
            textfont_size=13
        ))
        fig_pie.update_layout(height=280, margin=dict(t=20, b=10, l=10, r=10),
                              showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("⚡ Run Rate", f"{run_rate}")
    k2.metric("🎯 Wickets Lost", f"{wickets}/10")
    k3.metric("🏁 Powerplay", f"{powerplay_runs} runs")
    k4.metric("🌙 Death Overs", f"{death_over_runs} runs")

    # Historical comparison
    st.markdown('<div class="section-header">🔎 How Does This Compare to History?</div>', unsafe_allow_html=True)

    similar = df_data[
        (df_data['run_rate'].between(run_rate - 1, run_rate + 1)) &
        (df_data['wickets'].between(max(wickets-1,0), wickets+1))
    ]

    if len(similar) >= 5:
        hist_win_rate = similar['win'].mean() * 100
        col3, col4 = st.columns(2)
        with col3:
            st.markdown(f"""
            <div class="insight-box">
            In <b>{len(similar)} historical innings</b> with a similar run rate
            ({run_rate-1:.1f}–{run_rate+1:.1f}) and wickets lost ({max(wickets-1,0)}–{wickets+1}),
            teams won <b>{hist_win_rate:.1f}%</b> of the time.
            Our model's prediction of <b>{win_prob*100:.1f}%</b> is
            {'closely aligned with' if abs(hist_win_rate - win_prob*100) < 10 else 'somewhat different from'} this historical pattern.
            </div>""", unsafe_allow_html=True)
        with col4:
            fig_hist = px.histogram(similar, x='win', nbins=2,
                                    title='Historical Outcomes (Similar Situations)',
                                    color_discrete_sequence=['#2d4373'],
                                    template='plotly_white')
            fig_hist.update_xaxes(tickvals=[0,1], ticktext=['Lost','Won'])
            fig_hist.update_layout(height=200, margin=dict(t=40,b=10,l=10,r=10),
                                   title_font_size=13, showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.markdown(f"""<div class="insight-box">
            Only {len(similar)} similar historical innings found for this exact run rate/wickets
            combination — this is a relatively rare match situation.
        </div>""", unsafe_allow_html=True)

    # Team head-to-head
    st.markdown('<div class="section-header">⚔️ Head-to-Head: ' + batting_team + ' vs ' + bowling_team + '</div>',
                unsafe_allow_html=True)
    h2h = df_data[
        ((df_data['batting_team'] == batting_team) & (df_data['bowling_team'] == bowling_team)) |
        ((df_data['batting_team'] == bowling_team) & (df_data['bowling_team'] == batting_team))
    ]
    if len(h2h) > 0:
        bat_wins = (h2h['winner'] == batting_team).sum()
        bowl_wins = (h2h['winner'] == bowling_team).sum()
        total_h2h = h2h['match_id'].nunique()

        h1, h2, h3 = st.columns(3)
        h1.metric(f"{batting_team} Wins", bat_wins)
        h2.metric("Total Matches", total_h2h)
        h3.metric(f"{bowling_team} Wins", bowl_wins)

        fig_h2h = go.Figure(go.Bar(
            x=[batting_team, bowling_team], y=[bat_wins, bowl_wins],
            marker_color=[team_color(batting_team), team_color(bowling_team)],
            text=[bat_wins, bowl_wins], textposition='outside'
        ))
        fig_h2h.update_layout(title='Historical Head-to-Head Wins',
                              height=280, margin=dict(t=40,b=10,l=10,r=10),
                              title_font_size=13, showlegend=False)
        st.plotly_chart(fig_h2h, use_container_width=True)
    else:
        st.info(f"No historical head-to-head data found between {batting_team} and {bowling_team}.")

# ── DEFAULT MARKET OVERVIEW ───────────────────────────────────────────────────
else:
    st.markdown("""<div class="insight-box" style="font-size:15px;padding:16px 20px;">
        👈 <b>Set the match situation in the sidebar</b> — teams, run rate, wickets,
        and phase scores — then click <b>Predict Win Probability</b>.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">📊 IPL Dataset Overview (2008–2024)</div>',
                unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Innings", f"{len(df_data):,}")
    k2.metric("Matches", f"{df_data['match_id'].nunique():,}")
    k3.metric("Teams", f"{df_data['winner'].nunique()}")
    k4.metric("Seasons", "17")
    k5.metric("Toss Win Rate", f"{df_data['toss_win_match_win'].mean()*100:.1f}%")

    col1, col2 = st.columns(2)

    with col1:
        top_teams = df_data['winner'].value_counts().head(10).sort_values(ascending=True)
        fig = px.bar(x=top_teams.values, y=top_teams.index, orientation='h',
                     title='Top 10 Winning Teams (All-Time)',
                     color=top_teams.values,
                     color_continuous_scale=['#a8c0e8', '#2d4373', '#1a2a52'],
                     template='plotly_white')
        fig.update_layout(coloraxis_showscale=False, height=420,
                          title_font_size=14, margin=dict(t=40,b=10,l=10,r=10),
                          xaxis_title='Total Wins', yaxis_title='')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.histogram(df_data, x='total_runs', nbins=40,
                            title='Total Runs per Innings — Distribution',
                            color_discrete_sequence=['#2d4373'],
                            template='plotly_white')
        fig2.add_vline(x=df_data['total_runs'].mean(), line_dash='dash',
                       line_color='#e85d2c', line_width=2,
                       annotation_text=f"Avg: {df_data['total_runs'].mean():.0f}")
        fig2.update_layout(height=200, title_font_size=14,
                           margin=dict(t=40,b=10,l=10,r=10))
        st.plotly_chart(fig2, use_container_width=True)

        season_avg = df_data.groupby('season')['total_runs'].mean().reset_index()
        fig3 = px.line(season_avg, x='season', y='total_runs', markers=True,
                       title='Average Innings Total by Season',
                       color_discrete_sequence=['#e85d2c'],
                       template='plotly_white')
        fig3.update_layout(height=200, title_font_size=14,
                           margin=dict(t=40,b=10,l=10,r=10),
                           yaxis_title='Avg Runs')
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<div class="section-header">🪙 Does the Toss Really Matter?</div>',
                unsafe_allow_html=True)
    toss_counts = df_data['toss_win_match_win'].value_counts().sort_index()
    fig4 = go.Figure(go.Bar(
        x=['Lost Match', 'Won Match'], y=toss_counts.values,
        marker_color=['#c0392b', '#1e8449'],
        text=[f"{v} ({v/toss_counts.sum()*100:.1f}%)" for v in toss_counts.values],
        textposition='outside'
    ))
    fig4.update_layout(title='Outcome When Team Wins the Toss',
                       height=280, margin=dict(t=40,b=10,l=10,r=10), title_font_size=14)
    st.plotly_chart(fig4, use_container_width=True)
    st.markdown(f"""<div class="insight-box">
        Teams that win the toss win only <b>{df_data['toss_win_match_win'].mean()*100:.1f}%</b>
        of matches — barely above a coin-flip. The toss has minimal real predictive value
        in modern IPL, despite popular cricket commentary suggesting otherwise.
    </div>""", unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8a9bb0;font-size:12px;padding:8px 0;">
IPL Live Win Predictor &nbsp;·&nbsp; Built by <b>Dileep Kumar Warrier</b> &nbsp;·&nbsp;
Random Forest (74.5% accuracy) &nbsp;·&nbsp; Dataset: Cricsheet via Kaggle &nbsp;·&nbsp;
<a href="https://github.com/warrierdk730/IPL_Win_Predictor"
   target="_blank" style="color:#2d4373;">GitHub</a>
</div>
""", unsafe_allow_html=True)
