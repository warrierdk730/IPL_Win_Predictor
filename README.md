# 🏏 IPL In-Match Win Predictor (2008–2024)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-4c72b0)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> **Machine learning classifier that predicts IPL match outcomes from in-match statistics — achieving 73.1% accuracy with Random Forest on 17 seasons of cricket data (2008–2024), with honest analysis of toss impact and match-phase importance.**

---

## 📌 Project Overview

| Detail | Value |
|--------|-------|
| **Dataset** | IPL Complete Dataset — Cricsheet |
| **Period** | 2008 – 2024 (17 seasons) |
| **Records** | 2,217 innings across 1,108+ matches |
| **Teams** | 19 franchises (rebranded names standardised) |
| **Target Variable** | Did the batting team win? (binary classification) |
| **Best Model** | Random Forest — 73.1% accuracy |
| **Baseline Model** | Logistic Regression — 69.6% accuracy |

---

## 🎯 Problem Statement & Honest Framing

This model predicts match outcomes using **in-match statistics** — run rate, wickets lost, powerplay runs, and death-over performance at the end of an innings.

**This is intentionally framed as an in-match predictor, not a pre-match predictor.** It answers: *"Given how an innings played out, who was likely to win?"* — the same logic used in live broadcast win-probability graphics. A genuine pre-match predictor (using only information available before a ball is bowled) would require a different feature set and is listed as a future improvement below.

---

## 🔑 Key Results

| Model | Accuracy | Notes |
|-------|----------|-------|
| Majority Baseline | ~63.7% | Always predicting "Lost" |
| Logistic Regression | 69.6% | Solid linear baseline |
| Random Forest (200 trees) | **73.1%** | Best performance |
| 5-Fold CV Mean Accuracy | **~73.2%** | Confirms robust generalisation |

---

## 🔍 Key Findings

- 🎯 **Run rate and wickets lost are the strongest predictors** — together accounting for ~41% of feature importance. The model confirms cricket's core principle: score fast, preserve wickets.
- 🪙 **The toss barely matters** — teams winning the toss win only 50.9% of matches, just above a coin-flip. This directly challenges the popular cricket commentary narrative.
- 🌙 **Death overs slightly outweigh powerplay** — the gap between winning/losing teams is larger in overs 16–20 than overs 1–6, suggesting finishing strength matters more than fast starts.
- 🏆 **Mumbai Indians lead all-time wins** (284), followed by Chennai Super Kings (276) and Kolkata Knight Riders (260).
- 💥 **2024 was a record season for six-hitting** — 4 of the 7 all-time "20+ sixes in an innings" matches occurred in 2024 alone.
- 🌲 **Random Forest beats Logistic Regression by 3.5 points** — confirming non-linear relationships exist between match statistics and win probability.

---

## 📁 Project Structure

```
ipl-win-predictor/
│
├── ipl_2008_2024_complete.csv     # Raw dataset (2,217 innings)
├── IPL_Win_Predictor.ipynb        # Full analysis notebook (11 sections)
├── requirements.txt               # Python dependencies
└── README.md
```

---

## 📓 Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | Setup & Data Loading | Imports, load dataset, overview |
| 2 | Data Cleaning | Missing values, franchise name standardisation, date parsing |
| 3 | Exploratory Data Analysis | Top winning teams, runs distribution, season trends |
| 4 | Toss Impact Analysis | Toss win-rate, decision breakdown |
| 5 | Boundary & Scoring Patterns | Powerplay vs death overs, sixes vs runs, record innings |
| 6 | Win Target Construction | Binary target creation, class balance check |
| 7 | Logistic Regression | Baseline model — 69.6% accuracy |
| 8 | Random Forest Classifier | 200 trees, confusion matrix, cross-validation |
| 9 | Feature Importance | What actually predicts winning |
| 10 | Live Prediction Demo | 3 realistic match scenarios |
| 11 | Key Findings & Conclusions | Summary, limitations, future improvements |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.10+** | Core language |
| **Pandas** | Data loading, cleaning, feature engineering |
| **NumPy** | Numerical operations |
| **Matplotlib** | Chart rendering |
| **Seaborn** | Statistical visualisations (boxplots) |
| **Scikit-learn** | Logistic Regression, Random Forest, cross-validation |
| **Jupyter Notebook** | Analysis environment |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/warrierdk730/ipl-win-predictor.git
cd ipl-win-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook IPL_Win_Predictor.ipynb
```

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
jupyter
```

---

## 💡 Skills Demonstrated

- ✅ Real-world **data cleaning** — handling franchise rebranding across 17 seasons of historical data
- ✅ **Exploratory Data Analysis** — uncovering and challenging a common sports myth (toss impact) with data
- ✅ **Binary classification** — Logistic Regression vs Random Forest comparison
- ✅ **Cross-validation** — 5-fold CV for robust performance estimation
- ✅ **Feature importance analysis** — translating ML output into cricket strategy insights
- ✅ **Honest model framing** — clearly distinguishing in-match vs pre-match prediction scope
- ✅ **Scenario-based validation** — sanity-checking model behaviour with realistic match simulations
- ✅ **Data storytelling** — every chart and result explained with cricket context

---

## 🔜 Future Improvements

- Build a **true pre-match predictor** using only pre-toss information — team historical win rates, head-to-head records, venue stats
- Add **ball-by-ball granularity** for live win-probability tracking as a match progresses
- Try **XGBoost or Gradient Boosting** for potential accuracy gains
- Deploy as a **Streamlit live match simulator** — adjust sliders for run rate/wickets and watch win probability update instantly

---

## 👤 Author

**Dileep Kumar Warrier**
- 📧 warrierdk.1985@gmail.com
- 💼 [LinkedIn](https://linkedin.com/in/your-linkedin-profile)
- 🐙 [GitHub](https://github.com/warrierdk730)

---

## 📄 Dataset Source
## 📊 Power BI Dashboard — IPL Analytics

A 2-page interactive Power BI dashboard built on ball-by-ball/match-level IPL data (2008–2024, ~1,095 matches), covering team performance, toss impact, and player/venue insights.

**Page 1 — Overview**
- KPI cards: Total Matches, Total Runs, Total Sixes, Total Fours, Total Wins
- Total Wins by Team
- Matches per Season (2008–2024)
- Toss Decision Split (bat vs field)
- Slicers: Season, Venue

![Dashboard Overview](assets/ipl_overview.png)

**Page 2 — Match & Player Insights**
- Avg Powerplay Runs by Team
- Total Matches by Venue (Top 10)
- Most Player of the Match Awards (Top 10)
- Match Results table — season, teams, venue, winner

![Match & Player Insights](assets/ipl_match_player_insights.png)

**Built with:**
- Power Query cleanup, including standardizing franchise renames across 4 columns (batting_team, bowling_team, toss_winner, winner) — e.g. merging Delhi Daredevils into Delhi Capitals, Kings XI Punjab into Punjab Kings — verified with Group By before and after
- Custom DAX measures, including a distinct-match win counter (`CALCULATE(DISTINCTCOUNT(match_id), winner = SELECTEDVALUE(batting_team))`) to correctly attribute wins per team despite each match spanning two rows in the source data
- Interactive page navigation

> Note: Dashboard built and run locally in Power BI Desktop.


[IPL Complete Dataset 2008–2024 — Cricsheet](https://cricsheet.org/)  
*17 seasons of ball-by-ball IPL data aggregated to innings-level with engineered phase-wise features.*

---

*⭐ If you found this project useful, please star the repository!*
