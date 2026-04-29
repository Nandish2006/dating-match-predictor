import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import time
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Spark AI - Match Predictor",
    page_icon="💗",
    layout="centered"
)

@st.cache_resource
def load_models():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    with open('models/numeric_cols.pkl', 'rb') as f:
        numeric_cols = pickle.load(f)
    return model, le, scaler, feature_cols, numeric_cols

model, le, scaler, feature_cols, numeric_cols = load_models()

def clean_ai_text(text):
    text = re.sub(r'[—–]', ' ', text)
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'#+\s*', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #fdf0f4 !important; }
.block-container { max-width: 720px !important; padding: 24px 20px 60px !important; }

/* ── MAKE STREAMLIT CONTAINERS LOOK LIKE CARDS ── */
/* This targets every st.container() directly */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white !important;
    border: 1.5px solid #fce4ec !important;
    border-radius: 20px !important;
    padding: 24px !important;
    box-shadow: 0 4px 24px rgba(233,30,99,0.08) !important;
    margin-bottom: 20px !important;
}

/* ── NAVBAR ── */
.navbar {
    background: white;
    border: 1.5px solid #fce4ec;
    border-radius: 18px;
    padding: 16px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 20px;
    box-shadow: 0 2px 16px rgba(233,30,99,0.08);
}
.nav-brand { font-family:'Playfair Display',serif; font-size:1.4rem; color:#c2185b; font-weight:700; display:flex; align-items:center; gap:9px; }
.nav-pill  { background:#fce4ec; color:#c2185b; font-size:0.73rem; font-weight:600; padding:5px 14px; border-radius:20px; }

/* ── HERO ── */
.hero {
    background: white;
    border: 1.5px solid #fce4ec;
    border-radius: 22px;
    padding: 40px 28px 32px;
    text-align: center;
    margin-bottom: 24px;
    box-shadow: 0 4px 24px rgba(233,30,99,0.08);
    position: relative; overflow: hidden;
}
.hero::before { content:''; position:absolute; width:180px; height:180px; background:radial-gradient(circle,#fce4ec 0%,transparent 70%); top:-60px; right:-50px; border-radius:50%; }
.hero::after  { content:''; position:absolute; width:130px; height:130px; background:radial-gradient(circle,#fce4ec 0%,transparent 70%); bottom:-50px; left:-40px; border-radius:50%; }
.hero-heart { font-size:3.2rem; display:block; margin-bottom:16px; animation:floatHeart 2.6s ease-in-out infinite; position:relative; z-index:1; }
.hero-title { font-family:'Playfair Display',serif; font-size:2.1rem; color:#880e4f; margin-bottom:8px; position:relative; z-index:1; }
.hero-sub   { color:#ad1457; font-size:0.9rem; position:relative; z-index:1; }

/* ── CARD SECTION TITLE (inside container) ── */
.card-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #c2185b;
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 14px;
    margin-bottom: 16px;
    border-bottom: 1.5px solid #fce4ec;
}
.card-title span { font-size: 1.3rem; }

/* ── WIDGETS ── */
div[data-testid="stSelectbox"] > label,
div[data-testid="stSlider"] > label,
div[data-testid="stNumberInput"] > label,
div[data-testid="stMultiSelect"] > label {
    color: #880e4f !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: #fff5f7 !important;
    border: 1.5px solid #f8bbd0 !important;
    border-radius: 12px !important;
    color: #880e4f !important;
    font-size: 0.9rem !important;
}
div[data-testid="stSelectbox"] > div > div:hover { border-color:#e91e63 !important; }

/* ── SLIDER - only color, nothing structural */
div[data-testid="stSlider"] [role="slider"] {
    background: white !important;
    border: 2.5px solid #e91e63 !important;
    box-shadow: none !important;
    outline: none !important;
}
div[data-testid="stSlider"] [role="slider"]:focus {
    box-shadow: none !important;
    outline: none !important;
}
div[data-testid="stTickBarMin"],
div[data-testid="stTickBarMax"] {
    background: transparent !important;
    color: #f48fb1 !important;
    font-size: 0.72rem !important;
}

/* ── NUMBER INPUT  bigger and fully bordered  */
div[data-testid="stNumberInput"] {
    width: 100% !important;
}
div[data-testid="stNumberInput"] > div {
    border: 1.5px solid #f8bbd0 !important;
    border-radius: 12px !important;
    background: #fff5f7 !important;
    overflow: hidden !important;
    height: 48px !important;
}
div[data-testid="stNumberInput"] > div:focus-within {
    border-color: #e91e63 !important;
    box-shadow: 0 0 0 3px rgba(233,30,99,0.1) !important;
}
div[data-testid="stNumberInput"] input {
    background: #fff5f7 !important;
    border: none !important;
    border-radius: 0 !important;
    color: #880e4f !important;
    text-align: center !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    height: 100% !important;
    padding: 0 !important;
}
div[data-testid="stNumberInput"] button {
    background: #fce4ec !important;
    border: none !important;
    border-left: 1px solid #f8bbd0 !important;
    color: #e91e63 !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    width: 40px !important;
    height: 100% !important;
    cursor: pointer !important;
}
div[data-testid="stNumberInput"] button:hover {
    background: #f8bbd0 !important;
}
div[data-testid="stMultiSelect"] > div > div { background:#fff5f7 !important; border:1.5px solid #f8bbd0 !important; border-radius:12px !important; }
span[data-baseweb="tag"] { background:#e91e63 !important; border-radius:8px !important; color:white !important; }

/* ── BUTTON ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg,#e91e63,#c2185b) !important;
    color: white !important; border:none !important;
    border-radius:16px !important; padding:16px 32px !important;
    font-size:1.05rem !important; font-weight:700 !important;
    width:100% !important; letter-spacing:0.3px !important;
    box-shadow:0 6px 22px rgba(233,30,99,0.32) !important;
    font-family:'Inter',sans-serif !important;
}
div[data-testid="stButton"] > button:hover { transform:translateY(-2px) !important; box-shadow:0 12px 32px rgba(233,30,99,0.42) !important; }

div[data-testid="column"] { padding:0 8px !important; }

/* ── RESULT ── */
.result-banner { background:white; border-radius:22px; padding:34px 24px; text-align:center; margin-bottom:22px; box-shadow:0 8px 32px rgba(233,30,99,0.13); animation:popIn 0.55s cubic-bezier(.26,1.6,.48,1) forwards; }
.result-banner.positive { border:2.5px solid #e91e63; background:linear-gradient(160deg,white 55%,#fff5f7); }
.result-banner.neutral  { border:2.5px solid #ffc107; background:linear-gradient(160deg,white 55%,#fffde7); }
.result-banner.negative { border:2.5px solid #f06292; background:linear-gradient(160deg,white 55%,#fff0f5); }
.result-emoji { font-size:4.8rem; display:block; margin-bottom:12px; }
.result-title { font-family:'Playfair Display',serif; font-size:2rem; color:#880e4f; margin-bottom:5px; }
.result-conf  { font-size:0.9rem; color:#ad1457; font-weight:500; }

.detail-card { background:white; border:1.5px solid #fce4ec; border-radius:22px; padding:26px 24px; margin-bottom:22px; box-shadow:0 4px 20px rgba(233,30,99,0.07); }
.detail-title { font-size:1.1rem; font-weight:700; color:#c2185b; margin-bottom:18px; padding-bottom:12px; border-bottom:1.5px solid #fce4ec; display:flex; align-items:center; gap:9px; }

.bar-wrap { margin-bottom:15px; }
.bar-meta { display:flex; justify-content:space-between; margin-bottom:6px; }
.bar-name { font-size:0.84rem; color:#880e4f; font-weight:600; }
.bar-pct  { font-size:0.84rem; color:#e91e63; font-weight:700; }
.bar-bg   { background:#fce4ec; border-radius:8px; height:10px; overflow:hidden; }
.bar-fill { height:100%; border-radius:8px; }
.bar-pos  { background:linear-gradient(90deg,#e91e63,#f06292); }
.bar-neu  { background:linear-gradient(90deg,#ffc107,#ffca28); }
.bar-neg  { background:linear-gradient(90deg,#f06292,#f8bbd0); }

.ai-box { background:#fff5f7; border:1.5px solid #f8bbd0; border-radius:14px; padding:18px 20px; margin-top:20px; }
.ai-box-title { font-size:0.72rem; font-weight:700; color:#e91e63; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px; display:flex; align-items:center; gap:7px; }
.ai-dot { width:7px; height:7px; border-radius:50%; background:#e91e63; display:inline-block; animation:blink 1.4s ease-in-out infinite; }
.ai-body { font-size:0.92rem; color:#880e4f; line-height:1.8; }

.tips-row { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:20px; }
.tip-box  { background:#fce4ec; border:1px solid #f8bbd0; border-radius:14px; padding:16px 18px; }
.tip-lbl  { font-size:0.68rem; color:#c2185b; font-weight:700; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:5px; }
.tip-val  { font-size:0.88rem; color:#880e4f; font-weight:500; }

/* ── FOOTER ── */
.footer { background:white; border:1.5px solid #fce4ec; border-radius:18px; padding:22px 24px; text-align:center; margin-top:10px; box-shadow:0 2px 12px rgba(233,30,99,0.05); }
.footer-brand { font-family:'Playfair Display',serif; font-size:1.15rem; color:#c2185b; margin-bottom:6px; }
.footer-copy  { font-size:0.75rem; color:#f06292; margin-bottom:4px; }
.footer-links { font-size:0.72rem; color:#f8bbd0; }

/* ── HEARTS ── */
.hburst { position:fixed; pointer-events:none; z-index:9999; top:0; left:0; width:100%; height:100%; }
.hp { position:absolute; font-size:1.6rem; animation:burst 2s ease-out forwards; opacity:0; }

@keyframes floatHeart { 0%,100%{transform:translateY(0) scale(1)} 50%{transform:translateY(-10px) scale(1.1)} }
@keyframes popIn      { 0%{transform:scale(0.75);opacity:0} 65%{transform:scale(1.04)} 100%{transform:scale(1);opacity:1} }
@keyframes burst      { 0%{opacity:1;transform:translate(0,0) scale(1) rotate(0deg)} 100%{opacity:0;transform:translate(var(--tx),var(--ty)) scale(0.2) rotate(var(--rot))} }
@keyframes blink      { 0%,100%{opacity:1} 50%{opacity:0.2} }
</style>

<div class="hburst" id="hburst"></div>
<script>
function fireHearts(){
    const b=document.getElementById('hburst');
    if(!b)return; b.innerHTML='';
    ['💗','💕','💖','💓','♥','💝','🌸'].forEach(e=>{
        for(let j=0;j<5;j++){
            const p=document.createElement('div'); p.className='hp';
            const lx=15+Math.random()*70, ly=20+Math.random()*60;
            const tx=(Math.random()-.5)*600+'px', ty=-(Math.random()*600+100)+'px';
            const rot=(Math.random()-.5)*360+'deg';
            p.style.cssText=`left:${lx}%;top:${ly}%;--tx:${tx};--ty:${ty};--rot:${rot};animation-delay:${Math.random()*0.6}s;animation-duration:${1.5+Math.random()}s`;
            p.textContent=e; b.appendChild(p);
        }
    });
    setTimeout(()=>b.innerHTML='',4000);
}
</script>
""", unsafe_allow_html=True)

# ── NAVBAR ───────────────────────────────────────────────────
st.markdown("""
<div class="navbar">
  <div class="nav-brand">💗 Spark AI</div>
  <span class="nav-pill">Match Predictor</span>
</div>
""", unsafe_allow_html=True)

# ── HERO ─────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <span class="hero-heart">💗</span>
  <div class="hero-title">Will it be a Match?</div>
  <div class="hero-sub">Fill in the profile details below and let our model reveal the outcome</div>
</div>
""", unsafe_allow_html=True)

# ── CARD 1: Profile Details ──────────────────────────────────
with st.container(border=True):
    st.markdown('<div class="card-title"><span>👤</span> Profile Details</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        gender      = st.selectbox("Gender", ['Female','Male','Non-binary','Genderfluid','Transgender','Prefer Not to Say'])
        education   = st.selectbox("Education Level", ["Bachelor's","Master's","PhD","High School","Diploma","MBA","Associate's","Postdoc","No Formal Education"])
        location    = st.selectbox("Location Type", ['Urban','Suburban','Rural','Small Town','Remote Area'])
    with c2:
        orientation = st.selectbox("Sexual Orientation", ['Straight','Gay','Lesbian','Bisexual','Pansexual','Demisexual','Queer'])
        income      = st.selectbox("Income Bracket", ['Middle','High','Very High','Upper-Middle','Low','Lower-Middle','Very Low'])
        swipe_time  = st.selectbox("Swipe Time of Day", ['Evening','Morning','Afternoon','Late Night','Early Morning'])

# ── CARD 2: App Behaviour ────────────────────────────────────
with st.container(border=True):
    st.markdown('<div class="card-title"><span>📊</span> App Behaviour</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        app_usage   = st.slider("App Usage Time (min/day)", 0, 300, 150)
        likes_recv  = st.slider("Likes Received", 0, 500, 150)
        msgs_sent   = st.slider("Messages Sent", 0, 300, 45)
        last_active = st.slider("Last Active Hour (0–23)", 0, 23, 20)
    with c4:
        swipe_ratio = st.slider("Swipe Right Ratio", 0.0, 1.0, 0.55, step=0.01)
        mutual      = st.slider("Mutual Matches", 0, 100, 20)
        emoji_rate  = st.slider("Emoji Usage Rate", 0.0, 1.0, 0.30, step=0.01)
    c5, c6 = st.columns(2)
    with c5:
        profile_pics = st.number_input("Profile Pics Count", 1, 10, 3)
    with c6:
        bio_len      = st.number_input("Bio Length (characters)", 0, 500, 120)

# ── CARD 3: Interests ────────────────────────────────────────
with st.container(border=True):
    st.markdown('<div class="card-title"><span>🎯</span> Interests</div>', unsafe_allow_html=True)
    all_interests = ['Coding','Gaming','Motorcycling','Binge-Watching','Music','Yoga',
                     'Investing','Reading','Photography','Art','Fitness','Cooking',
                     'Travel','Fashion','Movies','Parenting','Languages','DIY','Politics','Pets']
    selected_interests = st.multiselect("Select all that apply", all_interests, default=['Music','Reading'])

# ── PREDICT BUTTON ───────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("💗   Predict My Match Outcome")

# ── HELPERS ──────────────────────────────────────────────────
def get_ai_explanation(prediction, confidence, user_data):
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        prompt = f"""You are a warm professional dating app advisor. Write exactly 3 sentences explaining why this match prediction makes sense. Use clear, friendly, professional language. No bullet points, no dashes, no asterisks, no special characters.

Prediction: {prediction}
Confidence: {confidence:.0%}
Daily app usage: {user_data['app_usage_time_min']} minutes
Swipe right ratio: {user_data['swipe_right_ratio']}
Likes received: {user_data['likes_received']}
Mutual matches: {user_data['mutual_matches']}
Messages sent: {user_data['message_sent_count']}
Bio length: {user_data['bio_length']} characters
Profile pictures: {user_data['profile_pics_count']}

Write only 3 sentences. Nothing else."""
        resp = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role":"user","content":prompt}],
            max_tokens=140, temperature=0.65
        )
        return clean_ai_text(resp.choices[0].message.content.strip())
    except Exception:
        if prediction == "Positive":
            return (f"This user demonstrates strong platform engagement with {user_data['app_usage_time_min']} minutes of daily usage and a consistent swiping pattern. "
                    f"A mutual match count of {user_data['mutual_matches']} combined with active messaging indicates real compatibility momentum. "
                    "Profile completeness and regular activity together make a positive outcome highly likely.")
        elif prediction == "Neutral":
            return ("This profile shows moderate engagement with mixed activity signals across key behavioural indicators. "
                    "Some positive factors are present, but inconsistencies in messaging and swipe behaviour suggest the outcome remains open. "
                    "Improving profile completeness and daily engagement would meaningfully shift this prediction toward positive.")
        else:
            return ("Low engagement across app usage, messaging, and mutual match rate indicates difficulty forming connections at this stage. "
                    "The current swipe pattern and limited profile content may be reducing visibility to compatible users. "
                    "Enriching the bio, adding more photos, and spending more time daily are the most impactful next steps.")

def build_input(user_data, selected_interests):
    top_interests = ['Coding','Gaming','Motorcycling','Binge-Watching','Music','Yoga','Investing','Reading','Photography','Art']
    edu_map = {v:i for i,v in enumerate(['No Formal Education','High School','Diploma',"Associate's","Bachelor's",'MBA',"Master's",'Postdoc','PhD'])}
    inc_map = {v:i for i,v in enumerate(['Very Low','Low','Lower-Middle','Middle','Upper-Middle','High','Very High'])}
    row = {
        'app_usage_time_min':user_data['app_usage_time_min'], 'swipe_right_ratio':user_data['swipe_right_ratio'],
        'likes_received':user_data['likes_received'],         'mutual_matches':user_data['mutual_matches'],
        'profile_pics_count':user_data['profile_pics_count'], 'bio_length':user_data['bio_length'],
        'message_sent_count':user_data['message_sent_count'], 'emoji_usage_rate':user_data['emoji_usage_rate'],
        'last_active_hour':user_data['last_active_hour'],     'interest_count':len(selected_interests),
        'education_level':edu_map.get(user_data['education_level'],4),
        'income_bracket':inc_map.get(user_data['income_bracket'],3),
    }
    for i in top_interests:
        row['interest_'+i.lower().replace(' ','_').replace('-','_')] = 1 if i in selected_interests else 0
    for g in ['Genderfluid','Male','Non-binary','Prefer Not to Say','Transgender']:
        row[f'gender_{g}'] = 1 if user_data['gender']==g else 0
    for o in ['Bisexual','Demisexual','Gay','Lesbian','Pansexual','Queer','Straight']:
        row[f'sexual_orientation_{o}'] = 1 if user_data['sexual_orientation']==o else 0
    for l in ['Remote Area','Rural','Small Town','Suburban','Urban']:
        row[f'location_type_{l}'] = 1 if user_data['location_type']==l else 0
    for t in ['Afternoon','Early Morning','Evening','Late Night','Morning']:
        row[f'swipe_time_of_day_{t}'] = 1 if user_data['swipe_time_of_day']==t else 0
    df_row = pd.DataFrame([row])
    df_row[numeric_cols] = scaler.transform(df_row[numeric_cols])
    for col in feature_cols:
        if col not in df_row.columns: df_row[col]=0
    return df_row[feature_cols]

# ── RESULT ───────────────────────────────────────────────────
if predict_btn:
    user_data = {
        'gender':gender,'sexual_orientation':orientation,'location_type':location,
        'income_bracket':income,'education_level':education,'swipe_time_of_day':swipe_time,
        'app_usage_time_min':app_usage,'swipe_right_ratio':swipe_ratio,'likes_received':likes_recv,
        'mutual_matches':mutual,'profile_pics_count':profile_pics,'bio_length':bio_len,
        'message_sent_count':msgs_sent,'emoji_usage_rate':emoji_rate,'last_active_hour':last_active,
    }
    with st.spinner("Analysing profile..."):
        time.sleep(1.2)
        input_df   = build_input(user_data, selected_interests)
        pred_num   = model.predict(input_df)[0]
        prediction = le.inverse_transform([pred_num])[0]
        proba      = model.predict_proba(input_df)[0]
        prob_dict  = {cls:prob for cls,prob in zip(le.classes_,proba)}
        pos_conf   = prob_dict.get('Positive',0)
        neu_conf   = prob_dict.get('Neutral',0)
        neg_conf   = prob_dict.get('Negative',0)
        confidence = max(pos_conf,neu_conf,neg_conf)
        ai_text    = get_ai_explanation(prediction, confidence, user_data)

    st.markdown("<script>setTimeout(fireHearts,300);</script>", unsafe_allow_html=True)

    if prediction=='Positive':   emoji,cls,label="💗","positive","Positive Match"
    elif prediction=='Neutral':  emoji,cls,label="🤍","neutral","Neutral Outcome"
    else:                        emoji,cls,label="💔","negative","Negative Outcome"

    top_signal = "High daily engagement" if app_usage>150 else ("Active messaging" if msgs_sent>50 else "Consistent app activity")
    improve    = "Write a longer bio" if bio_len<100 else ("Add more photos" if profile_pics<3 else "Message more actively")

    st.markdown(f"""
    <div class="result-banner {cls}">
      <span class="result-emoji">{emoji}</span>
      <div class="result-title">{label}</div>
      <div class="result-conf">Model confidence &nbsp;·&nbsp; {confidence:.0%}</div>
    </div>

    <div class="detail-card">
      <div class="detail-title">📈 Confidence Breakdown</div>
      <div class="bar-wrap">
        <div class="bar-meta"><span class="bar-name">Positive</span><span class="bar-pct">{pos_conf:.0%}</span></div>
        <div class="bar-bg"><div class="bar-fill bar-pos" style="width:{pos_conf:.0%}"></div></div>
      </div>
      <div class="bar-wrap">
        <div class="bar-meta"><span class="bar-name">Neutral</span><span class="bar-pct">{neu_conf:.0%}</span></div>
        <div class="bar-bg"><div class="bar-fill bar-neu" style="width:{neu_conf:.0%}"></div></div>
      </div>
      <div class="bar-wrap">
        <div class="bar-meta"><span class="bar-name">Negative</span><span class="bar-pct">{neg_conf:.0%}</span></div>
        <div class="bar-bg"><div class="bar-fill bar-neg" style="width:{neg_conf:.0%}"></div></div>
      </div>
      <div class="ai-box">
        <div class="ai-box-title"><span class="ai-dot"></span> Profile Analysis</div>
        <div class="ai-body">{ai_text}</div>
      </div>
      <div class="tips-row">
        <div class="tip-box"><div class="tip-lbl">Top Signal</div><div class="tip-val">{top_signal}</div></div>
        <div class="tip-box"><div class="tip-lbl">Improvement Tip</div><div class="tip-val">{improve}</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ── FOOTER ───────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <div class="footer-brand">💗 Spark AI</div>
  <div class="footer-copy">© 2026 Spark AI Technologies Pvt. Ltd. All rights reserved.</div>
  <div class="footer-links">Privacy Policy &nbsp;·&nbsp; Terms of Service &nbsp;·&nbsp; Contact Us</div>
</div>
""", unsafe_allow_html=True)