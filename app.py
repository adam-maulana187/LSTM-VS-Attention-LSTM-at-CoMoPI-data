"""
CoMoPI - Prediksi Time-To-Event (TTE) onset gabungan AL_53/AL_54
LSTM vs Attention-LSTM  |  Aplikasi Streamlit (setiap langkah = 1 tab, dijalankan manual)

Jalankan:  streamlit run app.py
"""
import html
import io
import json
import random
import re
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from cycler import cycler
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------------
# Konstanta
# ----------------------------------------------------------------------------
H = 144  # horizon tetap 24 jam (144 interval x 10 menit)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURES = [f"AL_{i}" for i in range(1, 124) if i not in (53, 54)]
TARGETS = ["AL_53", "AL_54"]
COLS = ["_serial", "_time"] + FEATURES + TARGETS

st.set_page_config(page_title="CoMoPI | TTE LSTM vs Attention-LSTM", page_icon="⚡", layout="wide")
S = st.session_state

# ----------------------------------------------------------------------------
# UI kit: tema, CSS, komponen
# ----------------------------------------------------------------------------
C_LSTM, C_ATT = "#4F46E5", "#F97316"          # warna konsisten untuk kedua model
C_INK, C_MUTED, C_GRID = "#0F172A", "#64748B", "#E8ECF4"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#FBFCFE", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlecolor": C_INK, "axes.labelcolor": "#334155", "axes.labelsize": 10,
    "xtick.color": "#475569", "ytick.color": "#475569", "font.size": 10, "legend.frameon": False,
    "axes.prop_cycle": cycler(color=[C_LSTM, C_ATT, "#06B6D4", "#EC4899", "#10B981"]),
    "figure.figsize": (6.4, 3.5), "lines.linewidth": 2,
})

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');
:root{--ink:#0F172A;--muted:#64748B;--line:#E5E9F2;--indigo:#4F46E5;--violet:#7C3AED;--cyan:#06B6D4;
--orange:#F97316;--green:#10B981;--red:#EF4444;--amber:#F59E0B;--card:#FFFFFF;--bg:#F4F6FB}
html,body,.stApp,.stApp button,.stApp input,.stApp textarea,.stApp label,.stApp p,.stApp li,.stApp td,.stApp th,.stApp summary,.stApp [role="tab"],.stApp [data-testid="stMarkdownContainer"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif}
.stApp{background:radial-gradient(1100px 500px at 8% -10%,#E0E7FF 0%,rgba(224,231,255,0) 60%),
 radial-gradient(900px 480px at 100% 0%,#FCE7F3 0%,rgba(252,231,243,0) 55%),var(--bg)}
#MainMenu,footer,.stAppDeployButton,[data-testid="stAppDeployButton"]{visibility:hidden;display:none}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.4rem;padding-bottom:4rem;max-width:1320px}
h1,h2,h3,h4{font-family:'Sora','Inter',sans-serif!important;color:var(--ink);letter-spacing:-.01em}
code{font-family:'JetBrains Mono',ui-monospace,Menlo,monospace;background:#EEF2FF;color:#4338CA;border-radius:6px;padding:1px 6px;font-size:.86em}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1E1B4B 0%,#2E2A78 55%,#1E3A8A 100%);border-right:0}
[data-testid="stSidebar"] *{color:#E0E7FF}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{display:none}
[data-testid="stSidebar"] label p,[data-testid="stSidebar"] .stMarkdown p{color:#C7D2FE;font-size:.86rem}
[data-testid="stSidebar"] input{color:#0F172A!important;-webkit-text-fill-color:#0F172A!important;background:#fff!important;border-radius:10px}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"],[data-testid="stSidebar"] [data-testid="stTextInputRootElement"],
[data-testid="stSidebar"] [data-baseweb="input"],[data-testid="stSidebar"] [data-baseweb="base-input"]{background:#fff!important;border-radius:10px!important;border:1px solid rgba(255,255,255,.35)!important}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] *,[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] *{color:#0F172A!important}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button{background:#EEF2FF!important}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button svg{fill:#4F46E5!important;color:#4F46E5!important}
[data-testid="stSidebar"] [data-baseweb="tag"]{background:#6366F1!important}
[data-testid="stSidebar"] [data-baseweb="tag"] *{color:#fff!important}
[data-testid="stSidebar"] [data-testid="stAlertContainer"],[data-testid="stSidebar"] [data-testid="stAlert"] > div{background:rgba(255,255,255,.12)!important;
 border:1px solid rgba(255,255,255,.22)!important;border-radius:12px!important}
[data-testid="stSidebar"] [data-testid="stAlert"] *{color:#E0E7FF!important;background:transparent!important}
.brand{display:flex;gap:12px;align-items:center;margin:4px 0 18px}
.brand .logo{width:44px;height:44px;border-radius:14px;background:linear-gradient(135deg,#22D3EE,#818CF8 55%,#F472B6);
 display:grid;place-items:center;font:800 20px 'Sora',system-ui,sans-serif;color:#fff!important;box-shadow:0 8px 24px rgba(34,211,238,.35)}
.brand b{font:700 18px 'Sora',system-ui,sans-serif;color:#fff!important;display:block;line-height:1.1}
.brand small{color:#A5B4FC!important;font-size:.74rem}
.sb-title{font:700 .72rem 'Inter',system-ui,sans-serif;letter-spacing:.14em;color:#818CF8!important;margin:18px 0 6px;text-transform:uppercase}
.sb-chip{display:inline-block;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.2);border-radius:999px;padding:3px 10px;font-size:.74rem;margin:2px 4px 2px 0;color:#E0E7FF!important}

/* ---------- Hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:26px;padding:34px 40px;color:#fff;
 background:linear-gradient(120deg,#312E81 0%,#4F46E5 38%,#7C3AED 70%,#DB2777 118%);
 box-shadow:0 24px 60px -18px rgba(79,70,229,.55);margin-bottom:18px;animation:rise .6s ease both}
.hero:before{content:"";position:absolute;inset:0;background:radial-gradient(420px 220px at 85% 0%,rgba(255,255,255,.22),transparent 70%),
 radial-gradient(300px 200px at 0% 100%,rgba(34,211,238,.28),transparent 70%)}
.hero svg{position:absolute;right:-10px;bottom:0;width:62%;height:100%;opacity:.55}
.hero-in{position:relative;max-width:760px}
.eyebrow{display:inline-flex;gap:8px;align-items:center;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);
 backdrop-filter:blur(6px);border-radius:999px;padding:5px 14px;font:600 .74rem 'Inter',system-ui,sans-serif;letter-spacing:.1em;text-transform:uppercase}
.hero h1{font:800 2.35rem/1.12 'Sora',sans-serif!important;color:#fff!important;margin:14px 0 10px}
.hero h1 span{background:linear-gradient(90deg,#67E8F9,#FDE68A);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:#E0E7FF;font-size:1.02rem;line-height:1.6;margin:0 0 16px;max-width:680px}
.chip{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);border-radius:999px;
 padding:5px 13px;margin:3px 6px 3px 0;font-size:.8rem;font-weight:500}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(79,70,229,.5)}70%{box-shadow:0 0 0 12px rgba(79,70,229,0)}100%{box-shadow:0 0 0 0 rgba(79,70,229,0)}}

/* ---------- Stepper ---------- */
.stepper-wrap{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:18px 22px 14px;
 box-shadow:0 10px 30px -18px rgba(15,23,42,.25);margin-bottom:16px}
.sp-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;gap:14px;flex-wrap:wrap}
.sp-top b{font:700 .95rem 'Sora',system-ui,sans-serif}
.sp-bar{flex:1;min-width:160px;height:8px;border-radius:99px;background:#EEF2F7;overflow:hidden}
.sp-bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#10B981,#06B6D4,#4F46E5);transition:width .6s}
.sp-pct{font:700 .85rem 'Sora',system-ui,sans-serif;color:var(--indigo)}
.steps{display:grid;grid-template-columns:repeat(12,1fr);gap:0}
.step{position:relative;text-align:center;padding:0 2px}
.step:not(:last-child):after{content:"";position:absolute;top:17px;left:calc(50% + 20px);right:calc(-50% + 20px);height:3px;border-radius:3px;background:#E2E8F0}
.step.done:not(:last-child):after{background:linear-gradient(90deg,#10B981,#34D399)}
.step .dot{width:36px;height:36px;border-radius:50%;margin:0 auto 6px;display:grid;place-items:center;font:700 .8rem 'Sora',system-ui,sans-serif;
 background:#F1F5F9;color:#94A3B8;border:2px solid #E2E8F0;position:relative;z-index:1}
.step.done .dot{background:linear-gradient(135deg,#10B981,#059669);color:#fff;border-color:transparent}
.step.ready .dot{background:#fff;color:var(--indigo);border-color:var(--indigo);animation:pulse 2s infinite}
.step span{display:block;font-size:.68rem;line-height:1.2;color:var(--muted);font-weight:500}
.step.done span{color:#047857}.step.ready span{color:var(--indigo);font-weight:700}
@media(max-width:900px){.steps{grid-template-columns:repeat(6,1fr);row-gap:14px}.step:after{display:none}}

/* ---------- Tabs ---------- */
[role="tablist"]{gap:6px!important;background:#fff!important;padding:6px!important;border-radius:16px!important;border:1px solid var(--line)!important;
 box-shadow:0 8px 24px -16px rgba(15,23,42,.3);flex-wrap:wrap!important;overflow:visible!important}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"],[role="tablist"] [data-testid="stTabHighlight"]{display:none!important}
[role="tab"]{border-radius:11px!important;padding:8px 14px!important;height:auto!important;font-weight:600!important;color:var(--muted)!important;
 white-space:nowrap;border-bottom:0!important;box-shadow:none!important;transition:all .15s}
[role="tab"]::after,[role="tab"]::before{display:none!important}
[role="tab"]:hover{background:#EEF2FF!important;color:var(--indigo)!important}
[role="tab"][aria-selected="true"]{background:linear-gradient(135deg,#4F46E5,#7C3AED)!important;color:#fff!important;
 box-shadow:0 8px 18px -8px rgba(79,70,229,.7)!important}
[role="tab"][aria-selected="true"] *{color:#fff!important}
[role="tabpanel"],[data-baseweb="tab-panel"]{padding-top:18px}
[role="tablist"] + div,[role="tablist"]::after{border:0!important}

/* ---------- Step head ---------- */
.stephead{display:flex;gap:18px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:20px;
 padding:20px 24px;box-shadow:0 12px 34px -22px rgba(79,70,229,.5);margin-bottom:16px;position:relative;overflow:hidden;animation:rise .45s ease both}
.stephead:before{content:"";position:absolute;left:0;top:0;bottom:0;width:6px;background:linear-gradient(180deg,#4F46E5,#06B6D4)}
.stephead .num{font:800 2.1rem 'Sora',system-ui,sans-serif;min-width:70px;height:70px;border-radius:20px;display:grid;place-items:center;color:#fff;
 background:linear-gradient(135deg,#4F46E5,#7C3AED);box-shadow:0 12px 24px -10px rgba(79,70,229,.7)}
.stephead .t{font:700 1.35rem 'Sora',system-ui,sans-serif;color:var(--ink)}
.stephead .d{color:#475569;font-size:.93rem;line-height:1.55;margin-top:3px}
.stephead .txt{flex:1}
.badge{white-space:nowrap;border-radius:999px;padding:6px 14px;font-weight:700;font-size:.78rem}
.badge.done{background:#D1FAE5;color:#047857}.badge.ready{background:#E0E7FF;color:#4338CA}.badge.locked{background:#F1F5F9;color:#64748B}

/* ---------- KPI ---------- */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:6px 0 18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:16px 18px;position:relative;overflow:hidden;
 box-shadow:0 10px 26px -20px rgba(15,23,42,.45);animation:rise .5s ease both;transition:transform .2s}
.kpi:hover{transform:translateY(-3px)}
.kpi:before{content:"";position:absolute;top:0;left:0;right:0;height:4px;background:var(--c,#4F46E5)}
.kpi .l{font-size:.74rem;color:var(--muted);font-weight:600;letter-spacing:.04em;text-transform:uppercase}
.kpi .v{font:800 1.7rem 'Sora',system-ui,sans-serif;color:var(--ink);margin:4px 0 2px}
.kpi .s{font-size:.78rem;color:#64748B}

/* ---------- Verdict / callout / conclusion ---------- */
.vd{display:flex;gap:12px;align-items:flex-start;padding:11px 14px;border-radius:14px;margin:7px 0;font-size:.92rem;line-height:1.55;border:1px solid}
.vd .ic{flex:none;width:26px;height:26px;border-radius:50%;display:grid;place-items:center;font-size:.82rem;font-weight:800;color:#fff}
.vd.ok{background:#ECFDF5;border-color:#A7F3D0}.vd.ok .ic{background:#10B981}
.vd.warn{background:#FFFBEB;border-color:#FDE68A}.vd.warn .ic{background:#F59E0B}
.vd.bad{background:#FEF2F2;border-color:#FECACA}.vd.bad .ic{background:#EF4444}
.vd.info{background:#EFF6FF;border-color:#BFDBFE}.vd.info .ic{background:#3B82F6}
.concl{margin:14px 0 4px;padding:16px 20px;border-radius:16px;color:#fff;font-size:.95rem;line-height:1.6;
 background:linear-gradient(120deg,#4338CA,#7C3AED);box-shadow:0 14px 30px -18px rgba(79,70,229,.8)}
.concl b.h{display:block;font:700 .72rem 'Inter',system-ui,sans-serif;letter-spacing:.14em;text-transform:uppercase;color:#C7D2FE;margin-bottom:4px}
.callout{border-radius:14px;padding:12px 16px;margin:10px 0;border-left:5px solid;font-size:.92rem;line-height:1.55}
.callout b.h{display:block;margin-bottom:2px}
.callout.warn{background:#FFFBEB;border-color:#F59E0B}.callout.info{background:#EFF6FF;border-color:#3B82F6}
.callout.tip{background:#F5F3FF;border-color:#8B5CF6}.callout.ok{background:#ECFDF5;border-color:#10B981}
.empty{text-align:center;padding:34px 20px;border:2px dashed #CBD5E1;border-radius:20px;background:rgba(255,255,255,.6);color:#64748B}
.empty .e{font-size:2.2rem}.empty b{display:block;color:var(--ink);font:700 1.05rem 'Sora',system-ui,sans-serif;margin:6px 0 2px}
.sec{display:flex;align-items:center;gap:10px;margin:22px 0 8px;font:700 1.05rem 'Sora',system-ui,sans-serif;color:var(--ink)}
.sec:after{content:"";flex:1;height:1px;background:linear-gradient(90deg,#CBD5E1,transparent)}
.explain-head{display:flex;gap:12px;align-items:center;margin:26px 0 8px}
.explain-head .i{font-size:1.5rem;width:46px;height:46px;border-radius:14px;display:grid;place-items:center;background:linear-gradient(135deg,#FEF3C7,#FDE68A)}
.explain-head b{font:700 1.1rem 'Sora',system-ui,sans-serif;display:block}.explain-head small{color:var(--muted)}

/* ---------- Architecture flow ---------- */
.flow{display:flex;align-items:stretch;gap:8px;flex-wrap:wrap;margin:8px 0 14px}
.fb{flex:1;min-width:120px;border-radius:14px;padding:12px 10px;text-align:center;font-size:.8rem;border:1px solid var(--line);background:#fff;line-height:1.35}
.fb b{display:block;font:700 .9rem 'Sora',system-ui,sans-serif;margin-bottom:2px}
.fa{align-self:center;color:#94A3B8;font-weight:700}

/* ---------- Widgets ---------- */
button[kind="primary"],[data-testid="stBaseButton-primary"],.stDownloadButton button{
 background:linear-gradient(135deg,#4F46E5,#7C3AED)!important;color:#fff!important;border:0!important;border-radius:13px!important;
 font-weight:700!important;padding:.62rem 1.3rem!important;box-shadow:0 12px 24px -12px rgba(79,70,229,.85)!important;transition:all .2s!important}
button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover,.stDownloadButton button:hover{transform:translateY(-2px);
 box-shadow:0 16px 30px -12px rgba(79,70,229,.95)!important;filter:brightness(1.06)}
button[kind="primary"] *,[data-testid="stBaseButton-primary"] *{color:#fff!important}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--line)!important;border-radius:16px!important;box-shadow:0 8px 22px -20px rgba(15,23,42,.5);margin:6px 0}
[data-testid="stExpander"] summary{font-weight:600}
[data-testid="stAlert"]{border-radius:14px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 8px 22px -20px rgba(15,23,42,.5)}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--line);background:#fff}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .explain-head){background:rgba(255,255,255,.75);border-radius:22px;border:1px solid var(--line);padding:6px 14px 14px}
[data-testid="stProgress"] [role="progressbar"]>div{background:linear-gradient(90deg,#06B6D4,#4F46E5,#7C3AED)!important}
[data-testid="stFileUploader"] section{border-radius:16px;border:2px dashed #A5B4FC;background:#EEF2FF}
.footer{text-align:center;color:#94A3B8;font-size:.78rem;margin-top:36px}
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)


# ---------- helper HTML ----------
def md2html(s):
    s = html.escape(str(s))
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def callout(kind, title, body):
    st.markdown(f'<div class="callout {kind}"><b class="h">{md2html(title)}</b>{md2html(body)}</div>', unsafe_allow_html=True)


def verdicts(items):
    icons = {"ok": "✓", "warn": "!", "bad": "✕", "info": "i"}
    st.markdown("".join(f'<div class="vd {k}"><div class="ic">{icons[k]}</div><div>{md2html(t)}</div></div>'
                        for k, t in items), unsafe_allow_html=True)


def conclusion(text):
    st.markdown(f'<div class="concl"><b class="h">Kesimpulan sederhana</b>{md2html(text)}</div>', unsafe_allow_html=True)


def kpis(items, ph=None):
    """items: (label, nilai, keterangan, warna)"""
    cards = "".join(f'<div class="kpi" style="--c:{c};animation-delay:{i * 70}ms"><div class="l">{html.escape(l)}</div>'
                    f'<div class="v">{html.escape(str(v))}</div><div class="s">{html.escape(s)}</div></div>'
                    for i, (l, v, s, c) in enumerate(items))
    (ph or st).markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


def section(title, icon="◆"):
    st.markdown(f'<div class="sec"><span style="color:#4F46E5">{icon}</span>{html.escape(title)}</div>', unsafe_allow_html=True)


def empty_state(title, msg, icon="🧩"):
    st.markdown(f'<div class="empty"><div class="e">{icon}</div><b>{html.escape(title)}</b>{html.escape(msg)}</div>', unsafe_allow_html=True)


PROG = ("val_F1", "val_precision", "val_recall", "F1", "precision", "recall", "AP", "event_recall")


def show_df(df, height=None, index=False):
    cfg = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.3f") for c in df.columns if c in PROG}
    cfg.update({c: st.column_config.TextColumn(c, width="medium") for c in df.columns if c in ("model", "machine", "mesin")})
    kw = {"height": height} if height else {}
    st.dataframe(df, width="stretch", column_config=cfg, hide_index=not index, **kw)


# ---------- hero ----------
def hero():
    rng = np.random.default_rng(7)
    xs = np.linspace(0, 600, 70)
    ys = 150 + np.cumsum(rng.normal(0, 7, 70)) * .35 - np.arange(70) * .25
    ys[[22, 41, 58]] -= [70, 95, 80]
    pts = " ".join(f"{x:.0f},{min(max(y, 25), 190):.0f}" for x, y in zip(xs, ys))
    spikes = "".join(f'<circle cx="{xs[i]:.0f}" cy="{min(max(ys[i], 25), 190):.0f}" r="7" fill="#FDE68A" stroke="#fff" stroke-width="2"/>'
                     for i in (22, 41, 58))
    svg = (f'<svg viewBox="0 0 600 220" preserveAspectRatio="none"><defs><linearGradient id="g" x1="0" x2="1">'
           f'<stop offset="0" stop-color="#67E8F9" stop-opacity=".1"/><stop offset="1" stop-color="#FDE68A"/></linearGradient></defs>'
           f'<polyline points="{pts}" fill="none" stroke="url(#g)" stroke-width="3.5" stroke-linejoin="round"/>{spikes}</svg>')
    chips = "".join(f'<span class="chip">{c}</span>' for c in
                    ["⏱ Horizon 24 jam · 144 interval", "🧠 LSTM vs Attention-LSTM", "🌐 Waktu UTC", "🔬 12 langkah, dijalankan manual"])
    st.markdown(f"""<div class="hero">{svg}<div class="hero-in">
      <span class="eyebrow">CoMoPI · Predictive Maintenance</span>
      <h1>Prediksi waktu onset alarm <span>AL_53 / AL_54</span></h1>
      <p>Model Time-to-Event menebak <b>kapan</b> alarm gabungan pertama akan menyala dalam 24 jam ke depan,
      lalu membandingkan LSTM biasa dengan LSTM ber-attention, langkah demi langkah.</p>{chips}</div></div>""",
                unsafe_allow_html=True)


# ---------- stepper & step head ----------
STEP_NAMES = ["Persiapan", "Baca data", "Bersihkan", "Audit", "Window", "Normalisasi", "Model", "Training",
              "Prediksi", "Eksperimen", "Banding", "Ekspor"]
PREREQ = {1: None, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: None, 8: 6, 9: 8, 10: 9, 11: 10, 12: 1}


def step_done():
    return ["out" in S, "raw" in S, "df" in S, "machines" in S, "plans" in S, "scaled" in S, bool(S.get("model_shown")),
            bool(S.get("train_runs")), bool(S.get("evals")), "results" in S, "compare" in S, "zip_bytes" in S]


def step_status(n, done=None):
    done = done or step_done()
    if done[n - 1]:
        return "done"
    pre = PREREQ[n]
    return "ready" if pre is None or done[pre - 1] else "locked"


def stepper_html():
    done = step_done()
    nd = sum(done)
    first_ready = next((i for i in range(12) if not done[i] and step_status(i + 1, done) == "ready"), None)
    cells = ""
    for i in range(12):
        cls = "done" if done[i] else ("ready" if i == first_ready else "todo")
        dot = "✓" if done[i] else f"{i + 1:02d}"
        cells += f'<div class="step {cls}"><div class="dot">{dot}</div><span>{STEP_NAMES[i]}</span></div>'
    return (f'<div class="stepper-wrap"><div class="sp-top"><b>Progres analisis</b>'
            f'<div class="sp-bar"><i style="width:{nd / 12 * 100:.0f}%"></i></div>'
            f'<span class="sp-pct">{nd} dari 12 langkah selesai</span></div><div class="steps">{cells}</div></div>')


class StepHead:
    LABEL = {"done": "✓ Selesai", "ready": "● Siap dijalankan", "locked": "🔒 Menunggu langkah sebelumnya"}

    def __init__(self, n, title, desc):
        self.n, self.title, self.desc = n, title, desc
        self.ph = st.empty()
        self.render()

    def render(self):
        stt = step_status(self.n)
        self.ph.markdown(
            f'<div class="stephead"><div class="num">{self.n:02d}</div><div class="txt"><div class="t">{html.escape(self.title)}</div>'
            f'<div class="d">{md2html(self.desc)}</div></div><div class="badge {stt}">{self.LABEL[stt]}</div></div>',
            unsafe_allow_html=True)


# ---------- kotak penjelasan 3 tab ----------
def explain(goal, read, gloss, dyn=None, caution=None):
    with st.container(border=True):
        st.markdown('<div class="explain-head"><div class="i">💡</div><div><b>Penjelasan hasil langkah ini</b>'
                    '<small>Mulai dari tab pertama: arti hasil Anda sekarang, lalu cara membaca tampilan dan istilahnya.</small>'
                    '</div></div>', unsafe_allow_html=True)
        t1, t2, t3 = st.tabs(["🧭 Hasil Anda artinya apa?", "📖 Cara membaca tampilan", "🔤 Istilah & catatan penting"])
        with t1:
            if dyn is not None:
                dyn()
            else:
                callout("info", "Belum ada hasil untuk dijelaskan", "Jalankan langkah ini dulu. Setelah selesai, kotak ini akan "
                        "menerjemahkan angka-angka Anda menjadi kesimpulan yang mudah dipahami.")
        with t2:
            st.markdown("**Tujuan langkah ini**")
            st.markdown(goal)
            st.markdown("**Cara membaca apa yang tampil di layar**")
            st.markdown(read)
        with t3:
            st.markdown(gloss)
            if caution:
                callout("warn", "Hati-hati menyimpulkan", caution)


def arch_html(att):
    col = C_ATT if att else C_LSTM
    mid = ("Attention<br><small>beri bobot tiap langkah riwayat, lalu rata-rata berbobot</small>" if att
           else "Ambil langkah terakhir<br><small>hidden state terakhir = ringkasan riwayat</small>")
    box = lambda t, s, c=col: f'<div class="fb" style="border-top:4px solid {c}"><b>{t}</b>{s}</div>'
    arrow = '<div class="fa">➜</div>'
    return ('<div class="flow">' + box("Input", "T langkah × 121 fitur<br><small>T = 36 / 72 / 144</small>") + arrow
            + box("LSTM", "64 unit tersembunyi<br><small>membaca urutan waktu</small>") + arrow
            + box("Ringkasan", mid) + arrow
            + box("Dropout + Linear", "→ 145 nilai<br><small>dropout 0,2</small>") + arrow
            + box("Softmax", "145 probabilitas<br><small>144 interval + tidak terjadi</small>") + '</div>')


# kelompok state berurutan; menjalankan ulang suatu langkah menghapus hasil langkah setelahnya
STATE_GROUPS = [["out", "cfg"], ["raw", "csv_name"], ["df", "cleaning"], ["machines", "audit", "audit_fig"],
                ["plans", "eligibility"], ["scaled"], ["train_runs"], ["evals"], ["results", "predictions"],
                ["compare"], ["zip_bytes", "zip_name"]]


def reset_from(key):
    idx = next(i for i, grp in enumerate(STATE_GROUPS) if key in grp)
    for grp in STATE_GROUPS[idx:]:
        for k in grp:
            S.pop(k, None)


# ----------------------------------------------------------------------------
# Sidebar: konfigurasi
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">C</div><div><b>CoMoPI</b><small>TTE · LSTM vs Attention</small></div></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sb-title">📂 Sumber data</div>', unsafe_allow_html=True)
    DATA_SOURCE = st.radio("Sumber data", ["upload", "local", "demo"], label_visibility="collapsed",
                           format_func={"upload": "Upload CSV", "local": "Path lokal", "demo": "Demo (uji kode)"}.get)
    st.markdown('<div class="sb-title">🪟 Jendela & sampling</div>', unsafe_allow_html=True)
    WINDOWS = st.multiselect("Panjang riwayat (jam)", [6, 12, 24], default=[6, 12, 24])
    STRIDE = st.number_input("Stride (x10 menit)", 1, 144, 6, help="6 = skor setiap jam")
    st.markdown('<div class="sb-title">🧪 Training</div>', unsafe_allow_html=True)
    seed_text = st.text_input("Seed (pisahkan koma)", "42,123,2026")
    EPOCHS = st.number_input("Epoch maksimum", 1, 500, 25)
    st.markdown('<div class="sb-title">✅ Kriteria kelayakan mesin</div>', unsafe_allow_html=True)
    MIN_EVENTS = st.number_input("Min. episode unik training", 1, 100, 2)
    MIN_WINDOWS = st.number_input("Min. window train/val", 1, 10000, 30)
try:
    SEEDS = [int(s) for s in seed_text.split(",") if s.strip()]
except ValueError:
    SEEDS = [42]
    st.sidebar.error("Seed harus berupa angka dipisah koma")
if DATA_SOURCE == "demo":
    SEEDS, EPOCHS = [42], 1
    st.sidebar.info("Mode demo: seed=42, epoch=1. Bukan hasil empiris.")
if not WINDOWS:
    WINDOWS = [6, 12, 24]
WARM = max(WINDOWS) * 6
st.sidebar.markdown(f'<div class="sb-title">⚙️ Lingkungan</div><span class="sb-chip">Device: {DEVICE}</span>'
                    f'<span class="sb-chip">Horizon {H} interval</span><span class="sb-chip">UTC</span>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Utilitas
# ----------------------------------------------------------------------------
def save_df(df, name, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(folder) / (name + ".csv"), index=False)


def finish_fig(fig, name, folder):
    """Simpan gambar ke file dan kembalikan bytes PNG (ringan untuk ditampilkan ulang)."""
    fig.tight_layout()
    Path(folder).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(folder) / (name + ".png"), dpi=160)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def need(*keys):
    missing = [k for k in keys if k not in S]
    if missing:
        callout("warn", "Langkah sebelumnya belum dijalankan",
                "Jalankan tab langkah sebelumnya terlebih dahulu (lihat indikator progres di atas).")
        return False
    return True


# ----------------------------------------------------------------------------
# Logika inti (sama dengan notebook)
# ----------------------------------------------------------------------------
def build_machines(df):
    machines, audit = {}, []
    for mid, g in df.groupby("_serial"):
        g = g.reset_index(drop=True)
        t = g["_time"]
        gap = t.diff().ne(pd.Timedelta(minutes=10)).to_numpy().copy()
        gap[0] = True
        active = g[TARGETS].gt(0).any(axis=1).to_numpy()
        onset = active & ~np.r_[False, active[:-1]] & ~gap
        machines[str(mid)] = (g, gap, active, onset)
        audit.append(dict(machine=mid, rows=len(g), gaps=int(gap.sum() - 1), onsets=int(onset.sum()),
                          zero_fraction=float((g[FEATURES] == 0).to_numpy().mean())))
    return machines, pd.DataFrame(audit)


def manifest(g, gap, active, onset):
    N = len(g)
    cuts = [0, int(.6 * N), int(.8 * N), N]
    rows = []
    warm = WARM
    events = np.flatnonzero(onset)
    gp = np.r_[0, np.cumsum(gap)]
    ap = np.r_[0, np.cumsum(active)]
    for split, a, b in zip(["train", "val", "test"], cuts[:-1], cuts[1:]):
        for i in range(a + warm - 1, b - H, STRIDE):
            start = i - warm + 1
            if gp[i + H + 1] - gp[start + 1] or ap[i + 1] - ap[start]:
                continue
            k = np.searchsorted(events, i + 1)
            e = events[k] if k < len(events) and events[k] <= i + H else -1
            rows.append((split, i, int(e), int(e - i - 1) if e >= 0 else H))
    return pd.DataFrame(rows, columns=["split", "origin", "event", "label"])


def scale(g):
    x = np.log1p(g[FEATURES].to_numpy(dtype=np.float32))
    train = x[:int(.6 * len(x))]
    lo = train.min(0)
    hi = train.max(0)
    den = np.where(hi > lo, hi - lo, 1)
    return ((x - lo) / den).astype("float32"), lo, hi


class Windows(Dataset):
    def __init__(self, x, m, w):
        self.x = x
        self.m = m.reset_index(drop=True)
        self.w = w

    def __len__(self):
        return len(self.m)

    def __getitem__(self, j):
        i = int(self.m.origin.iloc[j])
        return torch.from_numpy(self.x[i - self.w + 1:i + 1]), int(self.m.label.iloc[j])


class Predictor(nn.Module):
    def __init__(self, attention=False):
        super().__init__()
        self.lstm = nn.LSTM(121, 64, batch_first=True)
        self.attention = attention
        if attention:
            self.score = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(64, H + 1))

    def forward(self, x):
        h, _ = self.lstm(x)
        a = None
        if self.attention:
            a = self.score(h).squeeze(-1).softmax(1)
            c = (h * a.unsqueeze(-1)).sum(1)
        else:
            c = h[:, -1]
        return self.head(c), a


def infer(model, loader):
    model.eval()
    pp, yy, aa = [], [], []
    with torch.no_grad():
        for x, y in loader:
            z, a = model(x.to(DEVICE))
            pp.append(z.softmax(1).cpu().numpy())
            yy.extend(y.numpy())
            if a is not None:
                aa.append(a.cpu().numpy())
    return (np.concatenate(pp) if pp else np.empty((0, H + 1)),
            np.array(yy, dtype=int),
            np.concatenate(aa) if aa else None)


def train_model(x, m, w, att, seed, folder, epochs, cb=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loaders = {s: DataLoader(Windows(x, m[m.split == s], w), batch_size=64, shuffle=(s == "train"))
               for s in ["train", "val", "test"]}
    model = Predictor(att).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    loss = nn.CrossEntropyLoss()
    best, hist, stale = np.inf, [], 0
    for ep in range(epochs):
        model.train()
        total, count = 0, 0
        for xx, y in loaders["train"]:
            xx, y = xx.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            z, _ = model(xx)
            l = loss(z, y)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            total += l.item() * len(y)
            count += len(y)
        p, y, _ = infer(model, loaders["val"])
        vl = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean()
        hist.append([ep + 1, total / count, vl])
        if cb:
            cb(ep + 1, epochs, total / count, vl)
        if vl < best:
            best, stale = vl, 0
            torch.save(model.state_dict(), folder / "best.pt")
        else:
            stale += 1
        if stale >= 5:
            break
    model.load_state_dict(torch.load(folder / "best.pt", map_location=DEVICE, weights_only=True))
    history = pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss"])
    save_df(history, "05_history", folder)
    fig, ax = plt.subplots()
    history.plot(x="epoch", ax=ax, marker="o", ms=3.5)
    ax.set_title("Training dan validation loss")
    loss_png = finish_fig(fig, "05_loss", folder)

    p, y, _ = infer(model, loaders["val"])
    risk = p[:, :H].sum(1)
    actual = y < H
    candidates = np.unique(np.r_[np.linspace(.01, .99, 99), risk, 1.000001])
    scores = []
    for th in candidates:
        pr, re, f, _ = precision_recall_fscore_support(actual, risk >= th, average="binary", zero_division=0)
        scores.append((th, pr, re, f))
    table = pd.DataFrame(scores, columns=["threshold", "precision", "recall", "f1"])
    save_df(table, "06_threshold", folder)
    th = float(table.sort_values(["f1", "threshold"], ascending=False).iloc[0].threshold)
    return dict(test=infer(model, loaders["test"]), th=th, history=history, table=table, loss_png=loss_png)


def evaluate(g, m, p, y, th, folder):
    folder = Path(folder)
    z = m[m.split == "test"].reset_index(drop=True)
    assert len(z) == len(p)
    risk = p[:, :H].sum(1)
    tte = (p[:, :H] @ (np.arange(1, H + 1) / 6)) / np.maximum(risk, 1e-30)
    pos = y < H
    alert = risk >= th
    origin = g["_time"].iloc[z.origin.to_numpy()].reset_index(drop=True)
    actual_tte = np.where(pos, (y + 1) / 6, np.nan)
    pred_time = origin + pd.to_timedelta(tte, unit="h")
    actual_time = origin + pd.to_timedelta(actual_tte, unit="h")
    out = pd.DataFrame({"origin_utc": origin, "actual_onset_utc": actual_time, "risk": risk, "threshold": th,
                        "alert": alert, "actual_tte_hours": actual_tte, "pred_tte_hours": tte,
                        "conditional_pred_utc": pred_time, "issued_pred_utc": pred_time.where(alert),
                        "error_hours": tte - actual_tte, "event_index": z.event})
    save_df(out, "07_predictions", folder)
    err = tte[pos] - actual_tte[pos]
    pr, re, f, _ = precision_recall_fscore_support(pos, alert, average="binary", zero_division=0) if len(y) else (np.nan,) * 4

    # level event: alert paling awal per episode, satu-ke-satu, cooldown 24 jam
    used, last, events, false = set(), None, [], 0
    for j in np.flatnonzero(alert):
        if last is not None and origin.iloc[j] - last < pd.Timedelta(hours=24):
            continue
        last = origin.iloc[j]
        e = int(z.event.iloc[j])
        matched = e >= 0 and e not in used
        if matched:
            used.add(e)
        else:
            false += 1
        events.append({"origin_utc": last, "predicted_utc": pred_time.iloc[j],
                       "actual_utc": actual_time.iloc[j] if matched else pd.NaT, "matched": matched,
                       "lead_hours": actual_tte[j] if matched else np.nan,
                       "error_hours": (tte[j] - actual_tte[j] if matched else np.nan)})
    ev = pd.DataFrame(events, columns=["origin_utc", "predicted_utc", "actual_utc", "matched", "lead_hours", "error_hours"])
    save_df(ev, "07_alerts", folder)
    ne = z.loc[z.event >= 0, "event"].nunique()
    matched_err = ev.loc[ev.matched == True, "error_hours"].to_numpy(dtype=float)  # noqa: E712
    result = dict(
        test_windows=len(y), positive_windows=int(pos.sum()), test_episodes=ne,
        AP=average_precision_score(pos, risk) if pos.any() and (~pos).any() else np.nan,
        precision=pr, recall=re if pos.any() else np.nan, F1=f if pos.any() else np.nan,
        Brier=np.mean((risk - pos) ** 2) if len(y) else np.nan,
        MSE_hours2=np.mean(err ** 2) if len(err) else np.nan,
        RMSE_hours=np.sqrt(np.mean(err ** 2)) if len(err) else np.nan,
        MAE_hours=np.mean(abs(err)) if len(err) else np.nan,
        matched_episodes=len(used), event_recall=len(used) / ne if ne else np.nan, false_alerts=false,
        matched_MAE_hours=np.mean(abs(matched_err)) if len(matched_err) else np.nan)

    figs, cm_df = [], None
    if len(y):
        fig, ax = plt.subplots()
        ax.plot(origin, risk, label="Risiko", color=C_LSTM, lw=1.6)
        ax.fill_between(origin, risk, alpha=.10, color=C_LSTM)
        ax.axhline(th, ls="--", color="#EF4444", label=f"Threshold ({th:.2f})")
        ax.scatter(origin[pos], risk[pos], s=14, color=C_ATT, zorder=3, label="Pra-onset aktual")
        ax.legend(loc="upper right", fontsize=8)
        fig.autofmt_xdate()
        ax.set_title("Risiko onset pada data test")
        figs.append(("Risiko vs waktu", finish_fig(fig, "07_risk", folder)))
        cm = confusion_matrix(pos, alert, labels=[False, True])
        cm_df = pd.DataFrame(cm, index=["aktual_neg", "aktual_pos"], columns=["pred_neg", "pred_pos"])
        save_df(cm_df, "07_confusion", folder)
    if pos.any():
        fig, ax = plt.subplots()
        ax.scatter(actual_tte[pos], tte[pos], s=16, color=C_LSTM, alpha=.55, edgecolor="white", lw=.4)
        ax.plot([0, 24], [0, 24], "--", color="#94A3B8", label="Prediksi sempurna")
        ax.legend(fontsize=8)
        ax.set(xlabel="TTE aktual (jam)", ylabel="TTE prediksi (jam)", title="TTE aktual vs prediksi")
        figs.append(("TTE aktual vs prediksi", finish_fig(fig, "07_actual_pred", folder)))
    return dict(result=result, out=out, ev=ev, cm=cm_df, figs=figs)




# ----------------------------------------------------------------------------
# Helper tampilan hasil
# ----------------------------------------------------------------------------
MODELS = ["LSTM", "Attention-LSTM"]
KEYS = ["machine", "hours", "seed", "model"]
BASELINE_RMSE = 6.9  # RMSE menebak 12 jam bila onset aktual tersebar merata 0-24 jam


def fmt(v, nd=3):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def mlabel(m):
    return ("🔶 " if m == "Attention-LSTM" else "🔷 ") + m


def eligible_machines():
    return list(S["eligibility"].loc[S["eligibility"].eligible, "machine"])


# ---------- training (Langkah 08) ----------
def make_train_run(res, mid, h, sd, name, folder):
    hist, tab, th = res["history"], res["table"], res["th"]
    bi = int(hist.val_loss.idxmin())
    row = tab[tab.threshold == th].iloc[0]
    return dict(machine=mid, hours=h, seed=sd, model=name, folder=folder, th=th, history=hist, table=tab,
                loss_png=res["loss_png"], test=res["test"], epochs_run=len(hist), best_epoch=int(hist.loc[bi, "epoch"]),
                best_val_loss=float(hist.val_loss.min()), train_loss_at_best=float(hist.loc[bi, "train_loss"]),
                val_precision=float(row.precision), val_recall=float(row.recall), val_f1=float(row.f1))


def runs_summary(runs):
    return pd.DataFrame([{
        "mesin": r["machine"], "riwayat_jam": r["hours"], "seed": r["seed"], "model": r["model"],
        "epoch_berjalan": r["epochs_run"], "epoch_terbaik": r["best_epoch"],
        "train_loss": round(r["train_loss_at_best"], 4), "val_loss_terbaik": round(r["best_val_loss"], 4),
        "threshold": round(r["th"], 4), "val_precision": round(r["val_precision"], 3),
        "val_recall": round(r["val_recall"], 3), "val_F1": round(r["val_f1"], 3)} for r in runs])


def interpret_train(r):
    v = []
    if r["epochs_run"] < int(EPOCHS):
        v.append(("ok", f"**Berhenti otomatis di epoch {r['epochs_run']}** (early stopping): nilai val loss tidak membaik 5 epoch berturut-turut, "
                        f"jadi model terbaik diambil dari **epoch {r['best_epoch']}**."))
    elif r["best_epoch"] == r["epochs_run"]:
        v.append(("warn", f"Val loss **masih membaik sampai epoch terakhir ({r['epochs_run']})**. Model kemungkinan belum selesai belajar; "
                          f"naikkan *Epoch maksimum* di sidebar bila ingin hasil lebih matang."))
    else:
        v.append(("ok", f"Training berjalan penuh {r['epochs_run']} epoch; titik terbaik ada di **epoch {r['best_epoch']}**."))
    gap = r["best_val_loss"] - r["train_loss_at_best"]
    if gap > 0.3:
        v.append(("warn", f"Val loss **{gap:.2f} lebih tinggi** dari train loss. Model lebih hafal data latih daripada memahami pola (indikasi overfitting)."))
    else:
        v.append(("ok", "Train loss dan val loss berdekatan, jadi model tidak terlihat sekadar menghafal data latih."))
    if r["val_f1"] == 0:
        v.append(("bad", "**F1 validasi = 0**: pada threshold terpilih, model tidak berhasil menandai satu pun window pra-onset. "
                         "Biasanya karena kejadian terlalu langka sehingga risiko selalu kecil. Ini hasil jujur, bukan bug."))
    else:
        v.append(("info", f"Threshold risiko **{r['th']:.3f}** dipilih karena memberi F1 validasi tertinggi (**{r['val_f1']:.3f}**): "
                          f"dari alert yang keluar **{r['val_precision'] * 100:.0f}%** benar (precision), dan **{r['val_recall'] * 100:.0f}%** "
                          f"window pra-onset berhasil terdeteksi (recall)."))
    return v


def render_train_run(r, expanded=False):
    title = f"{mlabel(r['model'])}  ·  {r['machine']}  ·  {r['hours']} jam  ·  seed {r['seed']}   —   val F1 {r['val_f1']:.3f}"
    with st.expander(title, expanded=expanded):
        kpis([("Epoch terbaik", f"{r['best_epoch']}/{r['epochs_run']}", "dari epoch yang berjalan", "#4F46E5"),
              ("Val loss terbaik", f"{r['best_val_loss']:.3f}", f"train loss {r['train_loss_at_best']:.3f}", "#06B6D4"),
              ("Threshold risiko", f"{r['th']:.3f}", "alert jika risiko ≥ nilai ini", "#F59E0B"),
              ("F1 validasi", f"{r['val_f1']:.3f}", f"P {r['val_precision']:.2f} · R {r['val_recall']:.2f}", "#10B981")])
        c1, c2 = st.columns([1.1, 1])
        c1.image(r["loss_png"], width="stretch")
        c1.caption("Kurva loss: garis biru = data latih, oranye = validasi. Semakin rendah semakin baik.")
        with c2:
            st.markdown("**10 threshold dengan F1 validasi tertinggi**")
            show_df(r["table"].sort_values(["f1", "threshold"], ascending=False).head(10).rename(columns={"f1": "F1"}), height=300)
        with st.expander("Lihat tabel loss per epoch"):
            show_df(r["history"])
        verdicts(interpret_train(r))


# ---------- evaluasi (Langkah 09) ----------
def eval_summary(evals):
    rows = []
    for e in evals:
        rs = e["result"]
        rows.append({"mesin": e["machine"], "riwayat_jam": e["hours"], "seed": e["seed"], "model": e["model"],
                     "window_test": rs["test_windows"], "window_positif": rs["positive_windows"],
                     "episode_test": rs["test_episodes"], "AP": rs["AP"], "precision": rs["precision"],
                     "recall": rs["recall"], "F1": rs["F1"], "Brier": rs["Brier"], "RMSE_jam": rs["RMSE_hours"],
                     "MAE_jam": rs["MAE_hours"], "event_recall": rs["event_recall"], "false_alerts": rs["false_alerts"]})
    return pd.DataFrame(rows)


def interpret_eval(e):
    rs, v = e["result"], []
    if rs["positive_windows"] == 0:
        return [("info", "Data test **tidak memiliki window pra-onset**, sehingga precision, recall, AP, dan galat waktu tidak dapat dihitung (n/a). "
                         "Ini keterbatasan data, bukan kesalahan model.")]
    f1 = rs["F1"] if not np.isnan(rs["F1"]) else 0
    lvl = "ok" if f1 >= .5 else ("warn" if f1 > 0 else "bad")
    v.append((lvl, f"Dari **{rs['positive_windows']}** window yang benar-benar menjelang onset, **{fmt(rs['recall'] * 100, 0)}%** terdeteksi (recall). "
                   f"Dari seluruh window yang diberi alert, **{fmt(rs['precision'] * 100, 0)}%** memang benar (precision). F1 = **{fmt(f1)}**."))
    if not np.isnan(rs["RMSE_hours"]):
        l2 = "ok" if rs["RMSE_hours"] < BASELINE_RMSE * .75 else ("warn" if rs["RMSE_hours"] < BASELINE_RMSE else "bad")
        v.append((l2, f"Rata-rata tebakan waktu meleset sekitar **{fmt(rs['MAE_hours'], 1)} jam** (MAE); RMSE **{fmt(rs['RMSE_hours'], 1)} jam**. "
                      f"Pembanding kasar: menebak selalu 12 jam menghasilkan RMSE ≈ {BASELINE_RMSE} jam."))
    v.append(("ok" if rs["event_recall"] >= .5 else "warn",
              f"Pada level kejadian: **{rs['matched_episodes']} dari {rs['test_episodes']} episode** onset berhasil diperingatkan lebih dulu, "
              f"dengan **{rs['false_alerts']} alert palsu**."))
    return v


def render_eval_run(e, expanded=False):
    rs = e["result"]
    title = (f"{mlabel(e['model'])}  ·  {e['machine']}  ·  {e['hours']} jam  ·  seed {e['seed']}   —   "
             f"F1 {fmt(rs['F1'])} · RMSE {fmt(rs['RMSE_hours'], 2)} jam")
    with st.expander(title, expanded=expanded):
        kpis([("F1", fmt(rs["F1"]), f"P {fmt(rs['precision'], 2)} · R {fmt(rs['recall'], 2)}", "#4F46E5"),
              ("AP", fmt(rs["AP"]), "kualitas peringkat risiko", "#06B6D4"),
              ("RMSE waktu", f"{fmt(rs['RMSE_hours'], 2)} jam", f"MAE {fmt(rs['MAE_hours'], 2)} jam", "#F97316"),
              ("Episode terdeteksi", f"{rs['matched_episodes']}/{rs['test_episodes']}", f"{rs['false_alerts']} alert palsu", "#10B981")])
        imgs = [(t, p) for t, p in e["figs"]] + ([("Bobot attention", e["att_png"])] if e.get("att_png") else [])
        if imgs:
            for col, (t, p) in zip(st.columns(len(imgs)), imgs):
                col.image(p, caption=t, width="stretch")
        verdicts(interpret_eval(e))
        c1, c2 = st.columns([1, 1])
        if e["cm"] is not None:
            c1.markdown("**Confusion matrix (level window)**")
            c1.dataframe(e["cm"], width="stretch")
            c1.caption("Baris = kenyataan, kolom = prediksi. Pojok kanan bawah = alert yang benar; kiri bawah = onset yang terlewat.")
        c2.markdown("**Alert level kejadian**")
        c2.dataframe(e["ev"], width="stretch", height=200)
        with st.expander("Prediksi tiap window test (maks. 300 baris; lengkap ada di CSV)"):
            st.dataframe(e["out"].head(300), width="stretch", height=260)


def agg_kpis(evals, ph=None):
    df = eval_summary(evals)
    kpis([("Model dievaluasi", len(df), f"{df.mesin.nunique()} mesin", "#4F46E5"),
          ("Rata-rata F1", fmt(df.F1.mean()), "semua run (n/a diabaikan)", "#06B6D4"),
          ("Rata-rata AP", fmt(df.AP.mean()), "peringkat risiko", "#8B5CF6"),
          ("Rata-rata RMSE", f"{fmt(df.RMSE_jam.mean(), 2)} jam", "galat waktu prediksi", "#F97316"),
          ("Alert palsu", int(df.false_alerts.sum()), "total seluruh run", "#EF4444")], ph)


def train_kpis(runs, ph=None):
    sm = runs_summary(runs)
    kpis([("Model dilatih", len(runs), f"{sm.mesin.nunique()} mesin", "#4F46E5"),
          ("Rata-rata epoch", f"{sm.epoch_berjalan.mean():.1f}", f"maks {int(EPOCHS)}", "#06B6D4"),
          ("Rata-rata val loss", f"{sm.val_loss_terbaik.mean():.3f}", "makin kecil makin baik", "#8B5CF6"),
          ("Rata-rata F1 validasi", f"{sm.val_F1.mean():.3f}", "pada threshold terpilih", "#10B981"),
          ("F1 validasi = 0", int((sm.val_F1 == 0).sum()), "run tanpa deteksi", "#EF4444")], ph)


# ----------------------------------------------------------------------------
# Tampilan utama
# ----------------------------------------------------------------------------
try:
    if st.context.theme.type == "dark":
        st.warning("Tema gelap terdeteksi. Aplikasi ini dirancang untuk **tema terang**: buka menu ⋮ → Settings → Theme → Light, "
                   "atau salin file `.streamlit/config.toml` yang disertakan.")
except Exception:
    pass

hero()
stepper_ph = st.empty()
stepper_ph.markdown(stepper_html(), unsafe_allow_html=True)

labels = ["01 · Persiapan", "02 · Baca data", "03 · Pembersihan", "04 · Audit mesin", "05 · Window", "06 · Normalisasi",
          "07 · Model", "08 · Training", "09 · Prediksi", "10 · Eksperimen", "11 · Perbandingan", "12 · Ekspor"]
tabs = st.tabs(labels)

# ============================ 01 PERSIAPAN ====================================
with tabs[0]:
    hd = StepHead(1, "Persiapan", "Membuat folder hasil dan mencatat semua parameter percobaan dari sidebar, agar percobaan bisa diulang persis sama.")
    if st.button("▶  Jalankan Langkah 01", key="run01", type="primary"):
        reset_from("out")
        out = Path("hasil_TTE_" + time.strftime("%Y%m%d_%H%M%S")).resolve()
        out.mkdir(exist_ok=True)
        S["out"] = out
        S["cfg"] = dict(source=DATA_SOURCE, windows=WINDOWS, seeds=SEEDS, epochs=int(EPOCHS), stride=int(STRIDE),
                        min_events=int(MIN_EVENTS), min_windows=int(MIN_WINDOWS))
    if "out" in S:
        section("Hasil langkah 01", "📁")
        st.success(f"Folder keluaran dibuat: `{S['out']}`")
        c = S["cfg"]
        kpis([("Riwayat (jam)", ", ".join(map(str, c["windows"])), "panjang input model", "#4F46E5"),
              ("Seed", len(c["seeds"]), ", ".join(map(str, c["seeds"])), "#06B6D4"),
              ("Epoch maks.", c["epochs"], "per training", "#8B5CF6"),
              ("Stride", f"{c['stride'] * 10} mnt", "jarak antar titik prediksi", "#F59E0B"),
              ("Device", str(DEVICE).upper(), "tempat training", "#10B981")])
        with st.expander("Lihat konfigurasi lengkap (JSON)"):
            st.json({**c, "horizon_interval": H, "device": str(DEVICE), "warmup_jam": WARM / 6})

    def dyn01():
        c = S["cfg"]
        per_machine = len(c["windows"]) * len(c["seeds"]) * 2
        v = [("info", f"Semua file hasil (CSV, grafik, model) akan disimpan di folder **{S['out'].name}**. Folder ini yang nanti di-ZIP di Langkah 12."),
             ("info", f"**Warm-up {WARM / 6:.0f} jam**: titik prediksi pertama baru boleh diambil setelah {WARM / 6:.0f} jam data (sebesar riwayat terpanjang). "
                      f"Akibatnya riwayat {', '.join(map(str, c['windows']))} jam diuji pada **titik waktu yang persis sama**, sehingga perbandingannya adil."),
             ("info", f"Tiap mesin layak akan dilatih **{per_machine} model** = {len(c['windows'])} riwayat × {len(c['seeds'])} seed × 2 jenis model, "
                      f"masing-masing maksimal {c['epochs']} epoch."),
             ("info", f"Skor risiko dihitung setiap **{c['stride'] * 10} menit** (stride {c['stride']}).")]
        v.append(("warn", "Training berjalan di **CPU**; bisa lama bila data besar. Kurangi seed/epoch untuk uji cepat.") if str(DEVICE) == "cpu"
                 else ("ok", "**GPU (CUDA)** terdeteksi, training akan lebih cepat."))
        if c["source"] == "demo":
            v.append(("warn", "Mode **demo**: data sintetis, seed=42, epoch=1. Hanya untuk menguji bahwa aplikasi berjalan, **bukan hasil untuk tesis**."))
        verdicts(v)
        conclusion("Persiapan selesai. Tidak ada yang bisa 'salah' pada langkah ini; angka-angka di atas hanya mengingatkan seberapa besar pekerjaan yang akan dilakukan. Lanjut ke Langkah 02 untuk membaca data.")

    explain(
        goal="Sebelum menyentuh data, aplikasi membuat **satu folder khusus** untuk percobaan ini dan *membekukan* pengaturan Anda. "
             "Dengan begitu setiap CSV, grafik, dan model hasil training punya tempat yang rapi, dan percobaan dapat direproduksi untuk laporan.",
        read="- **Kartu angka** menampilkan ringkasan pengaturan yang akan dipakai langkah-langkah berikutnya.\n"
             "- **Konfigurasi lengkap (JSON)** memuat semua parameter, termasuk `warmup_jam` dan `horizon_interval` (selalu 144 = 24 jam ÷ 10 menit).\n"
             "- Indikator progres di bagian atas halaman otomatis bergerak setiap kali sebuah langkah selesai.",
        gloss="| Istilah | Artinya dengan bahasa sederhana |\n|---|---|\n"
              "| **Horizon 24 jam** | Seberapa jauh ke depan model menebak: 24 jam, dibagi 144 kotak waktu @10 menit |\n"
              "| **Kelas ke-145** | Jawaban \"tidak ada onset dalam 24 jam\" |\n"
              "| **Riwayat (6/12/24 jam)** | Berapa lama data masa lalu yang boleh \"diintip\" model sebelum menebak |\n"
              "| **Seed** | Angka awal pengacak. Mengulang dengan seed berbeda memastikan hasil bukan kebetulan |\n"
              "| **Epoch** | Satu putaran penuh model membaca seluruh data latih |\n"
              "| **Stride** | Jarak antar titik prediksi. 6 × 10 menit = satu prediksi tiap jam |\n"
              "| **Warm-up** | Jam awal data yang tidak dipakai sebagai titik prediksi agar riwayat selalu tersedia penuh |",
        dyn=dyn01 if "out" in S else None,
        caution="Mode demo hanya membuktikan kode berjalan. Jangan melaporkan angkanya sebagai hasil penelitian.")
    hd.render()

# ============================ 02 MEMBACA DATA =================================
with tabs[1]:
    hd = StepHead(2, "Membaca data", "Memuat file CSV alarm ke memori tanpa mengubah isinya. Gunakan file asli; mode demo hanya untuk uji kode.")
    up, path = None, None
    if DATA_SOURCE == "upload":
        up = st.file_uploader("File CSV alarm (industrial_dataset_alarm_10m_agg.csv)", type=["csv"])
    elif DATA_SOURCE == "local":
        path = st.text_input("Path CSV", "industrial_dataset_alarm_10m_agg.csv")
    else:
        callout("tip", "Mode demo aktif", "Data sintetis 7.000 baris akan dibuat otomatis. Pilih *Upload CSV* di sidebar untuk memakai data asli.")
    if st.button("▶  Jalankan Langkah 02", key="run02", type="primary"):
        if need("out"):
            reset_from("raw")
            try:
                if DATA_SOURCE == "demo":
                    rng = np.random.default_rng(42)
                    N = 7000
                    raw = pd.DataFrame(rng.poisson(.04, (N, 123)), columns=[f"AL_{i}" for i in range(1, 124)])
                    raw[["AL_53", "AL_54"]] = 0
                    raw.loc[np.arange(350, N - 150, 350), "AL_53"] = 1
                    raw["_serial"] = "DEMO"
                    raw["_time"] = pd.date_range("2022-01-01", periods=N, freq="10min", tz="UTC")
                elif DATA_SOURCE == "upload":
                    if up is None:
                        raise ValueError("Upload file CSV terlebih dahulu.")
                    raw = pd.read_csv(up)
                else:
                    raw = pd.read_csv(path)
                S["raw"] = raw
                S["csv_name"] = {"demo": "demo", "upload": getattr(up, "name", ""), "local": path}[DATA_SOURCE]
            except Exception as e:
                st.error(f"Gagal membaca data: {e}")
    if "raw" in S:
        raw = S["raw"]
        section("Hasil langkah 02", "📥")
        tt = pd.to_datetime(raw["_time"], utc=True, errors="coerce") if "_time" in raw.columns else None
        kpis([("Baris data", f"{len(raw):,}", "satu baris = 10 menit", "#4F46E5"),
              ("Kolom", raw.shape[1], "harus ada 125 kolom wajib", "#06B6D4"),
              ("Jumlah mesin", raw["_serial"].nunique() if "_serial" in raw.columns else "?", "nilai unik _serial", "#8B5CF6"),
              ("Rentang waktu", f"{(tt.max() - tt.min()).days} hari" if tt is not None and tt.notna().any() else "?", "dari data mentah", "#F59E0B")])
        st.dataframe(raw.head(20), width="stretch")
    elif "out" not in S:
        empty_state("Mulai dari Langkah 01", "Buat folder hasil dulu agar file keluaran punya tempat.", "📁")

    def dyn02():
        raw = S["raw"]
        missing = [c for c in COLS if c not in raw.columns]
        v = []
        n_mach = raw["_serial"].nunique() if "_serial" in raw.columns else None
        tt = pd.to_datetime(raw["_time"], utc=True, errors="coerce") if "_time" in raw.columns else None
        v.append(("info", f"Data berisi **{len(raw):,} baris** dari **{n_mach} mesin**. Karena satu baris mewakili 10 menit, "
                          f"{len(raw):,} baris setara ±{len(raw) / 144:.0f} hari-mesin pengamatan."))
        if tt is not None and tt.notna().any():
            v.append(("info", f"Rentang waktu **{tt.min():%Y-%m-%d}** s.d. **{tt.max():%Y-%m-%d}** (UTC), sekitar {(tt.max() - tt.min()).days} hari kalender."))
        if missing:
            v.append(("bad", f"**{len(missing)} kolom wajib tidak ditemukan** (contoh: {', '.join(missing[:4])}). Langkah 03 akan menolak data ini. "
                             f"Periksa apakah file yang diunggah benar."))
        else:
            v.append(("ok", "**Semua kolom wajib lengkap**: `_serial`, `_time`, 121 kolom fitur alarm, dan 2 kolom target (`AL_53`, `AL_54`)."))
            share = float((raw[TARGETS].apply(pd.to_numeric, errors="coerce").fillna(0) > 0).any(axis=1).mean() * 100)
            lvl = "warn" if share < 5 else "ok"
            v.append((lvl, f"Alarm target (AL_53 atau AL_54) aktif pada **{share:.2f}%** baris. "
                           + ("Angkanya kecil: kejadian yang diprediksi **langka**, sehingga data tidak seimbang dan model sulit belajar." if share < 5
                              else "Proporsinya cukup besar sehingga model punya banyak contoh untuk dipelajari.")))
        verdicts(v)
        conclusion("Data berhasil dimuat" + (" dan strukturnya lengkap. Lanjut ke Langkah 03 untuk pemeriksaan kualitas." if not missing
                                              else ", tetapi strukturnya belum sesuai. Perbaiki file sebelum melanjutkan."))

    explain(
        goal="Memasukkan data mentah ke aplikasi **apa adanya**. Belum ada perubahan nilai; langkah ini hanya memastikan file benar, terbaca, dan strukturnya sesuai.",
        read="- **Baris data**: tiap baris = rekap alarm satu mesin selama 10 menit.\n"
             "- **Kolom**: seharusnya 125 kolom wajib (mesin, waktu, 121 fitur, 2 target) ditambah kolom lain jika ada.\n"
             "- **Jumlah mesin**: tiap mesin dimodelkan terpisah di langkah-langkah berikutnya.\n"
             "- **Tabel 20 baris pertama**: periksa sekilas; kebanyakan angka alarm bernilai 0 (itu normal).",
        gloss="| Kolom | Isi |\n|---|---|\n| `_serial` | Identitas mesin |\n| `_time` | Waktu awal interval 10 menit (UTC) |\n"
              "| `AL_1 … AL_123` | Jumlah kemunculan tiap jenis alarm pada interval itu |\n"
              "| `AL_53`, `AL_54` | **Target**: alarm yang ingin diprediksi kapan mulai menyala |\n"
              "| 121 kolom lain | **Fitur**: dipakai model sebagai petunjuk |",
        dyn=dyn02 if "raw" in S else None,
        caution="Persentase alarm target yang kecil bukan kesalahan data; justru itulah tantangan penelitian ini (kejadian langka).")
    hd.render()

# ============================ 03 PEMBERSIHAN ==================================
with tabs[2]:
    hd = StepHead(3, "Pembersihan data", "Menolak nilai kosong, negatif, waktu tidak valid, dan duplikat konflik. Data hilang tidak diisi nol; duplikat identik dibuang.")
    if st.button("▶  Jalankan Langkah 03", key="run03", type="primary"):
        if need("raw"):
            reset_from("df")
            try:
                raw = S["raw"]
                missing = [c for c in COLS if c not in raw.columns]
                if missing:
                    raise ValueError(f"Kolom tidak ditemukan: {missing[:8]}{'...' if len(missing) > 8 else ''}")
                df = raw[COLS].copy()
                before = len(df)
                df["_time"] = pd.to_datetime(df["_time"], utc=True, errors="coerce")
                df[FEATURES + TARGETS] = df[FEATURES + TARGETS].apply(pd.to_numeric, errors="coerce")
                invalid = (df[COLS].isna().any(axis=1) | (~np.isfinite(df[FEATURES + TARGETS])).any(axis=1)
                           | (df[FEATURES + TARGETS] < 0).any(axis=1))
                if invalid.any():
                    raise ValueError(f"{invalid.sum()} baris tidak valid; periksa CSV sebelum lanjut")
                df = df.drop_duplicates().sort_values(["_serial", "_time"]).reset_index(drop=True)
                if df.duplicated(["_serial", "_time"]).any():
                    raise ValueError("Duplikat timestamp konflik")
                S["df"] = df
                S["cleaning"] = pd.DataFrame([{"raw": before, "clean": len(df), "duplicates_removed": before - len(df)}])
                save_df(S["cleaning"], "01_cleaning", S["out"])
            except Exception as e:
                st.error(str(e))
    if "df" in S:
        section("Hasil langkah 03", "🧹")
        c = S["cleaning"].iloc[0]
        kpis([("Baris mentah", f"{int(c.raw):,}", "sebelum dibersihkan", "#4F46E5"),
              ("Baris bersih", f"{int(c.clean):,}", "siap dianalisis", "#10B981"),
              ("Duplikat dibuang", f"{int(c.duplicates_removed):,}", f"{c.duplicates_removed / c.raw * 100:.2f}% dari data", "#F59E0B"),
              ("Kolom dipakai", len(COLS), "2 identitas + 121 fitur + 2 target", "#06B6D4")])
        st.dataframe(S["df"].head(12), width="stretch")
    elif "raw" not in S:
        empty_state("Menunggu data", "Jalankan Langkah 02 terlebih dahulu.", "📥")

    def dyn03():
        c = S["cleaning"].iloc[0]
        rem = int(c.duplicates_removed)
        pct = rem / c.raw * 100
        v = [("ok", "**Tidak ada nilai kosong, negatif, atau waktu rusak.** Jika ada, langkah ini akan berhenti dan menyebutkan jumlah baris bermasalah, "
                    "karena data semacam itu tidak boleh ditebak-tebak."),
             ("ok", "**Tidak ada duplikat konflik** (baris dengan mesin dan waktu sama tetapi isi berbeda)."),
             ("ok" if pct < 1 else ("warn" if pct < 5 else "bad"),
              f"**{rem:,} baris duplikat identik dibuang** ({pct:.2f}% dari {int(c.raw):,} baris). "
              + ("Tidak ada yang perlu dibuang." if rem == 0 else "Duplikat identik aman dibuang karena tidak menambah informasi baru."
                 + (" Persentasenya cukup besar; sebaiknya periksa proses ekspor data sumber." if pct >= 5 else "")))]
        verdicts(v)
        conclusion(f"Data bersih dan siap dipakai: **{int(c.clean):,} baris** terurut per mesin dan waktu. "
                   "Tidak ada nilai yang diubah, hanya dipastikan semuanya valid.")

    explain(
        goal="Memastikan data **layak dipercaya** sebelum dipakai melatih model. Prinsipnya: lebih baik berhenti dan memperbaiki sumber data daripada diam-diam menebak nilai yang hilang.",
        read="- **Baris mentah → bersih**: selisihnya hanya duplikat identik.\n"
             "- **Duplikat dibuang**: persen kecil (<1%) adalah hal biasa pada data hasil ekspor.\n"
             "- **Tabel 12 baris**: perhatikan data sudah terurut per mesin lalu waktu, dan kolom `_time` bertanda UTC.",
        gloss="| Aturan | Alasan |\n|---|---|\n"
              "| Nilai kosong / bukan angka → **ditolak** | Mengisi dengan 0 berarti mengklaim \"tidak ada alarm\" padahal sebenarnya \"tidak diketahui\" |\n"
              "| Nilai negatif → **ditolak** | Jumlah alarm tidak mungkin negatif |\n"
              "| Waktu tidak terbaca → **ditolak** | Urutan waktu adalah inti data deret waktu |\n"
              "| Duplikat identik → **dibuang** | Tidak menambah informasi, hanya membuat satu kejadian dihitung dua kali |\n"
              "| Duplikat konflik → **ditolak** | Dua isi berbeda untuk waktu yang sama; tidak bisa diputuskan mana yang benar |",
        dyn=dyn03 if "df" in S else None,
        caution="Jika langkah ini menampilkan error, perbaiki file CSV sumbernya. Jangan melonggarkan aturan hanya agar proses bisa lanjut.")
    hd.render()

# ============================ 04 AUDIT ========================================
with tabs[3]:
    hd = StepHead(4, "Audit per mesin", "Menghitung profil tiap mesin: jumlah episode onset, celah waktu, dan kerapatan data. Hanya deskriptif, bukan dasar memilih data test.")
    if st.button("▶  Jalankan Langkah 04", key="run04", type="primary"):
        if need("df"):
            reset_from("machines")
            machines, audit = build_machines(S["df"])
            S["machines"], S["audit"] = machines, audit
            save_df(audit, "02_machine_audit", S["out"])
            fig, ax = plt.subplots()
            ax.bar(audit.machine.astype(str), audit.onsets, color=C_LSTM, width=.6)
            ax.set_ylabel("Episode onset")
            ax.set_title("Jumlah episode onset per mesin")
            S["audit_fig"] = finish_fig(fig, "02_onsets", S["out"])
    if "machines" in S:
        section("Hasil langkah 04", "🔎")
        a = S["audit"]
        kpis([("Mesin", len(a), "jumlah _serial", "#4F46E5"),
              ("Episode onset", int(a.onsets.sum()), f"rata-rata {a.onsets.mean():.1f}/mesin", "#F97316"),
              ("Celah waktu", int(a.gaps.sum()), "data terputus", "#F59E0B"),
              ("Nilai nol", f"{a.zero_fraction.mean() * 100:.1f}%", "rata-rata kolom fitur", "#06B6D4")])
        c1, c2 = st.columns([1.2, 1])
        with c1:
            show_df(a.assign(zero_fraction=a.zero_fraction.round(3)))
        with c2:
            st.image(S["audit_fig"], width="stretch")
    elif "df" not in S:
        empty_state("Menunggu data bersih", "Jalankan Langkah 03 terlebih dahulu.", "🧹")

    def dyn04():
        a = S["audit"]
        v = [("info", f"Terdapat **{len(a)} mesin** dengan total **{int(a.onsets.sum())} episode onset** "
                      f"(terendah {int(a.onsets.min())}, tertinggi {int(a.onsets.max())}).")]
        few = a[a.onsets < 5].machine.tolist()
        zero = a[a.onsets == 0].machine.tolist()
        if zero:
            v.append(("bad", f"Mesin **{', '.join(map(str, zero))}** tidak punya satu pun onset, jadi tidak ada yang bisa dipelajari; hampir pasti gagal di Langkah 05."))
        if few:
            v.append(("warn", f"Mesin **{', '.join(map(str, few))}** hanya punya **< 5 onset**. Setelah dibagi ke train/validasi/test, jatahnya tinggal 1-2 kejadian; "
                              f"hasil evaluasinya akan sangat rapuh."))
        if not few:
            v.append(("ok", "Setiap mesin memiliki setidaknya 5 episode onset: bahan belajar dan uji lumayan."))
        zf = a.zero_fraction.mean() * 100
        v.append(("info", f"Rata-rata **{zf:.1f}%** nilai fitur adalah nol: data alarm **jarang (sparse)**. Hampir semua interval 10 menit tenang; itu wajar untuk mesin industri."))
        g = int(a.gaps.sum())
        v.append(("ok" if g == 0 else "info", "Tidak ada celah waktu, data kontinu." if g == 0 else
                  f"Ada **{g} celah waktu**. Window yang melintasi celah dibuang di Langkah 05 agar model tidak belajar dari data tersambung palsu."))
        verdicts(v)
        conclusion("Audit memberi gambaran awal: semakin banyak episode onset per mesin, semakin kuat hasil akhirnya. "
                   "Keputusan layak/tidaknya mesin diambil di Langkah 05 menggunakan aturan yang jelas, bukan feeling.")

    explain(
        goal="Mengenali karakter data tiap mesin **sebelum** membuat sampel: seberapa sering kejadian, apakah ada data terputus, dan seberapa jarang alarm menyala.",
        read="- **Tabel audit**: satu baris per mesin. `rows` = jumlah baris, `gaps` = jumlah putus waktu, `onsets` = jumlah episode onset, `zero_fraction` = porsi nilai nol.\n"
             "- **Grafik batang**: tinggi batang = jumlah episode onset. Batang yang sangat pendek adalah peringatan dini.\n"
             "- Kartu **Celah waktu** dan **Nilai nol** merangkum kualitas keseluruhan.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **Episode onset** | Awal sebuah rangkaian waktu saat AL_53 atau AL_54 menyala (nilai > 0). Satu episode dihitung sekali walau menyala berjam-jam |\n"
              "| **Celah (gap)** | Selisih waktu antar baris yang bukan 10 menit. Baris tepat sesudah celah tidak dihitung sebagai onset karena kita tak tahu kondisi sebelumnya |\n"
              "| **zero_fraction** | Proporsi nilai fitur yang nol. Mendekati 1 = data sangat jarang |\n"
              "| **Sparse** | Mayoritas nilai nol; informasi tersebar di sedikit titik |",
        dyn=dyn04 if "machines" in S else None,
        caution="Audit tidak dipakai memilih data test. Memilih mesin berdasarkan performa di test akan menggelembungkan hasil secara tidak jujur.")
    hd.render()

# ============================ 05 WINDOW & KELAYAKAN ===========================
with tabs[4]:
    hd = StepHead(5, "Sliding window & kelayakan", "Membagi data 60/20/20 secara kronologis, membuat sampel (window) berlabel waktu onset, lalu memeriksa apakah tiap mesin cukup data untuk dilatih.")
    if st.button("▶  Jalankan Langkah 05", key="run05", type="primary"):
        if need("machines"):
            reset_from("plans")
            plans, eligibility = {}, []
            for mid, (g, gap, active, onset) in S["machines"].items():
                m = manifest(g, gap, active, onset)
                plans[mid] = m
                r, reasons = {"machine": mid}, []
                for s in ["train", "val", "test"]:
                    z = m[m.split == s]
                    ne = z.loc[z.event >= 0, "event"].nunique()
                    neg = int((z.event < 0).sum())
                    r.update({s + "_windows": len(z), s + "_episodes": ne, s + "_negative": neg})
                    if s != "test" and (len(z) < MIN_WINDOWS or ne < (MIN_EVENTS if s == "train" else 1) or neg == 0):
                        reasons.append(s + " tidak cukup")
                r["eligible"] = not reasons
                r["reason"] = "; ".join(reasons) or "lolos"
                eligibility.append(r)
                save_df(m, "03_manifest", S["out"] / mid)
            S["plans"], S["eligibility"] = plans, pd.DataFrame(eligibility)
            save_df(S["eligibility"], "03_eligibility", S["out"])
    if "plans" in S:
        section("Hasil langkah 05", "🪟")
        el = S["eligibility"]
        n_ok = int(el.eligible.sum())
        tw = int(el[["train_windows", "val_windows", "test_windows"]].sum().sum())
        kpis([("Mesin layak", f"{n_ok}/{len(el)}", "lolos syarat data", "#10B981" if n_ok else "#EF4444"),
              ("Total window", f"{tw:,}", "train + validasi + test", "#4F46E5"),
              ("Episode (test)", int(el.test_episodes.sum()), "dasar evaluasi akhir", "#F97316")])
        show_df(el)
        with st.expander("Lihat manifest window per mesin"):
            mid = st.selectbox("Mesin", list(S["plans"]), key="mf_machine")
            st.dataframe(S["plans"][mid].head(200), width="stretch")
            st.caption("`origin` = baris titik prediksi, `event` = baris onset berikutnya (-1 bila tidak ada), `label` = 0-143 interval ke onset atau 144 bila tidak ada.")
    elif "machines" not in S:
        empty_state("Menunggu hasil audit", "Jalankan Langkah 04 terlebih dahulu.", "🔎")

    def dyn05():
        el = S["eligibility"]
        v = []
        for r in el.itertuples():
            if r.eligible:
                v.append(("ok", f"**{r.machine} layak.** Train: {r.train_windows} window ({r.train_windows - r.train_negative} berlabel kejadian, dari **{r.train_episodes} episode** unik). "
                                f"Validasi: {r.val_windows} window / {r.val_episodes} episode. Test: {r.test_windows} window / **{r.test_episodes} episode**."))
            else:
                v.append(("bad", f"**{r.machine} tidak layak** ({r.reason}). Train {r.train_windows} window / {r.train_episodes} episode; "
                                 f"validasi {r.val_windows} window / {r.val_episodes} episode. Mesin ini tidak diikutkan training."))
        ok = el[el.eligible]
        if len(ok):
            pos_share = (ok.train_windows.sum() - ok.train_negative.sum()) / max(ok.train_windows.sum(), 1) * 100
            v.append(("warn" if pos_share < 30 else "info",
                      f"Hanya **{pos_share:.1f}%** window latih yang berlabel kejadian (0-143); sisanya berlabel 144 (tidak ada onset). "
                      f"Ini **ketidakseimbangan kelas**: model cenderung memilih jawaban \"aman\" kecuali dilatih dan di-threshold dengan hati-hati."))
            if (ok.test_episodes < 3).any():
                v.append(("warn", "Ada mesin dengan **kurang dari 3 episode di data test**. Satu episode meleset saja mengubah event recall sangat besar; "
                                  "hindari menarik kesimpulan kuat dari mesin tersebut."))
        v.append(("info", "Window bertetangga saling tumpang tindih (digeser 1 jam, horizon 24 jam), jadi **jumlah episode unik lebih menentukan kekuatan bukti daripada jumlah window**."))
        verdicts(v)
        conclusion(f"**{len(ok)} dari {len(el)} mesin** memenuhi syarat dan akan dilatih." if len(ok)
                   else "**Tidak ada mesin yang memenuhi syarat.** Jangan memaksakan training; periksa tabel kelayakan atau turunkan syarat di sidebar secara sadar dan jelaskan di laporan.")

    explain(
        goal="Mengubah deret waktu panjang menjadi **sampel latihan**: tiap sampel adalah potongan riwayat (input) dengan jawaban \"berapa lama lagi onset terjadi\" (label). "
             "Sekaligus mengecek apakah tiap mesin punya cukup contoh kejadian untuk dilatih secara bermakna.",
        read="- **Tabel kelayakan**: kolom `*_windows` = jumlah sampel, `*_episodes` = jumlah episode onset unik, `*_negative` = sampel tanpa onset. Kolom `eligible` + `reason` menjelaskan lolos atau tidak.\n"
             "- **Manifest**: daftar semua sampel. Perhatikan `label` (0-143 atau 144).\n"
             "- Pembagian **60% awal = latih, 20% tengah = validasi, 20% akhir = uji**, berurutan waktu. Model tidak pernah melihat \"masa depan\" saat belajar.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **Window / sampel** | Satu potong riwayat + jawabannya |\n"
              "| **Origin** | Titik saat prediksi dibuat; riwayat di belakangnya, horizon 24 jam di depannya |\n"
              "| **Label 0-143** | Onset terjadi pada interval ke-1 sampai ke-144 (10 menit hingga 24 jam) ke depan |\n"
              "| **Label 144** | Tidak ada onset dalam 24 jam |\n"
              "| **Window dibuang bila** | Ada celah waktu, atau target sudah menyala di dalam riwayat (kejadian sudah berlangsung, tidak adil ditebak) |\n"
              "| **Syarat layak** | Window cukup, episode unik cukup di train dan validasi, serta ada contoh \"tanpa onset\". **Data test tidak ikut menentukan** |",
        dyn=dyn05 if "plans" in S else None,
        caution="Mesin yang tidak layak sengaja tidak dilatih. Memaksa model belajar dari 1-2 kejadian hanya menghasilkan angka yang tampak bagus secara kebetulan.")
    hd.render()

# ============================ 06 NORMALISASI ==================================
with tabs[5]:
    hd = StepHead(6, "Normalisasi & input", "Mengubah skala fitur dengan log1p lalu MinMax (parameter hanya dari data latih) agar LSTM belajar stabil.")
    if st.button("▶  Jalankan Langkah 06", key="run06", type="primary"):
        if need("plans"):
            reset_from("scaled")
            scaled = {}
            for mid in eligible_machines():
                x, lo, hi = scale(S["machines"][mid][0])
                scaled[mid] = (x, lo, hi)
                save_df(pd.DataFrame({"feature": FEATURES, "min": lo, "max": hi}), "04_scaler", S["out"] / mid)
                save_df(pd.DataFrame(x[:5], columns=FEATURES), "04_normalized_sample", S["out"] / mid)
            S["scaled"] = scaled
    if "scaled" in S:
        section("Hasil langkah 06", "⚖️")
        if not S["scaled"]:
            st.error("Tidak ada mesin layak.")
        else:
            kpis([("Mesin dinormalisasi", len(S["scaled"]), "yang layak saja", "#4F46E5"),
                  ("Fitur per baris", len(FEATURES), "kolom input model", "#06B6D4"),
                  ("Rentang nilai", "0 → 1", "setelah log1p + MinMax", "#10B981")])
        for mid, (x, lo, hi) in S["scaled"].items():
            with st.expander(f"Mesin {mid}", expanded=len(S["scaled"]) == 1):
                c1, c2 = st.columns(2)
                c1.markdown("**Parameter scaler** (dari 60% data awal)")
                c1.dataframe(pd.DataFrame({"feature": FEATURES, "min": lo, "max": hi}), width="stretch", height=240)
                c2.markdown("**Contoh data ternormalisasi** (5 baris pertama)")
                c2.dataframe(pd.DataFrame(x[:5], columns=FEATURES), width="stretch", height=240)
    elif "plans" not in S:
        empty_state("Menunggu kelayakan mesin", "Jalankan Langkah 05 terlebih dahulu.", "🪟")

    def dyn06():
        if not S["scaled"]:
            verdicts([("bad", "Tidak ada mesin layak sehingga tidak ada yang dinormalisasi.")])
            return
        v = []
        for mid, (x, lo, hi) in S["scaled"].items():
            const = int((hi <= lo).sum())
            over = float((x > 1).mean() * 100)
            top = int(np.argmax(hi))
            v.append(("info", f"**{mid}**: {len(x):,} baris × {x.shape[1]} fitur. Fitur paling aktif di data latih adalah **{FEATURES[top]}** "
                              f"(maksimum ≈ {np.expm1(hi[top]):.0f} kali per 10 menit) yang dipetakan menjadi 1,0; fitur yang sepi tetap mendekati 0."))
            v.append(("ok" if const < len(FEATURES) * .5 else "warn",
                      f"**{const} dari {len(FEATURES)}** fitur bernilai konstan di data latih (tidak pernah berubah) sehingga setelah normalisasi selalu 0. "
                      + ("Wajar untuk data alarm jarang." if const < len(FEATURES) * .5 else "Banyak fitur tidak informatif; model praktis bergantung pada sedikit fitur.")))
            v.append(("info" if over < 1 else "warn",
                      f"**{over:.3f}%** nilai di seluruh data melebihi 1: alarm lebih besar dari semua yang pernah terlihat saat latihan. "
                      f"Sengaja tidak dipotong agar kejadian ekstrem tetap tampak ekstrem."))
        verdicts(v)
        conclusion("Skala fitur sudah seragam (0 sampai 1) tanpa membocorkan informasi dari data validasi/test, karena parameter diambil hanya dari 60% data paling awal.")

    explain(
        goal="Fitur alarm berbeda skala: ada alarm yang muncul 0-1 kali dan ada yang bisa ratusan kali. Tanpa penyamaan skala, LSTM didominasi fitur bernilai besar. "
             "Langkah ini menyamakan skala dengan dua tahap, **log1p** dan **MinMax**.",
        read="- **Parameter scaler**: `min` dan `max` tiap fitur dari data latih (setelah log1p). Fitur dengan `min = max` konstan.\n"
             "- **Contoh data ternormalisasi**: kebanyakan nilai dekat 0 karena alarm jarang; angka mendekati 1 adalah lonjakan alarm.\n"
             "- Contoh hitungan: alarm = 3 → `log(1+3) = 1,39` → dibagi rentang (max - min) fitur itu → jadi angka antara 0 dan 1.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **log1p** | `log(1 + x)`. Meredam lonjakan: 100 alarm tidak lagi \"100 kali lebih besar\" dari 1 alarm |\n"
              "| **MinMax** | Menggeser dan menskalakan agar nilai terkecil → 0 dan terbesar → 1 |\n"
              "| **Kebocoran data (leakage)** | Memakai informasi data uji saat menyiapkan data latih. Dihindari dengan menghitung min/max hanya dari 60% data awal |\n"
              "| **Fitur konstan** | Selalu bernilai sama di data latih; tidak membantu membedakan kondisi |",
        dyn=dyn06 if "scaled" in S else None,
        caution="Nilai > 1 pada data validasi/test bukan kesalahan. Itu sinyal bahwa kondisi baru lebih ekstrem dari masa latih.")
    hd.render()

# ============================ 07 MODEL ========================================
with tabs[6]:
    hd = StepHead(7, "Arsitektur model", "Kedua model menghasilkan probabilitas 145 kelas (144 interval + tidak terjadi). LSTM memakai langkah terakhir; Attention-LSTM memakai rata-rata berbobot.")
    if st.button("▶  Jalankan Langkah 07", key="run07", type="primary"):
        S["model_shown"] = True
    if S.get("model_shown"):
        section("Hasil langkah 07", "🧠")
        n1 = sum(p.numel() for p in Predictor(False).parameters())
        n2 = sum(p.numel() for p in Predictor(True).parameters())
        kpis([("Parameter LSTM", f"{n1:,}", "bobot yang dilatih", C_LSTM), ("Parameter Attention-LSTM", f"{n2:,}", f"+{n2 - n1:,} untuk attention", C_ATT),
              ("Keluaran", "145", "144 interval + tidak terjadi", "#10B981")])
        st.markdown(f"##### {mlabel('LSTM')}")
        st.markdown(arch_html(False), unsafe_allow_html=True)
        st.markdown(f"##### {mlabel('Attention-LSTM')}")
        st.markdown(arch_html(True), unsafe_allow_html=True)
        with st.expander("Lihat struktur lapisan PyTorch"):
            d1, d2 = st.columns(2)
            d1.code(str(Predictor(False)))
            d2.code(str(Predictor(True)))

    def dyn07():
        n1 = sum(p.numel() for p in Predictor(False).parameters())
        n2 = sum(p.numel() for p in Predictor(True).parameters())
        verdicts([("info", f"**LSTM** memiliki **{n1:,}** parameter, **Attention-LSTM** **{n2:,}** (selisih {n2 - n1:,}). "
                           f"Selisihnya hanya {(n2 - n1) / n1 * 100:.1f}%, jadi kapasitas keduanya hampir sama dan perbandingan relatif adil."),
                  ("ok", "Hanya **satu hal** yang berbeda antar model: cara merangkum riwayat. Bila hasil keduanya berbeda, penyebabnya adalah mekanisme attention, bukan model yang lebih besar."),
                  ("info", "Input berukuran **36 × 121** (6 jam), **72 × 121** (12 jam), atau **144 × 121** (24 jam). Keluaran selalu 145 probabilitas yang jumlahnya 1.")])
        conclusion("Dua model siap dilatih di Langkah 08. Langkah ini hanya menampilkan rancangan, belum ada proses belajar.")

    explain(
        goal="Memperkenalkan dua model yang akan dibandingkan. Keduanya membaca riwayat alarm lalu menjawab: *\"Pada kotak waktu ke berapa onset pertama paling mungkin terjadi, atau tidak terjadi sama sekali?\"*",
        read="- **Diagram alur** dibaca dari kiri ke kanan: Input → LSTM → Ringkasan → Lapisan keluaran → Probabilitas.\n"
             "- Bedanya hanya di kotak **Ringkasan**: model biru mengambil keadaan langkah terakhir; model oranye mengamati semua langkah riwayat dan memberi bobot (attention).\n"
             "- **Risiko** = jumlah probabilitas 144 kotak waktu pertama. **Prediksi waktu** = rata-rata waktu dari distribusi probabilitas tersebut.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **LSTM** | Jaringan saraf yang membaca data berurutan sambil \"mengingat\" konteks sebelumnya |\n"
              "| **Hidden state** | Ingatan internal LSTM pada tiap langkah waktu |\n"
              "| **Attention** | Bobot kepentingan tiap langkah riwayat (jumlahnya 1). Bobot besar = bagian riwayat yang dianggap menentukan |\n"
              "| **Softmax** | Mengubah 145 angka menjadi probabilitas yang jumlahnya 100% |\n"
              "| **Dropout 0,2** | Mematikan 20% unit secara acak saat latihan agar tidak menghafal |\n"
              "| **Parameter** | Angka yang disetel selama training; makin banyak makin besar kapasitas model |",
        dyn=dyn07 if S.get("model_shown") else None)
    hd.render()

# ============================ 08 TRAINING =====================================
just_ran8 = False
with tabs[7]:
    hd = StepHead(8, "Training & validasi", "Melatih SEMUA kombinasi mesin × riwayat × seed × model sekaligus. Hasil tiap run tampil satu per satu begitu selesai.")
    if "scaled" in S and S["scaled"]:
        combos = [(mid, h, sd, nm) for mid in S["scaled"] for h in WINDOWS for sd in SEEDS for nm in MODELS]
        callout("info", f"Sekali klik melatih {len(combos)} model",
                f"{len(S['scaled'])} mesin × {len(WINDOWS)} riwayat ({', '.join(map(str, WINDOWS))} jam) × {len(SEEDS)} seed × 2 model, "
                f"maksimal {int(EPOCHS)} epoch per run. Proses bisa lama; jangan tutup halaman sampai selesai.")
        if st.button(f"▶  Jalankan Langkah 08 (latih {len(combos)} model)", key="run08", type="primary"):
            reset_from("train_runs")
            runs = []
            S["train_runs"] = runs
            bar = st.progress(0.0)
            status = st.empty()
            epoch_info = st.empty()
            section("Ringkasan (diperbarui tiap run selesai)", "📊")
            kpi_ph = st.empty()
            sum_ph = st.empty()
            section("Hasil tiap run", "🧪")
            det = st.container()
            for n, (mid, h, sd, nm) in enumerate(combos, 1):
                status.markdown(f"**[{n}/{len(combos)}]** Melatih {mlabel(nm)} · mesin `{mid}` · riwayat {h} jam · seed {sd}")

                def cb(ep, tot, tl, vl):
                    epoch_info.caption(f"Epoch {ep}/{tot}  ·  train loss {tl:.4f}  ·  val loss {vl:.4f}")

                folder = S["out"] / mid / f"window_{h}h" / f"{nm}_seed{sd}"
                res = train_model(S["scaled"][mid][0], S["plans"][mid], h * 6, nm == "Attention-LSTM", sd, folder, int(EPOCHS), cb)
                run = make_train_run(res, mid, h, sd, nm, folder)
                runs.append(run)
                train_kpis(runs, kpi_ph)
                with sum_ph.container():
                    show_df(runs_summary(runs))
                with det:
                    render_train_run(run)
                bar.progress(n / len(combos))
            status.success(f"Selesai: {len(combos)} model telah dilatih.")
            epoch_info.empty()
            just_ran8 = True
    else:
        empty_state("Menunggu data ternormalisasi", "Jalankan Langkah 01-06 terlebih dahulu (harus ada mesin yang layak).", "⚖️")

    if "train_runs" in S and S["train_runs"] and not just_ran8:
        section("Hasil langkah 08", "🏋️")
        train_kpis(S["train_runs"])
        show_df(runs_summary(S["train_runs"]))
        section("Hasil tiap run", "🧪")
        for r in S["train_runs"]:
            render_train_run(r)

    def dyn08():
        runs = S["train_runs"]
        n = len(runs)
        sm = runs_summary(runs)
        early = sum(r["epochs_run"] < int(EPOCHS) for r in runs)
        unconv = sum(r["epochs_run"] >= int(EPOCHS) and r["best_epoch"] == r["epochs_run"] for r in runs)
        over = sum((r["best_val_loss"] - r["train_loss_at_best"]) > 0.3 for r in runs)
        zero = [r for r in runs if r["val_f1"] == 0]
        v = [("ok" if early else "info", f"**{early} dari {n}** run berhenti lebih awal oleh early stopping (artinya sudah mencapai titik terbaiknya)."),
             ("ok" if not unconv else "warn", "Semua run sudah cukup lama dilatih." if not unconv else
              f"**{unconv} run** masih membaik di epoch terakhir; belum tentu optimal. Naikkan *Epoch maksimum* bila waktu memungkinkan."),
             ("ok" if over == 0 else "warn", "Tidak ada indikasi overfitting berat." if over == 0 else
              f"**{over} run** menunjukkan overfitting: val loss jauh di atas train loss. Model menghafal data latih."),
             ("ok" if not zero else ("warn" if len(zero) < n / 2 else "bad"),
              "Setiap run mampu mendeteksi window pra-onset pada validasi." if not zero else
              f"**{len(zero)} dari {n} run** punya F1 validasi = 0 (tidak mendeteksi apa pun), contoh: {mlabel(zero[0]['model'])} · {zero[0]['machine']} · {zero[0]['hours']} jam · seed {zero[0]['seed']}. "
              f"Biasanya karena kejadian terlalu langka di data validasi.")]
        verdicts(v)
        pm = sm.groupby("model")[["val_loss_terbaik", "val_precision", "val_recall", "val_F1"]].mean().round(3).reset_index()
        st.markdown("**Rata-rata per model (data validasi)**")
        show_df(pm)
        if len(pm) == 2:
            b = pm.loc[pm.val_F1.idxmax(), "model"]
            diff = abs(pm.val_F1.iloc[0] - pm.val_F1.iloc[1])
            v2 = (f"Pada **data validasi**, {mlabel(b)} sedikit lebih unggul (selisih F1 rata-rata {diff:.3f}). " if diff > .02
                  else "Pada data validasi kedua model hampir sama baiknya. ")
            conclusion(v2 + "Ini baru nilai validasi, dipakai untuk menyetel threshold. Penilaian sebenarnya ada di Langkah 09 memakai data test.")
        else:
            conclusion("Training selesai. Penilaian sebenarnya ada di Langkah 09 memakai data test.")

    explain(
        goal="Setiap model **belajar** dari data latih; data validasi dipakai untuk memilih versi terbaik (kapan berhenti) dan menyetel **threshold risiko** "
             "(batas risiko untuk membunyikan alert). Data test sama sekali tidak dilihat di sini.",
        read="- **Kartu angka atas**: ringkasan seluruh run. Perhatikan *F1 validasi = 0*: semakin besar, semakin banyak run tanpa deteksi.\n"
             "- **Tabel ringkasan**: satu baris per run; kolom `val_F1` dibuat sebagai bilah 0-1.\n"
             "- **Kartu tiap run** (klik untuk membuka): kurva loss (biru = latih, oranye = validasi), 10 threshold terbaik, dan interpretasi otomatis.\n"
             "- **Membaca kurva loss**: kedua garis turun bersama = sehat. Latih turun tetapi validasi naik = overfitting. Keduanya masih turun saat selesai = belum konvergen. Datar sejak awal = model sulit menemukan pola.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **Loss (cross entropy)** | Ukuran seberapa meleset distribusi tebakan model dari jawaban benar. Makin kecil makin baik |\n"
              "| **Early stopping** | Berhenti bila val loss tak membaik 5 epoch berturut-turut, lalu memakai model terbaiknya |\n"
              "| **Threshold** | Alert dibunyikan bila risiko ≥ threshold. Dipilih yang memberi F1 validasi tertinggi |\n"
              "| **Precision** | Dari semua alert, berapa persen yang benar |\n"
              "| **Recall** | Dari semua kejadian nyata, berapa persen yang berhasil diperingatkan |\n"
              "| **F1** | Rata-rata harmonik precision dan recall: tinggi hanya bila keduanya tinggi |\n"
              "| **Overfitting** | Model menghafal data latih sehingga buruk pada data baru |",
        dyn=dyn08 if S.get("train_runs") else None,
        caution="F1 = 0 bukan berarti kode salah. Pada kejadian yang sangat langka, model memang sering memilih \"tidak terjadi\". Itulah temuan yang perlu dilaporkan secara jujur.")
    hd.render()

# ============================ 09 PREDIKSI =====================================
just_ran9 = False
with tabs[8]:
    hd = StepHead(9, "Prediksi tanggal & jam", "Mengevaluasi semua model pada data test dan mengubah distribusi probabilitas menjadi prediksi tanggal dan jam onset.")
    if "train_runs" in S and S["train_runs"]:
        callout("info", f"Siap mengevaluasi {len(S['train_runs'])} model", "Setiap model dinilai pada data test (bagian terakhir secara waktu) yang belum pernah dilihat saat latihan maupun penyetelan threshold.")
        if st.button("▶  Jalankan Langkah 09 (evaluasi semua model)", key="run09", type="primary"):
            reset_from("evals")
            evals = []
            S["evals"] = evals
            bar = st.progress(0.0)
            status = st.empty()
            section("Ringkasan metrik test (diperbarui tiap model selesai)", "📊")
            kpi_ph = st.empty()
            sum_ph = st.empty()
            section("Hasil tiap model", "🎯")
            det = st.container()
            runs = S["train_runs"]
            for n, r in enumerate(runs, 1):
                status.markdown(f"**[{n}/{len(runs)}]** Evaluasi {mlabel(r['model'])} · mesin `{r['machine']}` · {r['hours']} jam · seed {r['seed']}")
                p, y, a = r["test"]
                ev = evaluate(S["machines"][r["machine"]][0], S["plans"][r["machine"]], p, y, r["th"], r["folder"])
                att_png = None
                if a is not None and len(a):
                    idx = int(np.argmax(p[:, :H].sum(1)))
                    save_df(pd.DataFrame({"step": np.arange(1, r["hours"] * 6 + 1), "weight": a[idx]}), "08_attention", r["folder"])
                    fig, ax = plt.subplots()
                    ax.fill_between(np.arange(len(a[idx])), a[idx], alpha=.2, color=C_ATT)
                    ax.plot(a[idx], color=C_ATT)
                    ax.set(xlabel="Langkah historis (kiri = paling lama, kanan = terbaru)", ylabel="Bobot attention",
                           title="Attention pada window berisiko tertinggi")
                    att_png = finish_fig(fig, "08_attention", r["folder"])
                e = dict({k: r[k] for k in KEYS}, folder=r["folder"], th=r["th"], att_png=att_png, **ev)
                evals.append(e)
                agg_kpis(evals, kpi_ph)
                with sum_ph.container():
                    show_df(eval_summary(evals))
                with det:
                    render_eval_run(e)
                bar.progress(n / len(runs))
            status.success(f"Selesai: {len(runs)} model dievaluasi.")
            just_ran9 = True
    else:
        empty_state("Menunggu model terlatih", "Jalankan Langkah 08 terlebih dahulu.", "🏋️")

    if "evals" in S and S["evals"] and not just_ran9:
        section("Hasil langkah 09", "🎯")
        agg_kpis(S["evals"])
        show_df(eval_summary(S["evals"]))
        section("Hasil tiap model", "🔬")
        for e in S["evals"]:
            render_eval_run(e)

    def dyn09():
        df = eval_summary(S["evals"])
        pm = df.groupby("model")[["AP", "precision", "recall", "F1", "Brier", "RMSE_jam", "MAE_jam", "event_recall", "false_alerts"]].mean().round(3).reset_index()
        st.markdown("**Rata-rata seluruh run per model (data test)**")
        show_df(pm)
        n = len(df)
        nopos = int((df.window_positif == 0).sum())
        f0 = int((df.F1.fillna(0) == 0).sum())
        v = []
        if nopos:
            v.append(("warn", f"**{nopos} dari {n} run** tidak punya window pra-onset di data test, jadi AP, recall, dan galat waktu tidak terdefinisi (n/a). Itu keterbatasan data."))
        v.append(("ok" if f0 == 0 else ("warn" if f0 < n / 2 else "bad"),
                  "Semua run menghasilkan alert yang benar setidaknya sekali." if f0 == 0 else
                  f"**{f0} dari {n} run** tidak menghasilkan alert yang tepat (F1 = 0 atau tidak terdefinisi)."))
        pos = df[df.window_positif > 0]
        if len(pos):
            base = (pos.window_positif / pos.window_test).mean()
            ap = pos.AP.mean()
            v.append(("ok" if ap > base * 1.5 else ("warn" if ap > base else "bad"),
                      f"**AP rata-rata {ap:.3f}** dibanding peluang tebakan acak **≈ {base:.3f}** (proporsi window positif). "
                      + ("Peringkat risiko model jelas lebih baik daripada acak." if ap > base * 1.5 else
                         "Hanya sedikit lebih baik dari acak." if ap > base else "Tidak lebih baik dari tebakan acak.")))
        rm = df.RMSE_jam.dropna()
        if len(rm):
            m = rm.mean()
            v.append(("ok" if m < BASELINE_RMSE * .75 else ("warn" if m < BASELINE_RMSE else "bad"),
                      f"**RMSE waktu rata-rata {m:.2f} jam** (rentang {rm.min():.2f}-{rm.max():.2f}). Pembanding kasar: menebak selalu 12 jam menghasilkan ≈ {BASELINE_RMSE} jam bila onset tersebar merata. "
                      + ("Tebakan waktu model jauh lebih baik daripada tebakan konstan." if m < BASELINE_RMSE * .75 else
                         "Hanya sedikit lebih baik dari tebakan konstan." if m < BASELINE_RMSE else "Belum lebih baik dari tebakan konstan.")))
        er = df.event_recall.dropna()
        if len(er):
            v.append(("ok" if er.mean() >= .5 else "warn", f"Rata-rata **{er.mean() * 100:.0f}% episode onset** berhasil diperingatkan, dengan total **{int(df.false_alerts.sum())} alert palsu** di seluruh run."))
        v.append(("info", "Selisih kecil antar model tidak otomatis bermakna: data test biasanya hanya berisi beberapa episode."))
        verdicts(v)
        if len(pos):
            b = pos.loc[pos.F1.fillna(-1).idxmax()]
            conclusion(f"Run dengan F1 tertinggi: **{b.model}** · mesin {b.mesin} · riwayat {int(b.riwayat_jam)} jam · seed {int(b.seed)} "
                       f"(F1 {fmt(b.F1)}, {int(b.event_recall * b.episode_test) if not np.isnan(b.event_recall) else 0} dari {int(b.episode_test)} episode terdeteksi). "
                       f"Bandingkan konsistensi antar seed di Langkah 10 sebelum menyimpulkan apa pun.")
        else:
            conclusion("Data test tidak memiliki window pra-onset sehingga kualitas prediksi belum dapat dinilai.")

    explain(
        goal="Menguji model pada data yang benar-benar baru (bagian terakhir secara waktu) dan menerjemahkan keluaran model menjadi **prediksi yang bisa dibaca manusia**: "
             "\"akan ada onset sekitar pukul 14:20 tanggal sekian\".",
        read="- **Kartu atas**: rata-rata metrik seluruh run. **Tabel ringkasan**: satu baris per model (bilah = nilai 0-1).\n"
             "- **Grafik 'Risiko vs waktu'**: garis biru = risiko, garis putus merah = threshold, titik oranye = window yang benar-benar menjelang onset. Idealnya titik oranye berada **di atas** garis merah.\n"
             "- **Grafik 'TTE aktual vs prediksi'**: tiap titik satu window. Semakin dekat ke garis diagonal, semakin akurat tebakan waktu.\n"
             "- **Grafik attention** (hanya model oranye): bagian riwayat yang paling diperhatikan model; sumbu kiri = lama, kanan = terbaru.\n"
             "- **Confusion matrix**: baris = kenyataan, kolom = prediksi. Kanan bawah = alert benar; kiri bawah = onset terlewat; kanan atas = alert palsu.\n"
             "- **Alert level kejadian**: satu baris per alert yang dikeluarkan (jeda 24 jam dihitung satu); `matched` = cocok dengan episode nyata.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **Risiko** | Peluang onset terjadi dalam 24 jam (jumlah probabilitas 144 kotak waktu) |\n"
              "| **TTE (time-to-event)** | Perkiraan sisa waktu hingga onset, dari rata-rata distribusi waktu |\n"
              "| **Waktu prediksi** | Waktu titik prediksi (origin) + TTE |\n"
              "| **AP** | Mutu pengurutan risiko: apakah window berbahaya konsisten berisiko lebih tinggi |\n"
              "| **Brier** | Galat kuadrat probabilitas risiko; makin kecil makin baik |\n"
              "| **RMSE / MAE (jam)** | Rata-rata besar meleset tebakan waktu, dihitung pada window pra-onset (RMSE memberi bobot lebih pada meleset besar) |\n"
              "| **Event recall** | Persentase episode onset yang berhasil diperingatkan sebelumnya |\n"
              "| **Alert palsu** | Alert yang tidak cocok dengan episode onset mana pun |\n"
              "| **Mengapa tanpa MAPE** | Waktu aktual bisa mendekati nol sehingga persentase galat meledak |",
        dyn=dyn09 if S.get("evals") else None,
        caution="Window berdekatan saling tumpang tindih, jadi 1.000 window bukan 1.000 bukti independen. Utamakan metrik level episode (event recall, alert palsu) dan konsistensi antar seed.")
    hd.render()

# ============================ 10 EKSPERIMEN ===================================
with tabs[9]:
    hd = StepHead(10, "Eksperimen setiap mesin", "Mengompilasi hasil seluruh run (tanpa melatih ulang) menjadi tabel eksperimen: rata-rata dan simpangan baku antar seed.")
    if st.button("▶  Jalankan Langkah 10 (kompilasi hasil)", key="run10", type="primary"):
        if need("evals"):
            reset_from("results")
            results, predictions = [], []
            for e in S["evals"]:
                keys = dict(machine=e["machine"], window_hours=e["hours"], seed=e["seed"], model=e["model"])
                results.append({**keys, **e["result"]})
                predictions.append(e["out"].assign(**keys))
            S["results"], S["predictions"] = results, predictions
            save_df(pd.DataFrame(results), "09_metrics_per_machine", S["out"])
    if "results" in S:
        section("Hasil langkah 10", "🧮")
        metrics = pd.DataFrame(S["results"])
        agg = metrics.groupby(["machine", "window_hours", "model"])[["RMSE_hours", "MAE_hours", "F1", "AP"]].agg(["mean", "std"]).round(3)
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg = agg.reset_index()
        ok = agg.dropna(subset=["RMSE_hours_mean"])
        best = ok.loc[ok.RMSE_hours_mean.idxmin()] if len(ok) else None
        kpis([("Run dikompilasi", len(metrics), f"{metrics.machine.nunique()} mesin · {metrics.seed.nunique()} seed", "#4F46E5"),
              ("Konfigurasi unik", len(agg), "mesin × riwayat × model", "#06B6D4"),
              ("RMSE terbaik", f"{best.RMSE_hours_mean:.2f} jam" if best is not None else "n/a",
               f"{best.model} · {int(best.window_hours)} jam" if best is not None else "tidak ada window positif", "#F97316")])
        st.markdown("**Rata-rata ± simpangan baku antar seed**")
        show_df(agg)
        with st.expander("Metrik setiap run (tabel lengkap)"):
            st.dataframe(metrics, width="stretch")
        att_runs = [e for e in S["evals"] if e.get("att_png")]
        if att_runs:
            with st.expander("Lihat bobot attention per run"):
                lab = [f"{e['machine']} | {e['hours']} jam | seed {e['seed']}" for e in att_runs]
                pick = st.selectbox("Run Attention-LSTM", range(len(att_runs)), format_func=lambda i: lab[i], key="att_pick")
                st.image(att_runs[pick]["att_png"], width=560)
    elif "evals" not in S:
        empty_state("Menunggu hasil evaluasi", "Jalankan Langkah 09 terlebih dahulu.", "🎯")

    def dyn10():
        metrics = pd.DataFrame(S["results"])
        agg = metrics.groupby(["machine", "window_hours", "model"])[["RMSE_hours", "F1"]].agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg = agg.reset_index()
        ok = agg.dropna(subset=["RMSE_hours_mean"])
        v = [("info", f"Terkumpul **{len(metrics)} run** = {metrics.machine.nunique()} mesin × {metrics.window_hours.nunique()} riwayat × {metrics.seed.nunique()} seed × {metrics.model.nunique()} model. "
                      f"Kolom *std* diisi hanya bila ada ≥ 2 seed.")]
        if len(ok):
            b = ok.loc[ok.RMSE_hours_mean.idxmin()]
            std_txt = f" ± {b.RMSE_hours_std:.2f}" if not np.isnan(b.RMSE_hours_std) else ""
            v.append(("ok", f"Galat waktu terkecil: **{b.model}**, mesin **{b.machine}**, riwayat **{int(b.window_hours)} jam**, RMSE rata-rata **{b.RMSE_hours_mean:.2f}{std_txt} jam**."))
            noisy = ok[ok.RMSE_hours_std > .25 * ok.RMSE_hours_mean]
            if len(noisy):
                v.append(("warn", f"**{len(noisy)} dari {len(ok)}** konfigurasi punya simpangan baku > 25% dari rata-ratanya: hasilnya berubah-ubah mengikuti seed. "
                                  f"Selisih kecil antar model pada konfigurasi tersebut tidak boleh dianggap nyata."))
            elif ok.RMSE_hours_std.notna().any():
                v.append(("ok", "Simpangan baku antar seed kecil: hasil stabil terhadap inisialisasi acak."))
            by_w = ok.groupby("window_hours").RMSE_hours_mean.mean().round(2)
            if len(by_w) > 1:
                bw = by_w.idxmin()
                v.append(("info", "Rata-rata RMSE per panjang riwayat: " + ", ".join(f"**{int(k)} jam → {x} jam**" for k, x in by_w.items())
                          + f". Riwayat **{int(bw)} jam** terlihat paling baik, tetapi periksa apakah perbedaannya melebihi simpangan baku."))
        else:
            v.append(("warn", "RMSE tidak tersedia karena data test tidak punya window pra-onset."))
        verdicts(v)
        conclusion("Tabel ini adalah bahan utama pembahasan: baca *rata-rata* untuk kinerja umum dan *std* untuk kepercayaan. Hasil yang bagus tetapi tidak stabil antar seed sebaiknya dilaporkan dengan hati-hati.")

    explain(
        goal="Satu seed saja bisa kebetulan beruntung. Karena itu setiap konfigurasi diulang dengan beberapa seed, lalu dirata-ratakan. "
             "Semua run dinilai pada **titik prediksi yang sama**, sehingga perbandingan antar riwayat dan antar model adil.",
        read="- **Tabel rata-rata ± std**: `_mean` = nilai tengah antar seed, `_std` = seberapa berubah-ubah antar seed.\n"
             "- **Kartu RMSE terbaik**: konfigurasi dengan galat waktu terkecil (belum tentu paling stabil).\n"
             "- **Tabel lengkap per run** menunjukkan variasi tiap seed. File prediksi individual tiap run juga tersimpan di foldernya.\n"
             "- **Bobot attention** per run membantu melihat bagian riwayat yang diperhatikan model.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **Rata-rata (mean)** | Perkiraan kinerja umum konfigurasi tersebut |\n"
              "| **Simpangan baku (std)** | Besar variasi antar seed. Kecil = stabil, besar = tidak bisa diandalkan |\n"
              "| **Konfigurasi** | Kombinasi mesin + panjang riwayat + jenis model |",
        dyn=dyn10 if "results" in S else None,
        caution="Dengan hanya beberapa episode onset di data test, selisih RMSE kecil bisa berasal dari kebetulan. Pertimbangkan juga event recall dan alert palsu, bukan RMSE saja.")
    hd.render()

# ============================ 11 PERBANDINGAN =================================
with tabs[10]:
    hd = StepHead(11, "Perbandingan prediksi & galat", "Menyandingkan LSTM dan Attention-LSTM pada window yang sama (mesin, riwayat, seed, dan waktu yang sama).")
    if st.button("▶  Jalankan Langkah 11", key="run11", type="primary"):
        if need("results"):
            reset_from("compare")
            try:
                metrics = pd.DataFrame(S["results"])
                allpred = pd.concat(S["predictions"], ignore_index=True)
                save_df(allpred, "09_all_predictions", S["out"])
                keys = ["machine", "window_hours", "seed", "origin_utc"]
                fields = ["risk", "alert", "conditional_pred_utc", "issued_pred_utc", "error_hours"]
                left = allpred[allpred.model == "LSTM"][keys + ["actual_onset_utc", "actual_tte_hours"] + fields]
                right = allpred[allpred.model == "Attention-LSTM"][keys + fields]
                if left.empty or right.empty:
                    raise ValueError("Perbandingan berpasangan memerlukan kedua model (LSTM dan Attention-LSTM).")
                pair = left.merge(right, on=keys, suffixes=("_LSTM", "_Attention"), validate="one_to_one")
                save_df(pair, "10_paired_predictions", S["out"])
                for mid, z in pair.groupby("machine"):
                    save_df(z, "10_paired_predictions", S["out"] / mid)
                summary = metrics.groupby(["machine", "window_hours", "model"], as_index=False)[
                    ["RMSE_hours", "MAE_hours", "MSE_hours2", "Brier", "AP", "event_recall", "false_alerts"]].mean()
                save_df(summary, "10_seed_mean", S["out"])
                figs = {}
                for mid, z in summary.groupby("machine"):
                    pv = z.pivot(index="window_hours", columns="model", values="RMSE_hours")
                    fig, ax = plt.subplots()
                    pv.plot.bar(ax=ax, color=[C_ATT if c == "Attention-LSTM" else C_LSTM for c in pv.columns], width=.7, rot=0)
                    ax.set_xlabel("Panjang riwayat (jam)")
                    ax.set_ylabel("RMSE (jam)")
                    ax.set_title(f"{mid}: galat waktu prediksi (lebih rendah = lebih baik)")
                    ax.legend(title="")
                    figs[mid] = finish_fig(fig, "10_RMSE", S["out"] / mid)
                S["compare"] = dict(pair=pair, summary=summary, figs=figs)
            except Exception as e:
                st.error(str(e))
    if "compare" in S:
        section("Hasil langkah 11", "⚖️")
        c = S["compare"]
        sm = c["summary"]
        pv = sm.pivot_table(index=["machine", "window_hours"], columns="model", values="RMSE_hours").dropna()
        wins = int((pv["Attention-LSTM"] < pv["LSTM"]).sum()) if len(pv) else 0
        kpis([("Pasangan window", f"{len(c['pair']):,}", "baris LSTM ↔ Attention", "#4F46E5"),
              ("Attention unggul (RMSE)", f"{wins}/{len(pv)}" if len(pv) else "n/a", "kombinasi mesin × riwayat", C_ATT),
              ("LSTM unggul (RMSE)", f"{len(pv) - wins}/{len(pv)}" if len(pv) else "n/a", "kombinasi mesin × riwayat", C_LSTM)])
        for col, (mid, png) in zip(st.columns(max(len(c["figs"]), 1)), c["figs"].items()):
            col.image(png, width="stretch")
        st.markdown("**Rata-rata antar seed**")
        show_df(sm.round(3))
        with st.expander("Prediksi berpasangan (window dengan onset aktual, 200 baris pertama)"):
            st.dataframe(c["pair"][c["pair"].actual_onset_utc.notna()].head(200), width="stretch")
    elif "results" not in S:
        empty_state("Menunggu kompilasi eksperimen", "Jalankan Langkah 10 terlebih dahulu.", "🧮")

    def dyn11():
        sm = S["compare"]["summary"]
        v = []
        for metric, better, hi in [("RMSE_hours", "galat waktu (RMSE)", False), ("MAE_hours", "galat waktu (MAE)", False), ("AP", "kualitas peringkat risiko (AP)", True),
                                   ("event_recall", "event recall", True)]:
            pv = sm.pivot_table(index=["machine", "window_hours"], columns="model", values=metric).dropna()
            if pv.empty:
                v.append(("info", f"**{better}**: tidak tersedia (tidak ada window pra-onset)."))
                continue
            w = int(((pv["Attention-LSTM"] > pv["LSTM"]) if hi else (pv["Attention-LSTM"] < pv["LSTM"])).sum())
            tie = int((pv["Attention-LSTM"] == pv["LSTM"]).sum())
            lvl = "info" if abs(w - (len(pv) - w - tie)) <= max(1, len(pv) // 5) else ("ok" if w > len(pv) / 2 else "warn")
            v.append((lvl, f"**{better}**: Attention-LSTM lebih baik pada **{w} dari {len(pv)}** kombinasi mesin × riwayat; LSTM lebih baik pada {len(pv) - w - tie}"
                           + (f" (seri {tie})." if tie else ".")))
        pr = S["compare"]["pair"]
        pos = pr[pr.actual_onset_utc.notna()]
        if len(pos):
            l = (pos.error_hours_LSTM.abs() < pos.error_hours_Attention.abs()).mean() * 100
            v.append(("info", f"Pada **{len(pos):,} window pra-onset** berpasangan, galat absolut LSTM lebih kecil di **{l:.1f}%** baris, Attention-LSTM di **{100 - l:.1f}%**."))
        v.append(("warn", "Hitungan menang/kalah ini **bukan uji signifikansi**: window tumpang tindih dan jumlah episode sedikit. Selisih tipis = praktis seri."))
        verdicts(v)
        conclusion("Bila kedua model saling menyusul tanpa pola konsisten, jawaban jujur untuk penelitian adalah *belum ada bukti bahwa attention memberi keuntungan pada data ini*. "
                   "Itu temuan yang sah dan tetap layak dilaporkan.")

    explain(
        goal="Menjawab pertanyaan inti penelitian: **apakah menambahkan attention membuat prediksi waktu onset lebih akurat dibanding LSTM biasa?** "
             "Perbandingan dilakukan berpasangan pada window yang sama agar tidak ada keuntungan karena data berbeda.",
        read="- **Grafik batang**: tiap kelompok = satu panjang riwayat; biru = LSTM, oranye = Attention-LSTM. **Batang lebih pendek = galat lebih kecil = lebih baik.**\n"
             "- **Tabel rata-rata antar seed**: nilai tiap metrik per mesin, riwayat, dan model.\n"
             "- **Prediksi berpasangan**: kolom `_LSTM` dan `_Attention` adalah keluaran masing-masing model untuk window yang sama. `error_hours` = prediksi − aktual: **positif = terlalu lambat, negatif = terlalu cepat**.\n"
             "- `conditional_pred_utc` = tebakan waktu (selalu dihitung); `issued_pred_utc` = tebakan hanya bila alert dikeluarkan.",
        gloss="| Istilah | Artinya |\n|---|---|\n"
              "| **Berpasangan (paired)** | Dua model diuji pada soal yang sama persis |\n"
              "| **Rata-rata antar seed** | Meredam keberuntungan satu kali latihan |\n"
              "| **Seri** | Selisih terlalu kecil untuk dibedakan |\n"
              "| **Dilaporkan semua window positif** | RMSE/MAE dihitung pada semua window menjelang onset, termasuk yang tidak memicu alert, agar tidak hanya menampilkan tebakan yang berhasil |",
        dyn=dyn11 if "compare" in S else None,
        caution="Jangan menyimpulkan satu model \"lebih baik\" dari selisih kecil. Dukung kesimpulan dengan konsistensi lintas seed dan mesin, plus hasil level episode.")
    hd.render()

# ============================ 12 EKSPOR =======================================
with tabs[11]:
    hd = StepHead(12, "Ekspor hasil", "Mengemas seluruh CSV, grafik, dan metadata menjadi satu ZIP untuk lampiran BAB IV.")
    incl_pt = st.checkbox("Sertakan checkpoint model (.pt) — ukuran ZIP bisa besar", value=False)
    if st.button("▶  Jalankan Langkah 12", key="run12", type="primary"):
        if need("out"):
            out = S["out"]
            meta = dict(source=DATA_SOURCE, csv=S.get("csv_name", ""), windows=WINDOWS, horizon_hours=H / 6, seeds=SEEDS,
                        epochs=int(EPOCHS), stride_minutes=int(STRIDE) * 10, min_train_events=int(MIN_EVENTS),
                        min_windows=int(MIN_WINDOWS), timezone="UTC", torch=torch.__version__)
            (out / "metadata.json").write_text(json.dumps(meta, indent=2))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in out.rglob("*"):
                    if f.is_file() and (incl_pt or f.suffix != ".pt"):
                        zf.write(f, f.relative_to(out))
            S["zip_bytes"], S["zip_name"] = buf.getvalue(), out.name + ".zip"
    if "zip_bytes" in S:
        section("Hasil langkah 12", "📦")
        with zipfile.ZipFile(io.BytesIO(S["zip_bytes"])) as zf:
            names = zf.namelist()
        kpis([("Ukuran ZIP", f"{len(S['zip_bytes']) / 1e6:.2f} MB", S["zip_name"], "#4F46E5"),
              ("File CSV", sum(n.endswith(".csv") for n in names), "tabel hasil", "#06B6D4"),
              ("Gambar PNG", sum(n.endswith(".png") for n in names), "grafik", "#F59E0B"),
              ("Checkpoint .pt", sum(n.endswith(".pt") for n in names), "model terlatih", "#10B981")])
        st.download_button("⬇  Unduh ZIP hasil", S["zip_bytes"], file_name=S["zip_name"], mime="application/zip", type="primary")
    elif "out" not in S:
        empty_state("Belum ada yang diekspor", "Jalankan Langkah 01 dan langkah analisis lainnya terlebih dahulu.", "📦")

    def dyn12():
        with zipfile.ZipFile(io.BytesIO(S["zip_bytes"])) as zf:
            names = zf.namelist()
        v = [("ok", f"ZIP berisi **{len(names)} file**: {sum(n.endswith('.csv') for n in names)} CSV, {sum(n.endswith('.png') for n in names)} grafik PNG, "
                    f"{sum(n.endswith('.pt') for n in names)} checkpoint dan `metadata.json`."),
             ("info", "`metadata.json` mencatat parameter dan versi PyTorch sehingga percobaan dapat direproduksi.")]
        has = lambda s: any(s in n for n in names)
        v.append(("ok" if has("09_metrics") else "warn", "Metrik per run (`09_metrics_per_machine.csv`) " + ("sudah ada." if has("09_metrics") else "belum ada; jalankan Langkah 10.")))
        v.append(("ok" if has("10_paired") else "warn", "Prediksi berpasangan (`10_paired_predictions.csv`) " + ("sudah ada." if has("10_paired") else "belum ada; jalankan Langkah 11.")))
        if DATA_SOURCE == "demo":
            v.append(("warn", "Sumber data adalah **demo**: isi ZIP hanya untuk uji kode, **bukan bukti empiris**."))
        verdicts(v)
        conclusion("Hasil siap diunduh. Lampirkan tabel dan grafik sesuai kebutuhan BAB IV, dan sertakan `metadata.json` untuk transparansi eksperimen.")

    explain(
        goal="Mengumpulkan semua keluaran menjadi satu paket yang rapi untuk lampiran laporan atau tesis.",
        read="- **Kartu angka** menunjukkan jumlah tiap jenis file di dalam ZIP.\n"
             "- Struktur folder: tingkat atas berisi ringkasan seluruh mesin; folder per mesin berisi manifest dan scaler; di dalamnya folder `window_xh/Model_seedN/` berisi hasil tiap run.\n"
             "- Centang checkpoint `.pt` hanya bila ingin menyimpan model terlatih (ukuran bisa besar).",
        gloss="| File | Isi |\n|---|---|\n"
              "| `01_cleaning.csv` | Ringkasan pembersihan data |\n| `02_machine_audit.csv` | Audit tiap mesin |\n| `03_eligibility.csv` | Kelayakan mesin |\n"
              "| `09_metrics_per_machine.csv` | Semua metrik tiap run |\n| `09_all_predictions.csv` | Seluruh prediksi per window |\n"
              "| `10_paired_predictions.csv` | Prediksi LSTM vs Attention berpasangan |\n| `10_seed_mean.csv` | Rata-rata antar seed |\n"
              "| `*/07_predictions.csv`, `07_alerts.csv` | Prediksi dan alert tiap run |\n| `metadata.json` | Parameter eksperimen |",
        dyn=dyn12 if "zip_bytes" in S else None,
        caution="Pastikan hasil dari mode demo tidak pernah dipakai sebagai temuan penelitian.")
    hd.render()

stepper_ph.markdown(stepper_html(), unsafe_allow_html=True)
st.markdown('<div class="footer">CoMoPI · Prediksi Time-to-Event AL_53/AL_54 · LSTM vs Attention-LSTM</div>', unsafe_allow_html=True)
