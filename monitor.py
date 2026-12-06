import streamlit as st
from pinehurst_engine import render_dashboard
st.set_page_config(page_title='Pinehurst Institutional Quant Auto-Trader',layout='wide')
render_dashboard(st)
