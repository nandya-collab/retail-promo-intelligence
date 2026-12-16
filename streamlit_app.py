
import io
import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve)
from scipy.stats import chi2_contingency

st.set_page_config(page_title="Retail Promotion Intelligence", page_icon="▦",
                   layout="wide", initial_sidebar_state="expanded")

# ── Visual identity: white / light grey / neutral navy ───────────────────────
NAVY = "#26364F"
NAVY2 = "#40536F"
BLUE = "#71839D"
SLATE = "#AAB4C2"
PALE = "#E9EEF5"
BG = "#F3F5F8"
WHITE = "#FFFFFF"
INK = "#263246"
MUTED = "#788394"
LINE = "#E3E8EF"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_ID = {"Monday":"Senin","Tuesday":"Selasa","Wednesday":"Rabu","Thursday":"Kamis",
          "Friday":"Jumat","Saturday":"Sabtu","Sunday":"Minggu"}
FILES = {
    "transactions": "transactions_sample.xlsx",
    "demographics": "demographics.xlsx",
    "campaigns": "campaigns.xlsx",
    "campaign_descriptions": "campaign_descriptions.xlsx",
    "coupons": "coupons.xlsx",
    "coupon_redemptions": "coupon_redemptions.xlsx",
    "promotions": "promotions_sample.xlsx",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {{font-family:'DM Sans',sans-serif;}}
.stApp {{background:{BG}; color:{INK};}}
.block-container {{max-width:1500px;padding-top:1.45rem;padding-bottom:3rem;}}
[data-testid="stSidebar"] {{background:#E9EDF2;border-right:1px solid {LINE};}}
[data-testid="stSidebar"] * {{color:{INK};}}
.brand {{font-family:Manrope,sans-serif;font-size:10px;letter-spacing:2px;font-weight:800;color:{NAVY2};}}
.hero {{background:{WHITE};border:1px solid {LINE};border-radius:18px;padding:25px 29px;margin-bottom:17px;box-shadow:0 3px 14px rgba(38,54,79,.035);}}
.hero .eyebrow {{color:{NAVY2};font-size:10px;font-weight:800;letter-spacing:2px;text-transform:uppercase;}}
.hero h1 {{color:{NAVY};font-family:Manrope,sans-serif;font-size:29px;line-height:1.2;margin:8px 0;font-weight:800;}}
.hero p {{color:{MUTED};font-size:13px;margin:0;max-width:950px;}}
.kpi {{background:{WHITE};border:1px solid {LINE};border-radius:14px;padding:16px 17px;min-height:105px;box-shadow:0 2px 10px rgba(38,54,79,.025);}}
.kpi-label {{color:{MUTED};font-size:10px;letter-spacing:1px;font-weight:700;text-transform:uppercase;}}
.kpi-value {{color:{NAVY};font-family:Manrope,sans-serif;font-size:26px;font-weight:800;margin-top:7px;}}
.kpi-note {{color:{MUTED};font-size:11px;margin-top:3px;}}
.section-title {{font-family:Manrope,sans-serif;color:{NAVY};font-weight:800;font-size:18px;margin:23px 0 3px;}}
.section-sub {{color:{MUTED};font-size:12px;margin-bottom:12px;}}
.insight {{background:#EDF1F6;border:1px solid #DCE3EC;border-left:4px solid {NAVY2};border-radius:10px;padding:13px 15px;color:{INK};font-size:13px;margin:9px 0 14px;}}
.note {{background:#F8F9FB;border:1px solid {LINE};border-radius:10px;padding:12px 14px;color:{MUTED};font-size:12px;margin:8px 0 14px;}}
.stButton button {{border-radius:9px;}}
.stTabs [data-baseweb="tab"] {{background:{WHITE};border-radius:8px 8px 0 0;}}
hr {{border-color:{LINE};}}
</style>
""", unsafe_allow_html=True)

def hero(kicker, title, desc):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{kicker}</div><h1>{title}</h1><p>{desc}</p></div>", unsafe_allow_html=True)

def section(title, sub=""):
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)
    if sub:
        st.markdown(f"<div class='section-sub'>{sub}</div>", unsafe_allow_html=True)

def kpi(label, value, note=""):
    st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>", unsafe_allow_html=True)

def style_fig(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=12,r=12,t=38,b=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=WHITE,
        font=dict(family="DM Sans",color=INK),
        legend=dict(orientation="h",y=1.12,x=0),
        hoverlabel=dict(bgcolor=WHITE,font_color=INK))
    fig.update_xaxes(showgrid=False,linecolor=LINE,zeroline=False)
    fig.update_yaxes(gridcolor="#EDF0F4",zeroline=False)
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

def find_local_file(canonical):
    root = Path(__file__).resolve().parent
    candidates = [root / canonical, root / "data" / canonical]
    for p in candidates:
        if p.exists():
            return p.read_bytes()
    # Accept duplicate suffixes such as filename (1).xlsx
    stem = Path(canonical).stem.lower()
    for folder in [root, root / "data"]:
        if folder.exists():
            for p in folder.glob("*.xlsx"):
                normalized = p.stem.lower().split(" (")[0].strip()
                if normalized == stem:
                    return p.read_bytes()
    return None

def normalize_upload_name(name):
    stem = re.sub(r"\s*\(\d+\)$", "", Path(name).stem.lower()).strip()
    return stem

@st.cache_data(show_spinner=False)
def build_analysis(file_payloads):
    """Load, clean, merge and reproduce the notebook feature/model pipeline."""
    raw = {key: pd.read_excel(io.BytesIO(payload)) for key, payload in file_payloads}
    tx = raw["transactions"].drop_duplicates().copy()
    demo = raw["demographics"].drop_duplicates().copy()
    campaigns = raw["campaigns"].drop_duplicates().copy()
    camp_desc = raw["campaign_descriptions"].drop_duplicates().copy()
    coupons = raw["coupons"].drop_duplicates().copy()
    red = raw["coupon_redemptions"].drop_duplicates().copy()
    promo = raw["promotions"].drop_duplicates().copy()

    # Notebook cleaning: fill categorical demographic gaps and parse timestamp.
    demo["home_ownership"] = demo["home_ownership"].fillna("Unknown")
    demo["marital_status"] = demo["marital_status"].fillna("Unknown")
    tx["transaction_timestamp"] = pd.to_datetime(tx["transaction_timestamp"], errors="coerce")
    tx = tx.dropna(subset=["transaction_timestamp"]).copy()

    # Transaction + demographic merge exactly follows the notebook's inner join.
    eda = tx.merge(demo, on="household_id", how="inner")
    eda["tx_hour"] = eda["transaction_timestamp"].dt.hour
    eda["tx_dow"] = eda["transaction_timestamp"].dt.dayofweek
    eda["day_name"] = eda["transaction_timestamp"].dt.day_name()
    eda["is_weekend"] = eda["tx_dow"].isin([5,6]).astype(int)
    eda["is_peak_hour"] = eda["tx_hour"].between(16,19).astype(int)
    eda["has_retail_disc"] = (eda["retail_disc"] != 0).astype(int)
    eda["has_coupon_disc"] = ((eda["coupon_disc"] != 0) | (eda["coupon_match_disc"] != 0)).astype(int)
    eda["abs_retail_disc"] = eda["retail_disc"].abs()
    eda["abs_coupon_disc"] = eda["coupon_disc"].abs() + eda["coupon_match_disc"].abs()
    eda["total_discount"] = eda["abs_retail_disc"] + eda["abs_coupon_disc"]
    eda["discount_category"] = np.select(
        [(eda.has_retail_disc.eq(1)&eda.has_coupon_disc.eq(1)),
         eda.has_retail_disc.eq(1), eda.has_coupon_disc.eq(1)],
        ["Retail + Coupon","Retail Only","Coupon Only"], default="No Discount")

    # Household features follow the notebook's aggregation from transaction data.
    tx_features = tx.copy()
    tx_features["has_retail_disc"] = (tx_features["retail_disc"] > 0).astype(int)
    tx_features["has_coupon_disc"] = ((tx_features["coupon_disc"] != 0) |
                                       (tx_features["coupon_match_disc"] != 0)).astype(int)
    tx_features["day_of_week"] = tx_features["transaction_timestamp"].dt.dayofweek
    tx_features["is_weekend"] = (tx_features["day_of_week"] >= 5).astype(int)
    household = tx_features.groupby("household_id").agg(
        total_baskets=("basket_id","nunique"),
        total_quantity=("quantity","sum"),
        avg_sales=("sales_value","mean"),
        product_diversity=("product_id","nunique"),
        retail_discount_rate=("has_retail_disc","mean"),
        coupon_discount_rate=("has_coupon_disc","mean"),
        weekend_rate=("is_weekend","mean")).reset_index()
    camp_features = campaigns.groupby("household_id")["campaign_id"].nunique().reset_index(name="campaign_count")
    household = household.merge(camp_features,on="household_id",how="left")
    household["campaign_count"] = household["campaign_count"].fillna(0)

    demo_num = demo[["household_id","age","income","household_size","kids_count"]].copy()
    for col in ["age","income","household_size","kids_count"]:
        demo_num[col] = demo_num[col].astype(str).str.strip()
    age_map = {"19-24":21.5,"25-34":29.5,"35-44":39.5,"45-54":49.5,"55-64":59.5,"65+":65}
    income_map = {"Under 15K":7.5,"15-24K":19.5,"25-34K":29.5,"35-49K":42,"50-74K":62,
        "75-99K":87,"100-124K":112,"125-149K":137,"150-174K":162,"175-199K":187,
        "200-249K":224.5,"250K+":250}
    household = household.merge(demo_num,on="household_id",how="inner")
    household["age"] = household["age"].map(age_map)
    household["income"] = household["income"].map(income_map)
    household["household_size"] = household["household_size"].map({"1":1,"2":2,"3":3,"4":4,"5+":5})
    household["kids_count"] = household["kids_count"].map({"0":0,"1":1,"2":2,"3+":3})
    features = ["total_baskets","total_quantity","avg_sales","product_diversity",
        "retail_discount_rate","coupon_discount_rate","weekend_rate","campaign_count",
        "age","income","household_size","kids_count"]
    household = household.dropna(subset=features).reset_index(drop=True)
    X = household[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=3,random_state=42,n_init=10)
    household["cluster"] = kmeans.fit_predict(X_scaled)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)
    household["PC1"], household["PC2"] = pcs[:,0], pcs[:,1]

    # Redemption is a household-level binary label, as in notebook.
    red_households = red["household_id"].drop_duplicates().to_frame()
    red_households["has_redemption"] = 1
    cluster_redemption = household[["household_id","cluster"]].merge(
        red_households,on="household_id",how="left")
    cluster_redemption["has_redemption"] = cluster_redemption["has_redemption"].fillna(0).astype(int)
    contingency = pd.crosstab(cluster_redemption["cluster"],cluster_redemption["has_redemption"])
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    n = contingency.to_numpy().sum()
    cramers_v = float(np.sqrt(chi2/(n*min(contingency.shape[0]-1,contingency.shape[1]-1))))

    # Reproduce the three classifiers and fixed stratified split from notebook.
    model_data = household[["household_id"]+features].merge(
        cluster_redemption[["household_id","has_redemption"]],on="household_id",how="inner")
    Xm, y = model_data[features], model_data["has_redemption"]
    X_train,X_test,y_train,y_test = train_test_split(
        Xm,y,test_size=.20,random_state=42,stratify=y)
    models = {
        "Logistic Regression": Pipeline([("scaler",StandardScaler()),
            ("model",LogisticRegression(random_state=42,class_weight="balanced",max_iter=1000))]),
        "Decision Tree": DecisionTreeClassifier(random_state=42,class_weight="balanced",max_depth=5),
        "Random Forest": RandomForestClassifier(n_estimators=200,random_state=42,
                                                 class_weight="balanced",max_depth=8)
    }
    model_rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train,y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,1]
        model_rows.append({"Model":name,"Accuracy":accuracy_score(y_test,pred),
            "Precision":precision_score(y_test,pred,zero_division=0),
            "Recall":recall_score(y_test,pred,zero_division=0),
            "F1-score":f1_score(y_test,pred,zero_division=0),
            "ROC-AUC":roc_auc_score(y_test,prob)})
        fitted[name] = {"model":model,"pred":pred,"prob":prob}
    model_metrics = pd.DataFrame(model_rows)
    rf = fitted["Random Forest"]
    cm = confusion_matrix(y_test,rf["pred"])
    fpr,tpr,_ = roc_curve(y_test,rf["prob"])
    importances = pd.DataFrame({"Feature":features,
        "Importance":fitted["Random Forest"]["model"].feature_importances_}).sort_values(
            "Importance",ascending=False)

    # Promotions exposure joined on the table's documented composite key.
    promo_keys = promo[["product_id","store_id","week","display_location","mailer_location"]].drop_duplicates(
        ["product_id","store_id","week"])
    eda = eda.merge(promo_keys,on=["product_id","store_id","week"],how="left")
    eda["has_promotion_record"] = eda["display_location"].notna().astype(int)

    # Enrich campaign household mapping with campaign type/date.
    campaign_detail = campaigns.merge(camp_desc,on="campaign_id",how="left")
    # Join redemptions to coupon and campaign metadata using coupon + campaign keys.
    coupon_lookup = coupons.groupby(["coupon_upc","campaign_id"]).agg(
        eligible_products=("product_id","nunique")).reset_index()
    redemption_detail = red.merge(coupon_lookup,on=["coupon_upc","campaign_id"],how="left")
    redemption_detail = redemption_detail.merge(camp_desc,on="campaign_id",how="left")

    # Summary tables
    daily = eda.groupby("day_name").agg(
        transactions=("household_id","size"),
        retail_rate=("has_retail_disc","mean"),
        coupon_transactions=("has_coupon_disc","sum"),
        coupon_rate=("has_coupon_disc","mean")).reindex(DAY_ORDER).reset_index()
    daily[["retail_rate","coupon_rate"]] *= 100
    hourly = eda.groupby("tx_hour").agg(
        transactions=("household_id","size"),
        coupon_transactions=("has_coupon_disc","sum"),
        retail_rate=("has_retail_disc","mean"),
        coupon_rate=("has_coupon_disc","mean")).reindex(range(24)).reset_index()
    hourly[["retail_rate","coupon_rate"]] *= 100
    discount_category = eda["discount_category"].value_counts().rename_axis("Category").reset_index(name="Transactions")
    discount_category["Share"] = discount_category["Transactions"]/len(eda)*100
    discount_values = pd.DataFrame({
        "Jenis":["Retail Discount","Coupon Discount"],
        "Total Discount":[eda.abs_retail_disc.sum(),eda.abs_coupon_disc.sum()],
        "Average Discount":[eda.abs_retail_disc.mean(),eda.abs_coupon_disc.mean()],
        "Median Discount":[eda.abs_retail_disc.median(),eda.abs_coupon_disc.median()]})
    cluster_profile = household.groupby("cluster")[features].mean().reset_index()
    profile_z = pd.DataFrame(X_scaled,columns=features)
    profile_z["cluster"] = household["cluster"].values
    profile_z = profile_z.groupby("cluster").mean().reset_index()
    redemption_profile = cluster_redemption.groupby("cluster").agg(
        total_household=("household_id","nunique"),
        household_redeem=("has_redemption","sum"),
        redemption_rate=("has_redemption","mean")).reset_index()
    redemption_profile["redemption_rate"] *= 100
    campaign_types = campaign_detail.groupby("campaign_type",dropna=False).agg(
        campaign_count=("campaign_id","nunique"), household_assignments=("household_id","nunique")).reset_index()
    quality = []
    for name,df in raw.items():
        quality.append({"Dataset":name.replace("_"," ").title(),"Original rows":len(df),
            "After duplicate removal":len(df.drop_duplicates()),
            "Duplicate rows":int(df.duplicated().sum()),"Missing cells":int(df.isna().sum().sum())})
    return {
        "raw":raw,"tx":tx,"demo":demo,"campaigns":campaigns,"camp_desc":camp_desc,
        "coupons":coupons,"red":red,"promo":promo,"eda":eda,"household":household,
        "features":features,"daily":daily,"hourly":hourly,"discount_category":discount_category,
        "discount_values":discount_values,"cluster_profile":cluster_profile,"profile_z":profile_z,
        "cluster_redemption":cluster_redemption,"redemption_profile":redemption_profile,
        "chi2":chi2,"p_value":p_value,"dof":dof,"cramers_v":cramers_v,
        "model_metrics":model_metrics,"fitted":fitted,"confusion_matrix":cm,
        "roc_fpr":fpr,"roc_tpr":tpr,"feature_importance":importances,
        "campaign_detail":campaign_detail,"redemption_detail":redemption_detail,
        "campaign_types":campaign_types,"quality":pd.DataFrame(quality),
        "pca_variance":pca.explained_variance_ratio_}

# ── Sidebar and data acquisition ─────────────────────────────────────────────
st.sidebar.markdown("<div class='brand'>RETAIL PROMOTION INTELLIGENCE</div>",unsafe_allow_html=True)
st.sidebar.markdown("## Membongkar Anatomi Promo Ritel")
page = st.sidebar.radio("NAVIGASI",["Overview","Promo & Transaction","Shopping Time",
    "Household Segmentation","Coupon Redemption","Prediction Lab","Campaign & Promotion","Data Quality"])
st.sidebar.divider()
st.sidebar.markdown("**Sumber data**")
st.sidebar.caption("Letakkan 7 file Excel di folder yang sama dengan streamlit_app.py (repository root), atau unggah semuanya di bawah.")
uploads = st.sidebar.file_uploader("Upload 7 file Excel",type=["xlsx"],accept_multiple_files=True)
uploaded_map = {normalize_upload_name(f.name):f.getvalue() for f in uploads} if uploads else {}
payloads, missing = [], []
for key, filename in FILES.items():
    stem = Path(filename).stem
    data_bytes = None
    if stem in uploaded_map:
        data_bytes = uploaded_map[stem]
    if data_bytes is None:
        data_bytes = find_local_file(filename)
    if data_bytes is None:
        missing.append(filename)
    else:
        payloads.append((key,data_bytes))

if missing:
    hero("DATA CONNECTION","Hubungkan tujuh dataset Excel","Dashboard akan memproses data sesuai alur notebook setelah seluruh file tersedia.")
    st.error("File berikut belum ditemukan: " + ", ".join(missing))
    st.markdown("**Nama file yang diharapkan:**")
    for f in FILES.values():
        st.write("•",f)
    st.info("Upload ketujuh file melalui panel kiri, atau letakkan file dengan nama tersebut di root repository GitHub.")
    st.stop()

with st.spinner("Membaca dataset, melakukan cleaning, merge, clustering, dan melatih model..."):
    try:
        d = build_analysis(tuple(payloads))
    except Exception as e:
        st.error(f"Data belum dapat diproses: {e}")
        st.exception(e)
        st.stop()

eda = d["eda"]
# Shared interactive filters for transaction-based pages.
st.sidebar.divider()
date_min, date_max = eda.transaction_timestamp.min().date(), eda.transaction_timestamp.max().date()
date_range = st.sidebar.date_input("Rentang tanggal transaksi",value=(date_min,date_max),
                                   min_value=date_min,max_value=date_max)
store_options = sorted(eda.store_id.dropna().unique().tolist())
selected_stores = st.sidebar.multiselect("Store",store_options,default=[])
day_filter = st.sidebar.multiselect("Hari transaksi",DAY_ORDER,default=DAY_ORDER)
if isinstance(date_range,tuple) and len(date_range)==2:
    start_date,end_date = date_range
else:
    start_date,end_date = date_min,date_max
filtered = eda[(eda.transaction_timestamp.dt.date>=start_date)&
               (eda.transaction_timestamp.dt.date<=end_date)&
               (eda.day_name.isin(day_filter))]
if selected_stores:
    filtered = filtered[filtered.store_id.isin(selected_stores)]
st.sidebar.caption(f"{len(filtered):,} transaksi sesuai filter aktif")
st.sidebar.divider()
st.sidebar.caption("Final Project ADS · Kelompok 12")

# ── Pages ────────────────────────────────────────────────────────────────────
if page == "Overview":
    hero("FINAL PROJECT · ANALISIS DATA STATISTIK","Membongkar Anatomi Promo Ritel",
         "Karakteristik pembeli sensitif kupon vs. diskon reguler, pola waktu belanja, dan prediksi penukaran kupon.")
    total=len(filtered)
    households=filtered.household_id.nunique()
    retail_rate=filtered.has_retail_disc.mean()*100 if total else 0
    coupon_rate=filtered.has_coupon_disc.mean()*100 if total else 0
    cols=st.columns(4)
    with cols[0]: kpi("TRANSAKSI TERFILTER",f"{total:,}","Setelah merge transaksi-demografi")
    with cols[1]: kpi("HOUSEHOLD",f"{households:,}","Rumah tangga pada filter aktif")
    with cols[2]: kpi("RETAIL DISCOUNT",f"{retail_rate:.2f}%","Proporsi transaksi dengan diskon ritel")
    with cols[3]: kpi("COUPON DISCOUNT",f"{coupon_rate:.2f}%","Proporsi transaksi dengan diskon kupon")
    section("Perbandingan mekanisme diskon","Retail discount muncul jauh lebih sering dibanding coupon discount.")
    a,b=st.columns([1.1,1])
    with a:
        usage=pd.DataFrame({"Jenis":["Retail Discount","Coupon Discount"],
            "Transactions":[filtered.has_retail_disc.sum(),filtered.has_coupon_disc.sum()]})
        fig=px.bar(usage,x="Jenis",y="Transactions",text_auto=",",color="Jenis",
            color_discrete_map={"Retail Discount":NAVY,"Coupon Discount":SLATE})
        fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Jumlah transaksi")
        style_fig(fig,300)
    with b:
        st.markdown(f"<div class='insight'><b>Hasil keseluruhan notebook</b><br>Retail discount tercatat pada 21.145 transaksi (50,11%), sedangkan coupon discount pada 791 transaksi (1,87%).</div>",unsafe_allow_html=True)
        st.markdown(f"<div class='note'><b>Basis analisis</b><br>{len(eda):,} transaksi hasil inner join dengan demografi dari {d['tx'].household_id.nunique():,} household pada data transaksi. Segmentasi dan model menggunakan {len(d['household']):,} household.</div>",unsafe_allow_html=True)
    section("Aktivitas transaksi","Grafik mengikuti filter tanggal, store, dan hari pada sidebar.")
    a,b=st.columns(2)
    with a:
        dd=filtered.groupby("day_name").size().reindex(DAY_ORDER).reset_index(name="transactions")
        fig=px.bar(dd,x="day_name",y="transactions",text_auto=",",color="transactions",
                   color_continuous_scale=["#DCE2EA",NAVY])
        fig.update_layout(coloraxis_showscale=False,xaxis_title="",yaxis_title="Transaksi")
        style_fig(fig,300)
    with b:
        hh=filtered.groupby(filtered.transaction_timestamp.dt.hour).size().reindex(range(24),fill_value=0).reset_index()
        hh.columns=["hour","transactions"]
        fig=go.Figure(go.Scatter(x=hh.hour,y=hh.transactions,mode="lines+markers",
            line=dict(color=NAVY,width=3),fill="tozeroy",fillcolor="rgba(64,83,111,.10)"))
        fig.update_layout(xaxis_title="Jam transaksi",yaxis_title="Transaksi",xaxis=dict(dtick=2))
        style_fig(fig,300)
    section("Alur analisis")
    steps=st.columns(4)
    for c,title,desc in zip(steps,["01 · Preparation","02 · EDA","03 · Segmentation","04 · Prediction"],
        ["Cleaning dan penggabungan tujuh tabel","Pola promo, transaksi, waktu belanja","K-Means, PCA, Chi-Square","Logistic Regression, Decision Tree, Random Forest"]):
        with c:
            st.markdown(f"<div class='kpi'><div class='kpi-label'>{title}</div><div style='font-size:12px;color:{MUTED};margin-top:9px'>{desc}</div></div>",unsafe_allow_html=True)

elif page == "Promo & Transaction":
    hero("01 · PROMOTION MIX","Promo & Transaction","Menganalisis frekuensi, kombinasi, dan kontribusi nilai diskon reguler maupun kupon.")
    n=len(filtered)
    c=st.columns(3)
    with c[0]: kpi("TRANSAKSI",f"{n:,}","Sesuai filter sidebar")
    with c[1]: kpi("RETAIL DISCOUNT",f"{filtered.has_retail_disc.mean()*100:.2f}%" if n else "0%","Rate pada transaksi terfilter")
    with c[2]: kpi("COUPON DISCOUNT",f"{filtered.has_coupon_disc.mean()*100:.2f}%" if n else "0%","Rate pada transaksi terfilter")
    section("Komposisi kategori diskon","Dihitung ulang dari transaksi yang lolos filter.")
    cat=filtered.discount_category.value_counts().rename_axis("Category").reset_index(name="Transactions")
    cat["Share"]=cat.Transactions/max(n,1)*100
    a,b=st.columns(2)
    with a:
        fig=px.bar(cat.sort_values("Transactions"),x="Transactions",y="Category",orientation="h",
                   text=cat.sort_values("Transactions").Transactions.map(lambda x:f"{x:,}"),
                   color="Category",color_discrete_map={"No Discount":SLATE,"Retail Only":NAVY,
                   "Retail + Coupon":BLUE,"Coupon Only":"#8795A8"})
        fig.update_layout(showlegend=False,xaxis_title="Jumlah transaksi",yaxis_title="")
        style_fig(fig,330)
    with b:
        fig=px.pie(cat,names="Category",values="Transactions",hole=.62,
            color="Category",color_discrete_map={"No Discount":SLATE,"Retail Only":NAVY,
            "Retail + Coupon":BLUE,"Coupon Only":"#8795A8"})
        fig.update_traces(textinfo="label+percent")
        style_fig(fig,330)
    section("Nilai diskon keseluruhan","Nilai absolut diskon dari hasil EDA seluruh data (tidak dipotong filter tanggal).")
    dv=d["discount_values"]
    a,b=st.columns([1,1])
    with a:
        fig=px.bar(dv,x="Jenis",y="Total Discount",text=dv["Total Discount"].map(lambda x:f"{x:,.2f}"),
                   color="Jenis",color_discrete_map={"Retail Discount":NAVY,"Coupon Discount":SLATE})
        fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Total nilai diskon")
        style_fig(fig,300)
    with b:
        total_discount=dv["Total Discount"].sum()
        retail_share=dv.loc[dv.Jenis=="Retail Discount","Total Discount"].iloc[0]/total_discount*100
        st.markdown(f"<div class='insight'><b>{retail_share:.2f}% total nilai diskon berasal dari retail discount.</b><br>Retail discount: {dv.iloc[0]['Total Discount']:,.2f}; coupon discount: {dv.iloc[1]['Total Discount']:,.2f}.</div>",unsafe_allow_html=True)
        st.dataframe(dv.style.format({"Total Discount":"{:,.2f}","Average Discount":"{:,.2f}","Median Discount":"{:,.2f}"}),use_container_width=True,hide_index=True)
    section("Eksplorasi nilai penjualan")
    if "sales_value" in filtered:
        lo=float(filtered.sales_value.quantile(.01)); hi=float(filtered.sales_value.quantile(.99))
        if lo < hi:
            bounds=st.slider("Rentang sales_value (persentil 1–99)",lo,hi,(lo,hi))
            sample=filtered[filtered.sales_value.between(bounds[0],bounds[1])]
            fig=px.histogram(sample,x="sales_value",nbins=45,color_discrete_sequence=[NAVY])
            fig.update_layout(xaxis_title="Sales value",yaxis_title="Jumlah baris")
            style_fig(fig,280)

elif page == "Shopping Time":
    hero("02 · TIME INTELLIGENCE","Shopping Time","Membaca ritme transaksi berdasarkan hari dan jam serta membedakan volume belanja dari coupon usage rate.")
    section("Transaksi dan coupon rate per jam","Filter tanggal, hari, dan store berlaku dari sidebar.")
    hourly=filtered.groupby(filtered.transaction_timestamp.dt.hour).agg(
        transactions=("household_id","size"),coupon_transactions=("has_coupon_disc","sum"),
        coupon_rate=("has_coupon_disc","mean")).reindex(range(24),fill_value=0).reset_index()
    hourly.columns=["hour","transactions","coupon_transactions","coupon_rate"]
    hourly.coupon_rate*=100
    fig=go.Figure()
    fig.add_bar(x=hourly.hour,y=hourly.transactions,name="Jumlah transaksi",marker_color="#C7CFD9")
    fig.add_scatter(x=hourly.hour,y=hourly.coupon_rate,name="Coupon rate (%)",mode="lines+markers",
                    yaxis="y2",line=dict(color=NAVY,width=3),marker=dict(size=7))
    fig.update_layout(xaxis=dict(title="Jam",dtick=1),yaxis=dict(title="Jumlah transaksi"),
        yaxis2=dict(title="Coupon rate (%)",overlaying="y",side="right",showgrid=False))
    style_fig(fig,410)
    chosen_hour=st.slider("Pilih jam untuk diperiksa",0,23,12)
    row=hourly.loc[hourly.hour==chosen_hour].iloc[0]
    c=st.columns(3)
    with c[0]: kpi("TRANSAKSI",f"{int(row.transactions):,}",f"Pukul {chosen_hour:02d}.00")
    with c[1]: kpi("TRANSAKSI KUPON",f"{int(row.coupon_transactions):,}","Pada jam terpilih")
    with c[2]: kpi("COUPON RATE",f"{row.coupon_rate:.2f}%","Proporsi pada jam terpilih")
    section("Coupon usage rate berdasarkan hari")
    daily=filtered.groupby("day_name").agg(transactions=("household_id","size"),
        coupon_transactions=("has_coupon_disc","sum"),coupon_rate=("has_coupon_disc","mean")).reindex(DAY_ORDER).reset_index()
    daily.coupon_rate*=100
    fig=px.bar(daily,x="day_name",y="coupon_rate",text=daily.coupon_rate.map(lambda x:f"{x:.2f}%"),
        color="coupon_rate",color_continuous_scale=["#DCE2EA",NAVY])
    fig.update_layout(coloraxis_showscale=False,xaxis_title="",yaxis_title="Coupon usage rate (%)")
    fig.update_traces(textposition="outside")
    style_fig(fig,320)
    section("Weekday vs weekend")
    filtered["period"]=np.where(filtered.is_weekend.eq(1),"Weekend","Weekday")
    wd=filtered.groupby("period").size().reindex(["Weekday","Weekend"],fill_value=0).reset_index(name="transactions")
    fig=px.pie(wd,names="period",values="transactions",hole=.62,
        color="period",color_discrete_map={"Weekday":SLATE,"Weekend":NAVY})
    fig.update_traces(textinfo="label+percent")
    style_fig(fig,290)
    st.markdown("<div class='note'><b>Catatan interpretasi notebook:</b> coupon rate 04.00 sebesar 3,85% berasal dari hanya 1 transaksi kupon dari 26 transaksi. Nilai ini perlu dibaca bersama ukuran sampel, bukan langsung dianggap waktu terbaik untuk promosi.</div>",unsafe_allow_html=True)

elif page == "Household Segmentation":
    hero("03 · CUSTOMER SEGMENTATION","Household Segmentation","K-Means membentuk tiga kelompok household berdasarkan perilaku belanja, penggunaan diskon, paparan kampanye, dan demografi.")
    house=d["household"]
    prof=d["redemption_profile"]
    cols=st.columns(3)
    for i,row in prof.iterrows():
        with cols[i]:
            kpi(f"CLUSTER {int(row.cluster)}",f"{int(row.total_household)} household",
                f"Redemption rate {row.redemption_rate:.2f}%")
    section("Peta cluster menggunakan PCA","Setiap titik mewakili satu household; PCA mereduksi 12 fitur menjadi dua komponen utama.")
    fig=px.scatter(house,x="PC1",y="PC2",color=house.cluster.astype(str),
        color_discrete_map={"0":SLATE,"1":BLUE,"2":NAVY},
        hover_data=["household_id","total_baskets","coupon_discount_rate","campaign_count"],
        labels={"color":"Cluster"})
    fig.update_layout(xaxis_title=f"PC1 ({d['pca_variance'][0]*100:.1f}%)",
                      yaxis_title=f"PC2 ({d['pca_variance'][1]*100:.1f}%)")
    style_fig(fig,430)
    section("Redemption rate per cluster")
    fig=px.bar(prof,x=prof.cluster.astype(str),y="redemption_rate",
        text=prof.redemption_rate.map(lambda x:f"{x:.2f}%"),
        color=prof.cluster.astype(str),color_discrete_map={"0":SLATE,"1":BLUE,"2":NAVY})
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,xaxis_title="Cluster",yaxis_title="Household redemption rate (%)",yaxis_range=[0,70])
    style_fig(fig,320)
    selected_cluster=st.selectbox("Pilih cluster untuk melihat profil",sorted(house.cluster.unique().tolist()))
    selected=house[house.cluster==selected_cluster]
    st.markdown(f"<div class='insight'><b>Cluster {selected_cluster}</b> memiliki {len(selected)} household. Rata-rata coupon discount rate {selected.coupon_discount_rate.mean()*100:.2f}% dan redemption rate {prof.loc[prof.cluster.eq(selected_cluster),'redemption_rate'].iloc[0]:.2f}%.</div>",unsafe_allow_html=True)
    section("Bandingkan karakteristik cluster")
    metric=st.selectbox("Pilih variabel",d["features"],index=3)
    cp=d["cluster_profile"]
    fig=px.bar(cp,x=cp.cluster.astype(str),y=metric,text=cp[metric].map(lambda x:f"{x:,.2f}"),
        color=cp.cluster.astype(str),color_discrete_map={"0":SLATE,"1":BLUE,"2":NAVY})
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,xaxis_title="Cluster",yaxis_title=metric)
    style_fig(fig,320)
    section("Heatmap profil terstandarisasi (Z-score)")
    z=d["profile_z"].set_index("cluster")
    z.columns=[c.replace("_"," ") for c in z.columns]
    fig=px.imshow(z,text_auto=".2f",aspect="auto",
        color_continuous_scale=["#E8EDF3","#FFFFFF",NAVY],zmin=-2,zmax=2)
    fig.update_layout(coloraxis_colorbar_title="Z-score",xaxis_title="",yaxis_title="Cluster")
    style_fig(fig,420)
    st.markdown(f"<div class='note'><b>Uji asosiasi:</b> Chi-Square = {d['chi2']:.3f}; df = {d['dof']}; p-value = {d['p_value']:.3e}; Cramér's V = {d['cramers_v']:.2f}. Hasil menunjukkan asosiasi antara cluster dan redemption, bukan hubungan sebab-akibat.</div>",unsafe_allow_html=True)

elif page == "Coupon Redemption":
    hero("04 · REDEMPTION BEHAVIOR","Coupon Redemption","Menggali pola penukaran kupon pada level household, kupon, dan kampanye.")
    red=d["red"]
    rd=d["redemption_detail"]
    hh_unique=red.household_id.nunique()
    c=st.columns(4)
    with c[0]: kpi("TOTAL REDEMPTIONS",f"{len(red):,}","Catatan penukaran")
    with c[1]: kpi("HOUSEHOLD PENUKAR",f"{hh_unique:,}","Seluruh data redemption")
    with c[2]: kpi("KUPON UNIK",f"{red.coupon_upc.nunique():,}","Coupon UPC")
    with c[3]: kpi("CAMPAIGN UNIK",f"{red.campaign_id.nunique():,}","Campaign ID")
    section("Penukaran per tipe kampanye")
    if "campaign_type" in rd.columns:
        typ=rd.groupby("campaign_type").agg(redemptions=("household_id","size"),
            households=("household_id","nunique")).reset_index()
        fig=px.bar(typ,x="campaign_type",y="redemptions",text_auto=",",
            color="campaign_type",color_discrete_sequence=[NAVY,BLUE,SLATE])
        fig.update_layout(showlegend=False,xaxis_title="Tipe kampanye",yaxis_title="Jumlah redemption")
        style_fig(fig,310)
    else:
        st.info("Informasi campaign type tidak tersedia pada hasil join.")
    section("Tren penukaran berdasarkan tanggal")
    redtrend=rd.copy()
    redtrend["redemption_date"]=pd.to_datetime(redtrend["redemption_date"],errors="coerce")
    trend=redtrend.dropna(subset=["redemption_date"]).groupby(redtrend["redemption_date"].dt.to_period("M").astype(str)).size().reset_index(name="redemptions")
    trend.columns=["month","redemptions"]
    fig=px.line(trend,x="month",y="redemptions",markers=True)
    fig.update_traces(line_color=NAVY,line_width=3)
    fig.update_layout(xaxis_title="Bulan",yaxis_title="Jumlah redemption")
    style_fig(fig,320)
    section("Top campaign berdasarkan redemption")
    top=rd.groupby("campaign_id").size().sort_values(ascending=False).head(10).reset_index(name="redemptions")
    top["campaign_id"]=top.campaign_id.astype(str)
    fig=px.bar(top.sort_values("redemptions"),x="redemptions",y="campaign_id",orientation="h",
               text_auto=True,color_discrete_sequence=[NAVY])
    fig.update_layout(xaxis_title="Redemptions",yaxis_title="Campaign ID")
    style_fig(fig,320)
    section("Detail data redemption")
    st.dataframe(rd.head(500),use_container_width=True,hide_index=True)
    st.caption("Tabel menampilkan maksimal 500 baris pertama; data lengkap diproses di backend.")

elif page == "Prediction Lab":
    hero("05 · CLASSIFICATION","Prediction Lab","Memprediksi kecenderungan household melakukan coupon redemption menggunakan 12 fitur dan tiga algoritma klasifikasi.")
    metrics=d["model_metrics"]
    c=st.columns(3)
    with c[0]: kpi("OBSERVASI MODEL",f"{len(d['household']):,}","Household")
    with c[1]: kpi("TRAIN / TEST","640 / 161","80% training · 20% testing")
    with c[2]: kpi("HOUSEHOLD REDEMPTION",f"{int(d['cluster_redemption'].has_redemption.sum())}","Pada 801 household")
    section("Perbandingan performa model","Hasil dihitung ulang dari notebook: stratified split, test_size 20%, random_state 42.")
    metric=st.selectbox("Metrik evaluasi",["Accuracy","Precision","Recall","F1-score","ROC-AUC"],index=4)
    fig=px.bar(metrics,x="Model",y=metric,text=metrics[metric].map(lambda x:f"{x:.3f}"),
        color="Model",color_discrete_map={"Logistic Regression":SLATE,"Decision Tree":BLUE,"Random Forest":NAVY})
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,yaxis_title=metric,yaxis_range=[0,1])
    style_fig(fig,330)
    st.dataframe(metrics.style.format({m:"{:.3f}" for m in ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]}),
                 use_container_width=True,hide_index=True)
    section("Feature importance · Random Forest")
    topn=st.slider("Jumlah fitur",4,12,8)
    imp=d["feature_importance"].head(topn).sort_values("Importance")
    fig=px.bar(imp,x="Importance",y="Feature",orientation="h",
        text=imp.Importance.map(lambda x:f"{x:.4f}"),color_discrete_sequence=[NAVY])
    fig.update_layout(xaxis_title="Feature importance",yaxis_title="")
    style_fig(fig,370)
    section("Confusion matrix · Random Forest")
    cm=d["confusion_matrix"]
    fig=px.imshow(cm,x=["Prediksi: Tidak","Prediksi: Ya"],y=["Aktual: Tidak","Aktual: Ya"],
        text_auto=True,color_continuous_scale=["#EEF1F5",NAVY],aspect="auto")
    fig.update_layout(coloraxis_showscale=False,xaxis_title="",yaxis_title="")
    style_fig(fig,290)
    section("ROC curve · Random Forest")
    fig=go.Figure()
    fig.add_scatter(x=d["roc_fpr"],y=d["roc_tpr"],mode="lines",
        name=f"Random Forest (AUC {metrics.loc[metrics.Model.eq('Random Forest'),'ROC-AUC'].iloc[0]:.3f})",
        line=dict(color=NAVY,width=3))
    fig.add_scatter(x=[0,1],y=[0,1],mode="lines",name="Random guess",
        line=dict(color=SLATE,dash="dash"))
    fig.update_layout(xaxis_title="False Positive Rate",yaxis_title="True Positive Rate")
    style_fig(fig,330)
    st.markdown("<div class='insight'><b>Interpretasi:</b> Random Forest memiliki ROC-AUC tertinggi pada hasil eksperimen ini. Namun recall kelas redemption tetap perlu diperhatikan karena sebagian household yang benar-benar menukarkan kupon belum terdeteksi model.</div>",unsafe_allow_html=True)

elif page == "Campaign & Promotion":
    hero("06 · CAMPAIGN ECOSYSTEM","Campaign & Promotion","Menghubungkan household dengan kampanye, memeriksa tipe kampanye, dan melihat kecocokan transaksi dengan tabel promosi produk-toko-minggu.")
    camp_detail=d["campaign_detail"]
    typ=d["campaign_types"]
    c=st.columns(3)
    with c[0]: kpi("CAMPAIGN",f"{d['camp_desc'].campaign_id.nunique():,}","Campaign descriptions")
    with c[1]: kpi("HOUSEHOLD ASSIGNMENTS",f"{len(d['campaigns']):,}","Baris relasi household-campaign")
    with c[2]: kpi("PROMOTION RECORDS",f"{len(d['promo']):,}","Display / mailer per product-store-week")
    section("Distribusi tipe kampanye")
    fig=px.bar(typ,x="campaign_type",y="campaign_count",text_auto=True,
        color="campaign_type",color_discrete_sequence=[NAVY,BLUE,SLATE])
    fig.update_layout(showlegend=False,xaxis_title="Tipe campaign",yaxis_title="Jumlah campaign")
    style_fig(fig,300)
    section("Periode kampanye")
    period=d["camp_desc"].copy()
    period["start_date"]=pd.to_datetime(period.start_date)
    period["end_date"]=pd.to_datetime(period.end_date)
    period=period.sort_values("start_date")
    fig=px.timeline(period,x_start="start_date",x_end="end_date",y="campaign_id",color="campaign_type",
        color_discrete_sequence=[NAVY,BLUE,SLATE])
    fig.update_layout(xaxis_title="Periode",yaxis_title="Campaign ID",yaxis=dict(autorange="reversed"))
    style_fig(fig,480)
    section("Kecocokan transaksi dengan tabel promotions")
    promo_count=int(d["eda"].has_promotion_record.sum())
    st.markdown(f"<div class='insight'><b>{promo_count:,} dari {len(d['eda']):,} transaksi</b> cocok dengan kunci product_id + store_id + week pada tabel promotions.</div>",unsafe_allow_html=True)
    loc=d["eda"].loc[d["eda"].has_promotion_record.eq(1)]
    if len(loc):
        a,b=st.columns(2)
        with a:
            display=loc.display_location.fillna("Unknown").value_counts().rename_axis("Display location").reset_index(name="Transactions")
            fig=px.bar(display,x="Display location",y="Transactions",text_auto=True,color_discrete_sequence=[NAVY])
            style_fig(fig,300)
        with b:
            mailer=loc.mailer_location.fillna("Unknown").value_counts().rename_axis("Mailer location").reset_index(name="Transactions")
            fig=px.bar(mailer,x="Mailer location",y="Transactions",text_auto=True,color_discrete_sequence=[BLUE])
            style_fig(fig,300)
    else:
        st.info("Tidak ada transaksi yang cocok dengan key promotions pada data yang diproses.")

elif page == "Data Quality":
    hero("07 · DATA GOVERNANCE","Data Quality & Preprocessing","Ringkasan kualitas tujuh tabel sumber, dampak pembersihan, dan validasi dataset analisis.")
    quality=d["quality"]
    st.dataframe(quality,use_container_width=True,hide_index=True)
    section("Struktur data sumber")
    names=list(d["raw"].keys())
    cols=st.columns(4)
    for i,name in enumerate(names):
        with cols[i%4]:
            frame=d["raw"][name]
            kpi(name.replace("_"," ").upper(),f"{len(frame):,} rows",f"{frame.shape[1]} columns")
    section("Validasi hasil merge")
    merged=d["eda"]
    c=st.columns(4)
    with c[0]: kpi("TRANSAKSI HASIL MERGE",f"{len(merged):,}","Inner join transaction-demographic")
    with c[1]: kpi("HOUSEHOLD",f"{merged.household_id.nunique():,}","Unique household")
    with c[2]: kpi("DUPLIKASI",f"{merged.duplicated().sum():,}","Baris identik setelah merge")
    with c[3]: kpi("MISSING KATEGORI",f"{int(merged[['home_ownership','marital_status']].isna().sum().sum()):,}","Dua kategori diisi Unknown")
    section("Missing values setelah preprocessing")
    miss=merged.isna().sum().rename("Missing cells").reset_index()
    miss.columns=["Column","Missing cells"]
    miss=miss[miss["Missing cells"]>0]
    if miss.empty:
        st.success("Tidak ada missing value pada dataset transaksi-demografi setelah preprocessing.")
    else:
        st.dataframe(miss,use_container_width=True,hide_index=True)
    section("Preview dataset analisis")
    st.dataframe(merged.head(100),use_container_width=True,hide_index=True)
    st.download_button("Download clean dataset (CSV)",merged.to_csv(index=False).encode("utf-8"),
        file_name="clean_retail_dataset.csv",mime="text/csv")

st.caption("Retail Promotion Intelligence · Final Project Analisis Data Statistik · Kelompok 12")
