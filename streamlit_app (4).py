import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve)
from scipy.stats import chi2_contingency

# =============================================================================
# INSIGHT RITEL | Semua data dibaca langsung dari file Excel di repository.
# Tidak ada uploader yang perlu digunakan oleh pengunjung dashboard.
# =============================================================================
st.set_page_config(page_title="Insight Ritel | Promo & Perilaku Belanja",
                   page_icon="🛒", layout="wide", initial_sidebar_state="expanded")

NAVY = "#203A63"
NAVY2 = "#3D567B"
BLUE = "#8EA5C5"
PALE = "#EAF0F7"
GREY = "#AAB4C2"
INK = "#243247"
MUTED = "#6D7888"
BG = "#F4F6F9"
WHITE = "#FFFFFF"
LINE = "#E3E8EF"
GREEN = "#648778"
ORANGE = "#C28B55"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif}}
.stApp{{background:{BG};color:{INK}}}
.block-container{{max-width:1500px;padding-top:1.35rem;padding-bottom:3rem}}
[data-testid="stSidebar"]{{background:#EDF1F6;border-right:1px solid {LINE}}}
[data-testid="stSidebar"] *{{color:{INK}}}
.brand{{font-family:Manrope,sans-serif;font-size:19px;font-weight:800;color:{NAVY};line-height:1.1}}
.brand-sub{{font-size:11px;color:{MUTED};margin-top:4px}}
.hero{{background:{WHITE};border:1px solid {LINE};border-radius:18px;padding:25px 28px;margin-bottom:17px;box-shadow:0 3px 14px rgba(32,58,99,.035)}}
.eyebrow{{font-size:10px;letter-spacing:1.8px;font-weight:800;color:{NAVY2};text-transform:uppercase}}
.hero h1{{font-family:Manrope,sans-serif;color:{NAVY};font-size:29px;font-weight:800;line-height:1.2;margin:8px 0}}
.hero p{{color:{MUTED};font-size:14px;margin:0;max-width:950px}}
.kpi{{background:{WHITE};border:1px solid {LINE};border-radius:15px;padding:17px 18px;min-height:120px;box-shadow:0 2px 10px rgba(32,58,99,.025)}}
.kpi-label{{font-size:10px;letter-spacing:1px;text-transform:uppercase;font-weight:700;color:{MUTED}}}
.kpi-value{{font-family:Manrope,sans-serif;color:{NAVY};font-size:27px;font-weight:800;margin-top:8px}}
.kpi-note{{font-size:11px;color:{MUTED};margin-top:3px;line-height:1.4}}
.section-title{{font-family:Manrope,sans-serif;color:{NAVY};font-size:19px;font-weight:800;margin:20px 0 3px}}
.section-sub{{color:{MUTED};font-size:12px;margin-bottom:11px}}
.insight{{background:#EDF2F8;border:1px solid #DCE5F0;border-left:4px solid {NAVY2};border-radius:11px;padding:13px 15px;margin:7px 0 13px;font-size:13px;line-height:1.55;color:{INK}}}
.softnote{{background:#F8F9FB;border:1px solid {LINE};border-radius:11px;padding:12px 14px;color:{MUTED};font-size:12px;line-height:1.55;margin:7px 0 13px}}
div[data-testid="stMetric"]{{background:{WHITE};border:1px solid {LINE};border-radius:12px;padding:13px}}
.stTabs [data-baseweb="tab"]{{background:{WHITE};border:1px solid {LINE};border-radius:8px 8px 0 0}}
.stButton button{{border-radius:9px}}
hr{{border-color:{LINE}}}
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
FILES = {
    "transactions": "transactions_sample.xlsx",
    "demographics": "demographics.xlsx",
    "campaigns": "campaigns.xlsx",
    "campaign_desc": "campaign_descriptions.xlsx",
    "coupons": "coupons.xlsx",
    "redemptions": "coupon_redemptions.xlsx",
    "promotions": "promotions_sample.xlsx",
}
DAY_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
DAY_ID = dict(zip(DAY_ORDER,["Senin","Selasa","Rabu","Kamis","Jumat","Sabtu","Minggu"]))
DAY_EN = dict(zip(DAY_ORDER,["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]))
FEATURES = ["total_baskets","total_quantity","avg_sales","product_diversity",
            "retail_discount_rate","coupon_discount_rate","weekend_rate",
            "campaign_count","age","income","household_size","kids_count"]
AGE_MAP = {"19-24":21.5,"25-34":29.5,"35-44":39.5,"45-54":49.5,"55-64":59.5,"65+":65}
INCOME_MAP = {"Under 15K":7.5,"15-24K":19.5,"25-34K":29.5,"35-49K":42,
              "50-74K":62,"75-99K":87,"100-124K":112,"125-149K":137,
              "150-174K":162,"175-199K":187,"200-249K":224.5,"250K+":250}
SIZE_MAP = {"1":1,"2":2,"3":3,"4":4,"5+":5}
KIDS_MAP = {"0":0,"1":1,"2":2,"3+":3}

def find_file(expected):
    p = ROOT / expected
    if p.exists(): return p
    # Accept case-insensitive exact basename, but do not silently select sample variants.
    matches = [x for x in ROOT.iterdir() if x.is_file() and x.name.lower() == expected.lower()]
    return matches[0] if matches else None

@st.cache_data(show_spinner="Membaca dan menyiapkan data dari repository…")
def load_and_prepare(root_string):
    root = Path(root_string)
    missing = [name for name in FILES.values() if not (root/name).exists()]
    if missing:
        raise FileNotFoundError("File berikut belum ada di repository: " + ", ".join(missing))
    tx_raw = pd.read_excel(root/FILES["transactions"])
    demo_raw = pd.read_excel(root/FILES["demographics"])
    camp_raw = pd.read_excel(root/FILES["campaigns"])
    camp_desc_raw = pd.read_excel(root/FILES["campaign_desc"])
    coupons_raw = pd.read_excel(root/FILES["coupons"])
    red_raw = pd.read_excel(root/FILES["redemptions"])
    promo_raw = pd.read_excel(root/FILES["promotions"])
    raw_tables = [("Transaksi",tx_raw),("Demografi",demo_raw),("Keikutsertaan kampanye",camp_raw),
                  ("Deskripsi kampanye",camp_desc_raw),("Kupon",coupons_raw),
                  ("Penukaran kupon",red_raw),("Penempatan promosi",promo_raw)]
    quality = [{"Data":label,"Baris setelah pembersihan":len(df.drop_duplicates()),
                "Duplikat awal":int(df.duplicated().sum()),"Nilai kosong":int(df.isna().sum().sum())}
               for label,df in raw_tables]
    tx = tx_raw.drop_duplicates()
    demo = demo_raw.drop_duplicates()
    camp = camp_raw.drop_duplicates()
    camp_desc = camp_desc_raw.drop_duplicates()
    coupons = coupons_raw.drop_duplicates()
    red = red_raw.drop_duplicates()
    promo = promo_raw.drop_duplicates()

    demo["home_ownership"] = demo["home_ownership"].fillna("Tidak diketahui")
    demo["marital_status"] = demo["marital_status"].fillna("Tidak diketahui")
    tx["transaction_timestamp"] = pd.to_datetime(tx["transaction_timestamp"], errors="coerce")
    tx = tx.dropna(subset=["transaction_timestamp"])

    # Replikasi alur notebook: transaksi digabung ke 801 household yang punya demografi lengkap.
    tx_demo = tx.merge(demo, on="household_id", how="inner")
    tx_demo["tx_hour"] = tx_demo["transaction_timestamp"].dt.hour
    tx_demo["tx_dow"] = tx_demo["transaction_timestamp"].dt.dayofweek
    tx_demo["day_name"] = tx_demo["transaction_timestamp"].dt.day_name()
    tx_demo["is_weekend"] = tx_demo["tx_dow"].isin([5,6]).astype(int)
    tx_demo["is_peak_hour"] = tx_demo["tx_hour"].between(16,19).astype(int)
    tx_demo["has_retail_disc"] = (tx_demo["retail_disc"] != 0).astype(int)
    tx_demo["has_coupon_disc"] = ((tx_demo["coupon_disc"] != 0) | (tx_demo["coupon_match_disc"] != 0)).astype(int)
    tx_demo["abs_retail_disc"] = tx_demo["retail_disc"].abs()
    tx_demo["abs_coupon_disc"] = tx_demo["coupon_disc"].abs() + tx_demo["coupon_match_disc"].abs()
    tx_demo["total_discount"] = tx_demo["abs_retail_disc"] + tx_demo["abs_coupon_disc"]
    tx_demo["discount_category"] = np.select(
        [(tx_demo.has_retail_disc.eq(1)&tx_demo.has_coupon_disc.eq(1)),
         tx_demo.has_retail_disc.eq(1), tx_demo.has_coupon_disc.eq(1)],
        ["Diskon toko + kupon","Diskon toko saja","Kupon saja"], default="Tanpa diskon")
    # Household behavior features exactly as defined in notebook.
    tx0 = tx.copy()
    tx0["has_retail_disc"] = (tx0["retail_disc"] > 0).astype(int)
    tx0["has_coupon_disc"] = ((tx0["coupon_disc"] != 0)|(tx0["coupon_match_disc"] != 0)).astype(int)
    tx0["is_weekend"] = (tx0["transaction_timestamp"].dt.dayofweek >= 5).astype(int)
    hf = tx0.groupby("household_id").agg(
        total_baskets=("basket_id","nunique"), total_quantity=("quantity","sum"),
        avg_sales=("sales_value","mean"), product_diversity=("product_id","nunique"),
        retail_discount_rate=("has_retail_disc","mean"),
        coupon_discount_rate=("has_coupon_disc","mean"),
        weekend_rate=("is_weekend","mean")).reset_index()
    camp_count = camp.groupby("household_id")["campaign_id"].nunique().reset_index(name="campaign_count")
    hf = hf.merge(camp_count,on="household_id",how="left")
    hf["campaign_count"] = hf["campaign_count"].fillna(0)
    dn = demo[["household_id","age","income","household_size","kids_count"]].copy()
    for col in ["age","income","household_size","kids_count"]:
        dn[col] = dn[col].astype(str).str.strip()
    dn["age"] = dn["age"].map(AGE_MAP)
    dn["income"] = dn["income"].map(INCOME_MAP)
    dn["household_size"] = dn["household_size"].map(SIZE_MAP)
    dn["kids_count"] = dn["kids_count"].map(KIDS_MAP)
    hf = hf.merge(dn,on="household_id",how="inner")
    Xc = hf[FEATURES].copy()
    scaler = StandardScaler()
    Xscaled = scaler.fit_transform(Xc)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    hf["cluster"] = km.fit_predict(Xscaled)
    # Redemption flag at household level, matching notebook definition.
    red_hh = red[["household_id"]].drop_duplicates().assign(has_redemption=1)
    cr = hf[["household_id","cluster"]].merge(red_hh,on="household_id",how="left")
    cr["has_redemption"] = cr["has_redemption"].fillna(0).astype(int)
    hf = hf.merge(cr[["household_id","has_redemption"]],on="household_id",how="left")
    # Models: same split and estimator settings as notebook.
    model_data = hf[["household_id"]+FEATURES+["has_redemption"]].copy()
    X = model_data[FEATURES]
    y = model_data["has_redemption"]
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    models = {
      "Regresi Logistik": Pipeline([("scaler",StandardScaler()),
        ("model",LogisticRegression(random_state=42,class_weight="balanced",max_iter=1000))]),
      "Pohon Keputusan": DecisionTreeClassifier(random_state=42,class_weight="balanced",max_depth=5),
      "Random Forest": RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced",max_depth=8)
    }
    model_rows, fitted = [], {}
    for name, model in models.items():
        model.fit(Xtr,ytr)
        pred = model.predict(Xte)
        prob = model.predict_proba(Xte)[:,1]
        fitted[name] = (model,pred,prob)
        model_rows.append({"Model":name,"Akurasi":accuracy_score(yte,pred),
            "Ketepatan":precision_score(yte,pred,zero_division=0),
            "Menangkap_pelanggan":recall_score(yte,pred,zero_division=0),
            "F1":f1_score(yte,pred,zero_division=0),"ROC_AUC":roc_auc_score(yte,prob)})
    metrics = pd.DataFrame(model_rows)
    rf,pred_rf,prob_rf = fitted["Random Forest"]
    cm = confusion_matrix(yte,pred_rf,labels=[0,1])
    importance = pd.DataFrame({"Fitur":FEATURES,"Importance":rf.feature_importances_}).sort_values("Importance",ascending=False)
    # Extra tables
    return {"tx":tx_demo,"tx_all":tx,"demo":demo,"campaigns":camp,"campaign_desc":camp_desc,
            "coupons":coupons,"redemptions":red,"promotions":promo,"households":hf,
            "cluster_redemption":cr,"metrics":metrics,"models":fitted,"confusion":cm,
            "importance":importance,"quality":pd.DataFrame(quality),"X_test":Xte,"y_test":yte,
            "coupon_clean_rows":len(coupons),"coupon_raw_rows":116204,
            "transactions_raw":len(tx),"tx_demo_rows":len(tx_demo)}

def hero(kicker,title,desc):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{kicker}</div><h1>{title}</h1><p>{desc}</p></div>",unsafe_allow_html=True)
def section(title,sub=""):
    st.markdown(f"<div class='section-title'>{title}</div>",unsafe_allow_html=True)
    if sub: st.markdown(f"<div class='section-sub'>{sub}</div>",unsafe_allow_html=True)
def kpi(label,value,note=""):
    st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>",unsafe_allow_html=True)
def insight(title,body):
    st.markdown(f"<div class='insight'><b>{title}</b><br>{body}</div>",unsafe_allow_html=True)
def note(body):
    st.markdown(f"<div class='softnote'>{body}</div>",unsafe_allow_html=True)
def style_fig(fig,height=340):
    fig.update_layout(height=height,margin=dict(l=12,r=15,t=38,b=12),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor=WHITE,
        font=dict(family="DM Sans",color=INK),legend=dict(orientation="h",y=1.12,x=0),
        hoverlabel=dict(bgcolor=WHITE,font_color=INK))
    fig.update_xaxes(showgrid=False,linecolor=LINE,zeroline=False)
    fig.update_yaxes(gridcolor="#EDF0F4",zeroline=False)
    return fig
def show(fig,height=340):
    st.plotly_chart(style_fig(fig,height),use_container_width=True,config={"displayModeBar":False})
def pct(x): return f"{x:.2f}%"
def money(x): return f"{x:,.2f}"

# Sidebar / load
st.sidebar.markdown("<div class='brand'>INSIGHT RITEL</div><div class='brand-sub'>Promo & Perilaku Belanja</div>",unsafe_allow_html=True)
st.sidebar.markdown("---")
pages = ["Ringkasan","Pola Belanja","Jenis Promo","Pelanggan","Efektivitas Kupon","Prediksi","Tentang Data"]
page = st.sidebar.radio("MENU",pages,label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown("**Sumber data**")
st.sidebar.caption("Data dibaca otomatis dari 7 file Excel di repository GitHub. Pengunjung tidak perlu mengunggah file.")
try:
    D = load_and_prepare(str(ROOT))
except Exception as e:
    st.error("Dashboard belum dapat membaca seluruh data dari repository.")
    st.markdown("Pastikan tujuh file Excel berada satu folder dengan `streamlit_app.py`, dan nama file sama persis seperti daftar berikut:")
    for f in FILES.values(): st.code(f)
    st.exception(e)
    st.stop()

tx = D["tx"].copy()
# Global date and promo filters
st.sidebar.markdown("**Saring informasi**")
min_date = tx.transaction_timestamp.min().date()
max_date = tx.transaction_timestamp.max().date()
date_range = st.sidebar.date_input("Periode transaksi",value=(min_date,max_date),min_value=min_date,max_value=max_date)
if isinstance(date_range,(tuple,list)) and len(date_range)==2:
    start_date,end_date=date_range
else:
    start_date,end_date=min_date,max_date
day_choices = st.sidebar.multiselect("Hari belanja",["Senin","Selasa","Rabu","Kamis","Jumat","Sabtu","Minggu"],
                                     default=["Senin","Selasa","Rabu","Kamis","Jumat","Sabtu","Minggu"])
day_lookup={v:k for k,v in DAY_ID.items()}
chosen_days=[day_lookup[x] for x in day_choices]
promo_choices = st.sidebar.multiselect("Jenis potongan",["Diskon toko","Kupon"],default=["Diskon toko","Kupon"])
mask = tx.transaction_timestamp.dt.date.between(start_date,end_date) & tx.day_name.isin(chosen_days)
f = tx.loc[mask].copy()
if not promo_choices:
    f = f.iloc[0:0]
else:
    if "Diskon toko" not in promo_choices: f["has_retail_disc"]=0
    if "Kupon" not in promo_choices: f["has_coupon_disc"]=0
f["discount_category"] = np.select(
    [(f.has_retail_disc.eq(1)&f.has_coupon_disc.eq(1)),
     f.has_retail_disc.eq(1), f.has_coupon_disc.eq(1)],
    ["Diskon toko + kupon","Diskon toko saja","Kupon saja"], default="Tanpa diskon")
st.sidebar.caption(f"{len(f):,} baris transaksi dalam tampilan saat ini")
st.sidebar.markdown("---")
st.sidebar.caption("Analisis proyek ADS · Kelompok 12")

# Derived figures from filtered rows
n=len(f)
retail_n=int(f.has_retail_disc.sum()) if n else 0
coupon_n=int(f.has_coupon_disc.sum()) if n else 0
retail_rate=retail_n/n*100 if n else 0
coupon_rate=coupon_n/n*100 if n else 0
day_agg=(f.groupby("day_name").agg(transactions=("basket_id","size"),
          coupon=("has_coupon_disc","sum"),retail=("has_retail_disc","sum"))
          .reindex(DAY_ORDER).fillna(0).reset_index()) if n else pd.DataFrame(columns=["day_name","transactions","coupon","retail"])
day_agg["coupon_rate"]=np.where(day_agg.transactions>0,day_agg.coupon/day_agg.transactions*100,0)
hour_agg=(f.groupby("tx_hour").agg(transactions=("basket_id","size"),coupon=("has_coupon_disc","sum"))
          .reindex(range(24),fill_value=0).reset_index()) if n else pd.DataFrame({"tx_hour":range(24),"transactions":0,"coupon":0})
hour_agg["coupon_rate"]=np.where(hour_agg.transactions>0,hour_agg.coupon/hour_agg.transactions*100,0)

if page=="Ringkasan":
    hero("GAMBARAN BESAR","Apa yang terjadi dengan promo ritel?",
         "Lihat kebiasaan belanja pelanggan, promo yang paling sering digunakan, dan peluang untuk membuat promosi lebih tepat sasaran.")
    c=st.columns(4)
    with c[0]: kpi("TRANSAKSI DIANALISIS",f"{n:,}","Baris transaksi pada filter yang dipilih")
    with c[1]: kpi("PELANGGAN / RUMAH TANGGA",f'{f.household_id.nunique():,}' if n else "0","Rumah tangga unik dalam periode")
    with c[2]: kpi("TRANSAKSI DENGAN DISKON TOKO",pct(retail_rate),"Potongan harga langsung di toko")
    with c[3]: kpi("TRANSAKSI DENGAN KUPON",pct(coupon_rate),"Menggunakan kupon atau potongan kupon")
    section("Promo apa yang paling sering digunakan?","Bandingkan dua jenis potongan harga yang tercatat pada transaksi.")
    a,b=st.columns([1,1])
    with a:
        comp=pd.DataFrame({"Jenis":["Diskon langsung di toko","Kupon"],"Persentase":[retail_rate,coupon_rate]})
        fig=px.bar(comp,x="Persentase",y="Jenis",orientation="h",text=comp.Persentase.map(lambda v:f"{v:.2f}%"),
                   color="Jenis",color_discrete_map={"Diskon langsung di toko":NAVY,"Kupon":BLUE})
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig.update_layout(showlegend=False,xaxis_title="Bagian dari transaksi (%)",yaxis_title="",xaxis_range=[0,max(60,retail_rate*1.15)])
        show(fig,300)
    with b:
        peak_day=day_agg.loc[day_agg.transactions.idxmax(),"day_name"] if n else "-"
        peak_hour=int(hour_agg.loc[hour_agg.transactions.idxmax(),"tx_hour"]) if n else 0
        insight("Apa artinya?",
                f"Diskon toko ditemukan pada {retail_n:,} transaksi ({retail_rate:.2f}%), sedangkan kupon pada {coupon_n:,} transaksi ({coupon_rate:.2f}%). "
                "Artinya, potongan langsung di toko jauh lebih sering terlihat dalam data. Kupon tetap penting, tetapi penggunaannya lebih terbatas.")
        note(f"Hari paling ramai pada filter ini adalah <b>{DAY_ID.get(peak_day,peak_day)}</b>, sedangkan jam transaksi terbanyak adalah sekitar <b>{peak_hour:02d}.00</b>.")
    section("Kapan pelanggan paling ramai berbelanja?","Jumlah transaksi berdasarkan jam dalam sehari.")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=hour_agg.tx_hour,y=hour_agg.transactions,mode="lines+markers",
        line=dict(color=NAVY,width=3),marker=dict(size=7,color=NAVY),fill="tozeroy",fillcolor="rgba(61,86,123,.12)",name="Transaksi"))
    fig.update_layout(xaxis=dict(title="Jam belanja",tickmode="linear",dtick=2,tickformat="02d"),
                      yaxis_title="Jumlah transaksi",showlegend=False)
    show(fig,300)
    section("Tiga hal yang bisa dipelajari")
    insights=[
      ("Diskon toko lebih sering digunakan","Potongan harga langsung muncul jauh lebih sering daripada kupon."),
      ("Akhir pekan cenderung lebih ramai","Sabtu dan Minggu memiliki aktivitas belanja yang lebih tinggi dalam keseluruhan data."),
      ("Pelanggan punya kebiasaan berbeda","Hasil pengelompokan menunjukkan tingkat penggunaan kupon tidak sama di setiap kelompok.")
    ]
    cc=st.columns(3)
    for col,(t,bod) in zip(cc,insights):
        with col: insight(t,bod)

elif page=="Pola Belanja":
    hero("KEBIASAAN PELANGGAN","Kapan dan bagaimana pelanggan berbelanja?",
         "Gunakan pilihan periode dan hari di sebelah kiri untuk melihat kapan toko paling ramai serta kapan kupon lebih banyak digunakan.")
    if not n:
        st.warning("Tidak ada transaksi untuk pilihan filter ini.")
    else:
        section("Ramai pada hari apa?")
        a,b=st.columns([1.25,1])
        with a:
            fig=px.bar(day_agg,x="day_name",y="transactions",text="transactions",
                       color="transactions",color_continuous_scale=["#DDE5EF",NAVY])
            fig.update_layout(coloraxis_showscale=False,xaxis=dict(tickvals=DAY_ORDER,ticktext=[DAY_ID[x] for x in DAY_ORDER]),
                              xaxis_title="",yaxis_title="Jumlah transaksi")
            show(fig,330)
        with b:
            total_weekday=day_agg[day_agg.day_name.isin(DAY_ORDER[:5])].transactions.sum()
            total_weekend=day_agg[day_agg.day_name.isin(DAY_ORDER[5:])].transactions.sum()
            avg_wd=total_weekday/5 if len(day_choices)>=5 else np.nan
            avg_we=total_weekend/2 if len(day_choices)>=2 else np.nan
            fig=px.pie(pd.DataFrame({"Periode":["Hari kerja","Akhir pekan"],"Transaksi":[total_weekday,total_weekend]}),
                       names="Periode",values="Transaksi",hole=.62,color="Periode",
                       color_discrete_map={"Hari kerja":GREY,"Akhir pekan":NAVY})
            fig.update_traces(textinfo="label+percent")
            show(fig,300)
            insight("Baca dengan adil","Akhir pekan hanya terdiri dari dua hari. Karena itu, selain membandingkan total, perhatikan juga rata-rata transaksi per hari.")
        section("Jam paling sibuk","Pilih hari tertentu di sidebar untuk membandingkan pola waktunya.")
        fig=go.Figure()
        fig.add_bar(x=hour_agg.tx_hour,y=hour_agg.transactions,marker_color=BLUE,name="Jumlah transaksi")
        fig.add_scatter(x=hour_agg.tx_hour,y=hour_agg.coupon_rate,mode="lines+markers",yaxis="y2",
                        line=dict(color=NAVY,width=3),name="Penggunaan kupon (%)")
        fig.update_layout(xaxis=dict(title="Jam",dtick=1),yaxis=dict(title="Jumlah transaksi"),
                          yaxis2=dict(title="Penggunaan kupon (%)",overlaying="y",side="right",showgrid=False))
        show(fig,390)
        peak=hour_agg.loc[hour_agg.transactions.idxmax()]
        insight("Jam paling ramai",
                f"Puncak transaksi pada pilihan filter ini terjadi sekitar pukul <b>{int(peak.tx_hour):02d}.00</b> "
                f"dengan {int(peak.transactions):,} baris transaksi. Ini menggambarkan jam sibuk, bukan otomatis jam terbaik untuk membagikan kupon.")

elif page=="Jenis Promo":
    hero("PENGGUNAAN PROMO","Promo apa yang paling sering muncul?",
         "Lihat perbandingan diskon langsung di toko dan kupon, termasuk transaksi yang menggunakan keduanya.")
    if not n: st.warning("Tidak ada transaksi untuk filter yang dipilih.")
    else:
        categories=f.discount_category.value_counts().reindex(["Tanpa diskon","Diskon toko saja","Kupon saja","Diskon toko + kupon"]).fillna(0).reset_index()
        categories.columns=["Kategori","Jumlah"]
        c=st.columns(3)
        with c[0]: kpi("DISKON TOKO",f"{int(f.has_retail_disc.sum()):,}",pct(f.has_retail_disc.mean()*100)+" dari transaksi")
        with c[1]: kpi("KUPON",f"{int(f.has_coupon_disc.sum()):,}",pct(f.has_coupon_disc.mean()*100)+" dari transaksi")
        with c[2]: kpi("DISKON TOKO + KUPON",f"{int((f.discount_category=='Diskon toko + kupon').sum()):,}","Keduanya muncul bersamaan")
        section("Bagaimana kombinasi promo pada transaksi?")
        fig=px.bar(categories,x="Jumlah",y="Kategori",orientation="h",text="Jumlah",
                   color="Kategori",color_discrete_map={"Tanpa diskon":GREY,"Diskon toko saja":NAVY,
                   "Kupon saja":BLUE,"Diskon toko + kupon":NAVY2})
        fig.update_layout(showlegend=False,xaxis_title="Jumlah transaksi",yaxis_title="")
        show(fig,340)
        section("Berapa besar potongan harga yang tercatat?")
        retail_value=f.abs_retail_disc.sum()
        coupon_value=f.abs_coupon_disc.sum()
        a,b=st.columns(2)
        with a:
            fig=px.pie(pd.DataFrame({"Sumber":["Diskon toko","Kupon"],"Nilai":[retail_value,coupon_value]}),
                       names="Sumber",values="Nilai",hole=.62,color="Sumber",
                       color_discrete_map={"Diskon toko":NAVY,"Kupon":BLUE})
            fig.update_traces(textinfo="label+percent")
            show(fig,300)
        with b:
            total=retail_value+coupon_value
            share=retail_value/total*100 if total else 0
            insight("Apa yang terlihat?",
                    f"Diskon toko menyumbang sekitar <b>{share:.2f}%</b> dari total nilai potongan yang tercatat pada filter ini. "
                    "Ini memperlihatkan bahwa potongan langsung di toko memegang porsi terbesar dalam pengeluaran diskon.")
            note("Nilai diskon dihitung dari nilai absolut kolom retail_disc, coupon_disc, dan coupon_match_disc. Ini adalah total nilai pada data, bukan laba atau dampak kausal promo.")
        section("Perbandingan menurut hari")
        fig=go.Figure()
        fig.add_bar(x=day_agg.day_name,y=day_agg.retail,name="Diskon toko",marker_color=NAVY)
        fig.add_bar(x=day_agg.day_name,y=day_agg.coupon,name="Kupon",marker_color=BLUE)
        fig.update_layout(barmode="group",xaxis=dict(tickvals=DAY_ORDER,ticktext=[DAY_ID[x] for x in DAY_ORDER]),
                          xaxis_title="",yaxis_title="Jumlah transaksi")
        show(fig,330)

elif page=="Pelanggan":
    hero("KELOMPOK PELANGGAN","Tidak semua pelanggan berbelanja dengan cara yang sama",
         "Analisis mengelompokkan 801 rumah tangga berdasarkan kebiasaan belanja, penggunaan promo, keikutsertaan kampanye, dan informasi demografi.")
    hh=D["households"]
    cr=D["cluster_redemption"]
    prof=hh.groupby("cluster").agg(households=("household_id","nunique"),
        avg_baskets=("total_baskets","mean"),avg_products=("product_diversity","mean"),
        campaign=("campaign_count","mean"),redemption=("has_redemption","mean")).reset_index()
    prof["redemption"]*=100
    labels={0:"Kelompok 1 · Belanja lebih ringan",1:"Kelompok 2 · Rumah tangga lebih besar",2:"Kelompok 3 · Aktivitas belanja tinggi"}
    prof["Nama kelompok"]=prof.cluster.map(labels)
    cols=st.columns(3)
    for i,row in prof.iterrows():
        with cols[i]:
            kpi(row["Nama kelompok"],f'{int(row.households)} rumah tangga',f'{row.redemption:.2f}% pernah menukar kupon')
    section("Seberapa sering tiap kelompok menukar kupon?")
    fig=px.bar(prof,x="Nama kelompok",y="redemption",text=prof.redemption.map(lambda v:f"{v:.2f}%"),
               color="cluster",color_discrete_map={0:GREY,1:BLUE,2:NAVY})
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Rumah tangga yang pernah menukar kupon (%)",yaxis_range=[0,70])
    show(fig,340)
    section("Apa yang membedakan kelompok?")
    variable=st.selectbox("Bandingkan karakteristik",["Jumlah keranjang belanja","Ragam produk","Jumlah kampanye yang diikuti","Rata-rata nilai penjualan per item"])
    colmap={"Jumlah keranjang belanja":"total_baskets","Ragam produk":"product_diversity",
            "Jumlah kampanye yang diikuti":"campaign_count","Rata-rata nilai penjualan per item":"avg_sales"}
    p=hh.groupby("cluster")[colmap[variable]].mean().reset_index()
    p["Nama kelompok"]=p.cluster.map(labels)
    fig=px.bar(p,x="Nama kelompok",y=colmap[variable],text=p[colmap[variable]].map(lambda v:f"{v:,.2f}"),
               color="cluster",color_discrete_map={0:GREY,1:BLUE,2:NAVY})
    fig.update_traces(textposition="outside"); fig.update_layout(showlegend=False,xaxis_title="",yaxis_title=variable)
    show(fig,320)
    section("Profil lengkap kelompok")
    display=prof[["Nama kelompok","households","avg_baskets","avg_products","campaign","redemption"]].copy()
    display.columns=["Kelompok","Rumah tangga","Rata-rata keranjang","Ragam produk","Rata-rata kampanye","Pernah menukar kupon (%)"]
    display["Pernah menukar kupon (%)"]=display["Pernah menukar kupon (%)"].round(2)
    st.dataframe(display,use_container_width=True,hide_index=True)
    insight("Kesimpulan sederhana",
            "Kelompok 3 memiliki aktivitas belanja dan tingkat penukaran kupon paling tinggi. Kelompok 1 memiliki tingkat penukaran paling rendah. "
            "Artinya, pendekatan promosi dapat dibedakan menurut kebiasaan pelanggan, bukan diberikan dengan cara yang sama kepada semua orang.")
    # Chi square
    table=pd.crosstab(cr.cluster,cr.has_redemption)
    chi2,pval,dof,expected=chi2_contingency(table)
    nn=table.to_numpy().sum()
    cv=np.sqrt(chi2/(nn*min(table.shape[0]-1,table.shape[1]-1)))
    note(f"<b>Pemeriksaan statistik:</b> uji Chi-Square menghasilkan p-value {pval:.3g} dan Cramér’s V {cv:.2f}. "
         "Ini mendukung adanya perbedaan pola penukaran antar kelompok (asosiasi), tetapi tidak membuktikan bahwa cluster menyebabkan pelanggan menukar kupon.")

elif page=="Efektivitas Kupon":
    hero("KEBIASAAN MENUKAR KUPON","Siapa yang benar-benar menggunakan kupon?",
         "Halaman ini melihat penukaran kupon berdasarkan rumah tangga dan kampanye. Angka penukaran berbeda dari transaksi yang memiliki kolom diskon kupon.")
    red=D["redemptions"]
    redeemed_hh=red.household_id.nunique()
    total_hh=D["households"].household_id.nunique()
    c=st.columns(4)
    with c[0]: kpi("TOTAL PENUKARAN",f"{len(red):,}","Catatan penukaran kupon")
    with c[1]: kpi("RUMAH TANGGA PENUKAR",f"{redeemed_hh:,}",f"{redeemed_hh/total_hh*100:.2f}% dari {total_hh} rumah tangga")
    with c[2]: kpi("KUPON BERBEDA",f'{red.coupon_upc.nunique():,}',"Kode kupon unik yang ditukar")
    with c[3]: kpi("KAMPANYE TERLIBAT",f'{red.campaign_id.nunique():,}',"Kampanye yang muncul dalam penukaran")
    section("Berapa kali rumah tangga menukar kupon?")
    freq=red.groupby("household_id").size().rename("Jumlah penukaran").reset_index()
    fig=px.histogram(freq,x="Jumlah penukaran",nbins=20,color_discrete_sequence=[NAVY])
    fig.update_layout(xaxis_title="Jumlah penukaran per rumah tangga",yaxis_title="Jumlah rumah tangga")
    show(fig,320)
    section("Kampanye apa yang tercatat?")
    camp_desc=D["campaign_desc"].copy()
    camp_count=red.groupby("campaign_id").size().rename("Penukaran").reset_index()
    camp_count=camp_count.merge(camp_desc,on="campaign_id",how="left")
    camp_count["campaign_type"]=camp_count["campaign_type"].fillna("Tipe tidak diketahui")
    camp_type=camp_count.groupby("campaign_type").Penukaran.sum().reset_index().sort_values("Penukaran",ascending=False)
    fig=px.bar(camp_type,x="campaign_type",y="Penukaran",text="Penukaran",color="Penukaran",color_continuous_scale=["#DCE5EF",NAVY])
    fig.update_layout(coloraxis_showscale=False,xaxis_title="Jenis kampanye",yaxis_title="Jumlah penukaran")
    show(fig,320)
    insight("Cara membaca angka ini",
            f"Ada {redeemed_hh} rumah tangga yang tercatat pernah menukar kupon. Rata-rata penukaran pada rumah tangga penukar adalah "
            f"{len(red)/redeemed_hh:.2f} kali. Data penukaran ini berasal dari tabel khusus penukaran, bukan hitungan langsung transaksi diskon.")
    note("Data menunjukkan kupon yang ditukar dan rumah tangga yang menukar. Tanpa kelompok pembanding dan informasi paparan kupon yang lengkap, angka ini belum bisa disebut sebagai ukuran dampak kausal kampanye.")

elif page=="Prediksi":
    hero("PREDIKSI PENGGUNAAN KUPON","Bisakah kita mengenali pelanggan yang mungkin menukar kupon?",
         "Tiga model komputer dibandingkan untuk memperkirakan apakah sebuah rumah tangga pernah menukar kupon, berdasarkan 12 ciri belanja dan demografi.")
    metrics=D["metrics"]
    c=st.columns(3)
    with c[0]: kpi("DATA UNTUK MODEL","801","Rumah tangga")
    with c[1]: kpi("DATA UJI","161","20% data yang disisihkan untuk menguji model")
    with c[2]: kpi("PERNAH MENUKAR KUPON","36.83%","295 dari 801 rumah tangga")
    section("Model mana yang bekerja paling baik?")
    met=st.selectbox("Pilih ukuran perbandingan",["ROC_AUC","Akurasi","Ketepatan","Menangkap_pelanggan","F1"])
    friendly={"ROC_AUC":"Kemampuan membedakan","Akurasi":"Prediksi yang benar","Ketepatan":"Ketepatan saat memprediksi penukar","Menangkap_pelanggan":"Penukar yang berhasil ditemukan","F1":"Keseimbangan ketepatan dan jangkauan"}
    metric_label=friendly[met]
    plot=metrics.copy()
    fig=px.bar(plot,x="Model",y=met,text=plot[met].map(lambda v:f"{v:.3f}"),color="Model",
               color_discrete_map={"Regresi Logistik":GREY,"Pohon Keputusan":BLUE,"Random Forest":NAVY})
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,yaxis_title=metric_label,yaxis_range=[0,1],xaxis_title="")
    show(fig,330)
    view=metrics.rename(columns={"ROC_AUC":"Kemampuan membedakan","Akurasi":"Prediksi benar","Ketepatan":"Ketepatan prediksi penukar","Menangkap_pelanggan":"Penukar terdeteksi","F1":"Skor keseimbangan"})
    st.dataframe(view.style.format({c:"{:.3f}" for c in view.columns if c!="Model"}),use_container_width=True,hide_index=True)
    rfrow=metrics.loc[metrics.Model=="Random Forest"].iloc[0]
    insight("Hasil utama",
            f"Random Forest memiliki nilai kemampuan membedakan tertinggi ({rfrow.ROC_AUC:.3f}) dan ketepatan keseluruhan {rfrow.Akurasi:.3f}. "
            f"Namun, model ini baru berhasil menemukan sekitar {rfrow.Menangkap_pelanggan*100:.1f}% rumah tangga yang benar-benar menukar kupon pada data uji.")
    section("Faktor apa yang paling membantu model?")
    imp=D["importance"].copy().head(10).sort_values("Importance")
    names={"coupon_discount_rate":"Kebiasaan memakai kupon","product_diversity":"Ragam produk yang dibeli",
           "total_quantity":"Jumlah barang","total_baskets":"Frekuensi keranjang belanja",
           "campaign_count":"Jumlah kampanye yang diikuti","retail_discount_rate":"Kebiasaan mendapat diskon toko",
           "avg_sales":"Rata-rata nilai penjualan","weekend_rate":"Kebiasaan belanja akhir pekan",
           "age":"Kelompok usia","income":"Kelompok pendapatan","household_size":"Jumlah anggota rumah tangga","kids_count":"Jumlah anak"}
    imp["Faktor"]=imp.Fitur.map(names)
    fig=px.bar(imp,x="Importance",y="Faktor",orientation="h",text=imp.Importance.map(lambda v:f"{v:.3f}"),
               color_discrete_sequence=[NAVY])
    fig.update_layout(xaxis_title="Tingkat kepentingan relatif",yaxis_title="")
    show(fig,390)
    section("Seberapa sering model tepat dan keliru?")
    cm=D["confusion"]
    cm_df=pd.DataFrame(cm,index=["Sebenarnya belum menukar","Sebenarnya pernah menukar"],
                       columns=["Diprediksi belum menukar","Diprediksi pernah menukar"])
    fig=px.imshow(cm_df,text_auto=True,aspect="auto",color_continuous_scale=["#EEF2F7",NAVY])
    fig.update_layout(coloraxis_showscale=False,xaxis_title="Hasil prediksi model",yaxis_title="Kondisi sebenarnya")
    show(fig,320)
    tn,fp,fn,tp=cm.ravel()
    note(f"Pada data uji: {tp} rumah tangga penukar berhasil dikenali, {fn} penukar terlewat, {tn} bukan penukar dikenali dengan benar, dan {fp} bukan penukar keliru diprediksi sebagai penukar.")
    note("Model ini adalah alat bantu pengenalan pola, bukan kepastian perilaku individu. Hasil berasal dari train-test split 80:20 dengan random_state=42 dan stratifikasi, sama seperti notebook.")

elif page=="Tentang Data":
    hero("TRANSPARANSI ANALISIS","Dari mana angka-angka ini berasal?",
         "Dashboard membaca file Excel yang disimpan bersama aplikasi di GitHub. Halaman ini menjelaskan cakupan data, proses pengolahan, dan batasan interpretasi.")
    c=st.columns(4)
    with c[0]: kpi("TRANSAKSI AWAL",f'{D["transactions_raw"]:,}',"Dari file transaksi")
    with c[1]: kpi("TRANSAKSI DIANALISIS",f'{D["tx_demo_rows"]:,}',"Setelah digabung dengan demografi")
    with c[2]: kpi("RUMAH TANGGA",f'{D["households"].household_id.nunique():,}',"Memiliki data demografi")
    with c[3]: kpi("PENUKARAN KUPON",f'{len(D["redemptions"]):,}',"Baris pada data penukaran")
    section("Tujuh sumber data yang digunakan")
    st.dataframe(D["quality"].rename(columns={"Data":"Sumber data","Baris setelah pembersihan":"Jumlah baris",
                    "Duplikat awal":"Duplikat awal","Nilai kosong":"Sel kosong"}),use_container_width=True,hide_index=True)
    section("Bagaimana data diolah?")
    steps=[
      ("1. Membersihkan data","Menghapus baris duplikat yang identik. Nilai kosong pada kepemilikan rumah dan status pernikahan diisi sebagai “Tidak diketahui”."),
      ("2. Menggabungkan transaksi dan demografi","Transaksi digabung dengan data demografi menggunakan household_id. Hasilnya 42.199 baris transaksi dari 801 rumah tangga yang memiliki data demografi."),
      ("3. Membentuk ciri kebiasaan belanja","Menghitung jumlah keranjang, jumlah barang, ragam produk, tingkat penggunaan diskon, akhir pekan, dan jumlah kampanye."),
      ("4. Mengelompokkan rumah tangga","K-Means membagi rumah tangga menjadi tiga kelompok menggunakan 12 ciri yang distandardisasi."),
      ("5. Membandingkan model prediksi","Tiga model diuji dengan pembagian data latih dan uji 80:20 secara stratifikasi.")
    ]
    for title,body in steps: insight(title,body)
    section("Hal yang perlu diingat")
    note("Hasil utama analisis hanya mewakili transaksi milik rumah tangga yang memiliki data demografi lengkap, bukan seluruh 75.000 transaksi awal.")
    note("Kolom quantity dan sales_value memiliki nilai ekstrem. Karena itu, rata-rata beberapa variabel dapat dipengaruhi oleh nilai yang sangat besar.")
    note("Hubungan antar kelompok dan penukaran kupon menunjukkan asosiasi, bukan bukti sebab-akibat. Tingkat penggunaan kupon juga rendah dibanding diskon toko.")
    note("Data kampanye, kupon, dan penempatan promosi digunakan sesuai relasi yang tersedia di notebook. Dashboard tidak mengklaim efek kampanye yang tidak diuji secara langsung.")

st.markdown("---")
st.caption("INSIGHT RITEL · Analisis berdasarkan Final Project ADS Kelompok 12. Angka pada grafik mengikuti filter yang sedang aktif.")
