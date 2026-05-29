import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Predição de Obesidade",
    page_icon="🏥",
    layout="wide",
)

TARGET_NAMES = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

LABELS_PT = {
    "Insufficient_Weight": "Abaixo do Peso",
    "Normal_Weight": "Peso Normal",
    "Overweight_Level_I": "Sobrepeso I",
    "Overweight_Level_II": "Sobrepeso II",
    "Obesity_Type_I": "Obesidade Tipo I",
    "Obesity_Type_II": "Obesidade Tipo II",
    "Obesity_Type_III": "Obesidade Tipo III",
}

CORES = {
    "Insufficient_Weight": "#3498db",
    "Normal_Weight": "#2ecc71",
    "Overweight_Level_I": "#f39c12",
    "Overweight_Level_II": "#e67e22",
    "Obesity_Type_I": "#e74c3c",
    "Obesity_Type_II": "#c0392b",
    "Obesity_Type_III": "#922b21",
}


def prepare_features(df):
    df = df.copy()
    for col in ["FCVC", "NCP", "CH2O", "FAF", "TUE"]:
        df[col] = df[col].round().astype(int)
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)
    le = LabelEncoder()
    for col in ["Gender", "family_history", "FAVC", "SMOKE", "SCC"]:
        df[col] = le.fit_transform(df[col])
    ordem = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}
    df["CAEC"] = df["CAEC"].map(ordem)
    df["CALC"] = df["CALC"].map(ordem)
    df = pd.get_dummies(df, columns=["MTRANS"])
    df["target"] = df["Obesity"].map({n: i for i, n in enumerate(TARGET_NAMES)})
    X = df.drop(columns=["Obesity", "target"])
    y = df["target"]
    return X, y, list(X.columns)


@st.cache_resource(show_spinner="Treinando modelo...")
def get_model():
    df = pd.read_csv("Obesity.csv")
    X, y, features = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, features, acc


@st.cache_data
def get_data():
    df = pd.read_csv("Obesity.csv")
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)
    return df


model, feature_names, acc = get_model()
df = get_data()

# sidebar
with st.sidebar:
    st.title("🏥 Obesidade ML")
    st.caption("Tech Challenge Fase 4 — POSTECH/FIAP")
    st.divider()
    pagina = st.radio("", ["🔮 Sistema Preditivo", "📊 Dashboard"])
    st.divider()
    st.caption(f"Acurácia do modelo: {acc:.1%}")


if pagina == "🔮 Sistema Preditivo":
    st.title("Sistema Preditivo de Obesidade")
    st.write("Preencha os dados do paciente para obter a predição do nível de obesidade.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Acurácia", f"{acc:.1%}")
    c2.metric("Algoritmo", "Random Forest")
    c3.metric("Classes", "7 níveis")

    st.divider()

    with st.form("form_paciente"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Dados pessoais**")
            gender = st.selectbox("Gênero", ["Female", "Male"])
            age = st.number_input("Idade", min_value=14, max_value=100, value=25)
            height = st.number_input("Altura (m)", min_value=1.40, max_value=2.20, value=1.70, step=0.01, format="%.2f")
            weight = st.number_input("Peso (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
            family_history = st.selectbox("Histórico familiar de obesidade?", ["yes", "no"])

        with col2:
            st.markdown("**Alimentação**")
            favc = st.selectbox("Come alimentos calóricos frequentemente?", ["yes", "no"])
            fcvc = st.select_slider("Consumo de vegetais", options=[1, 2, 3],
                                    format_func=lambda x: {1: "Raramente", 2: "Às vezes", 3: "Sempre"}[x])
            ncp = st.select_slider("Refeições principais por dia", options=[1, 2, 3, 4])
            caec = st.selectbox("Come entre refeições?", ["no", "Sometimes", "Frequently", "Always"])
            calc = st.selectbox("Consumo de álcool", ["no", "Sometimes", "Frequently", "Always"])

        with col3:
            st.markdown("**Estilo de vida**")
            smoke = st.selectbox("Fuma?", ["no", "yes"])
            ch2o = st.select_slider("Água por dia", options=[1, 2, 3],
                                    format_func=lambda x: {1: "< 1L", 2: "1–2L", 3: "> 2L"}[x])
            scc = st.selectbox("Monitora calorias?", ["no", "yes"])
            faf = st.select_slider("Atividade física (vezes/semana)", options=[0, 1, 2, 3],
                                   format_func=lambda x: {0: "Nenhuma", 1: "1–2x", 2: "3–4x", 3: "5x+"}[x])
            tue = st.select_slider("Horas em eletrônicos/dia", options=[0, 1, 2],
                                   format_func=lambda x: {0: "0–2h", 1: "3–5h", 2: ">5h"}[x])
            mtrans = st.selectbox("Transporte habitual",
                                  ["Automobile", "Public_Transportation", "Walking", "Bike", "Motorbike"])

        submit = st.form_submit_button("Prever", use_container_width=True, type="primary")

    if submit:
        ordem = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}
        bmi = weight / (height ** 2)

        entrada = {
            "Gender": 1 if gender == "Male" else 0,
            "Age": age, "Height": height, "Weight": weight,
            "family_history": 1 if family_history == "yes" else 0,
            "FAVC": 1 if favc == "yes" else 0,
            "FCVC": fcvc, "NCP": ncp,
            "CAEC": ordem[caec], "SMOKE": 1 if smoke == "yes" else 0,
            "CH2O": ch2o, "SCC": 1 if scc == "yes" else 0,
            "FAF": faf, "TUE": tue, "CALC": ordem[calc], "BMI": bmi,
            "MTRANS_Automobile": int(mtrans == "Automobile"),
            "MTRANS_Bike": int(mtrans == "Bike"),
            "MTRANS_Motorbike": int(mtrans == "Motorbike"),
            "MTRANS_Public_Transportation": int(mtrans == "Public_Transportation"),
            "MTRANS_Walking": int(mtrans == "Walking"),
        }

        X_input = pd.DataFrame([entrada])[feature_names]
        pred = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]
        label = TARGET_NAMES[pred]
        cor = CORES[label]

        st.divider()
        st.subheader("Resultado")

        r1, r2 = st.columns([1, 2])
        with r1:
            st.markdown(
                f"""<div style='background:{cor}22;border-left:5px solid {cor};
                border-radius:8px;padding:20px;text-align:center'>
                <div style='font-size:22px;font-weight:bold;color:{cor}'>{LABELS_PT[label]}</div>
                <div style='font-size:26px;font-weight:bold;margin-top:8px'>
                    {proba[pred]:.1%} de confiança
                </div>
                <div style='color:gray;font-size:12px;margin-top:4px'>IMC: {bmi:.1f}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        with r2:
            prob_df = pd.DataFrame({
                "Categoria": [LABELS_PT[n] for n in TARGET_NAMES],
                "Probabilidade": proba,
            }).sort_values("Probabilidade", ascending=True)

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(prob_df["Categoria"], prob_df["Probabilidade"],
                    color=[CORES[n] for n in TARGET_NAMES])
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probabilidade")
            for i, (_, row) in enumerate(prob_df.iterrows()):
                if row["Probabilidade"] > 0.01:
                    ax.text(row["Probabilidade"] + 0.01, i, f"{row['Probabilidade']:.1%}", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # importância das features
        st.subheader("Variáveis mais importantes no modelo")
        imp = pd.DataFrame({"Feature": feature_names, "Importância": model.feature_importances_})
        imp = imp.sort_values("Importância", ascending=False).head(10)
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.barplot(data=imp, x="Importância", y="Feature", palette="Blues_r", ax=ax2)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()


elif pagina == "📊 Dashboard":
    st.title("Dashboard Analítico — Obesidade")
    st.write("Visão geral dos dados para apoiar a equipe médica.")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Pacientes", f"{len(df):,}")
    k2.metric("Idade média", f"{df['Age'].mean():.1f} anos")
    k3.metric("IMC médio", f"{df['BMI'].mean():.1f}")
    obesos = df["Obesity"].str.contains("Obesity").sum()
    k4.metric("Com obesidade", f"{obesos/len(df):.1%}")
    normais = (df["Obesity"] == "Normal_Weight").sum()
    k5.metric("Peso normal", f"{normais/len(df):.1%}")

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Distribuição por nível de obesidade**")
        dist = df["Obesity"].value_counts().reindex(TARGET_NAMES)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([LABELS_PT[n] for n in TARGET_NAMES], dist.values,
               color=[CORES[n] for n in TARGET_NAMES])
        ax.set_ylabel("Pacientes")
        ax.set_xticklabels([LABELS_PT[n] for n in TARGET_NAMES], rotation=30, ha="right", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.markdown("**Distribuição por gênero**")
        cross = pd.crosstab(df["Obesity"], df["Gender"]).reindex(TARGET_NAMES)
        fig, ax = plt.subplots(figsize=(6, 4))
        cross.plot(kind="bar", ax=ax, color=["#e91e8c", "#1e90ff"], edgecolor="white")
        ax.set_xticklabels([LABELS_PT[n] for n in TARGET_NAMES], rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Pacientes")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("**IMC médio por nível**")
        bmi_med = df.groupby("Obesity")["BMI"].mean().reindex(TARGET_NAMES)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh([LABELS_PT[n] for n in TARGET_NAMES], bmi_med.values,
                color=[CORES[n] for n in TARGET_NAMES])
        ax.axvline(25, color="green", linestyle="--", alpha=0.5, label="Normal (<25)")
        ax.axvline(30, color="red", linestyle="--", alpha=0.5, label="Obeso (≥30)")
        ax.set_xlabel("IMC médio")
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c4:
        st.markdown("**Idade vs IMC**")
        fig, ax = plt.subplots(figsize=(6, 4))
        for label in TARGET_NAMES:
            sub = df[df["Obesity"] == label]
            ax.scatter(sub["Age"], sub["BMI"], label=LABELS_PT[label],
                       alpha=0.4, s=15, color=CORES[label])
        ax.set_xlabel("Idade")
        ax.set_ylabel("IMC")
        ax.legend(fontsize=6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()
    st.subheader("Fatores de risco")
    c5, c6, c7 = st.columns(3)

    with c5:
        st.markdown("**Histórico familiar**")
        fh = df.groupby(["family_history", "Obesity"]).size().unstack(fill_value=0)
        obese_cols = [c for c in fh.columns if "Obesity" in c]
        fh["pct"] = fh[obese_cols].sum(axis=1) / fh.sum(axis=1) * 100
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(["Sem histórico", "Com histórico"], fh["pct"].values, color=["#2ecc71", "#e74c3c"])
        ax.set_ylabel("% com obesidade")
        ax.set_ylim(0, 100)
        for i, v in enumerate(fh["pct"].values):
            ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c6:
        st.markdown("**Atividade física**")
        df["FAF_r"] = df["FAF"].round().astype(int)
        faf_label = {0: "Nenhuma", 1: "1–2x/sem", 2: "3–4x/sem", 3: "5x+/sem"}
        df["FAF_l"] = df["FAF_r"].map(faf_label)
        obese_faf = df[df["Obesity"].str.contains("Obesity")].groupby("FAF_l").size()
        total_faf = df.groupby("FAF_l").size()
        pct = (obese_faf / total_faf * 100).reindex(list(faf_label.values()))
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(pct.index, pct.values, color=["#e74c3c", "#e67e22", "#f39c12", "#2ecc71"])
        ax.set_ylabel("% com obesidade")
        ax.set_ylim(0, 100)
        for i, v in enumerate(pct.values):
            if not np.isnan(v):
                ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c7:
        st.markdown("**Consumo de calóricos (FAVC)**")
        favc_g = df.groupby(["FAVC", "Obesity"]).size().unstack(fill_value=0)
        obese_cols = [c for c in favc_g.columns if "Obesity" in c]
        favc_g["pct"] = favc_g[obese_cols].sum(axis=1) / favc_g.sum(axis=1) * 100
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(["Não", "Sim"], favc_g["pct"].values, color=["#2ecc71", "#e74c3c"])
        ax.set_ylabel("% com obesidade")
        ax.set_xlabel("Come calóricos frequentemente?")
        ax.set_ylim(0, 100)
        for i, v in enumerate(favc_g["pct"].values):
            ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()
    st.subheader("Correlação entre variáveis numéricas")
    num_cols = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE", "BMI"]
    df_corr = df[num_cols].copy()
    df_corr["Obesity_num"] = df["Obesity"].map({n: i for i, n in enumerate(TARGET_NAMES)})
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_corr.corr(), annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax, linewidths=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.divider()
    st.subheader("Insights principais")
    col_i = st.columns(3)
    insights = [
        ("Histórico familiar", "Pacientes com histórico familiar de excesso de peso têm taxa de obesidade muito maior. É o fator de risco mais relevante do dataset."),
        ("Atividade física", "Quem não pratica nenhuma atividade física concentra os maiores índices de obesidade. Mesmo 1–2x por semana já faz diferença."),
        ("Alimentação calórica", "O consumo frequente de alimentos calóricos está fortemente associado à obesidade, reforçando a importância da orientação nutricional."),
        ("IMC", "O IMC calculado é a variável mais correlacionada com o nível de obesidade e foi a feature mais importante do modelo."),
        ("Perfil de risco", "Adultos jovens entre 20–30 anos com IMC acima de 30 e histórico familiar positivo formam o grupo de maior risco."),
        ("Transporte", "Pacientes que usam automóvel têm menor gasto energético diário, o que contribui para o ganho de peso progressivo."),
    ]
    for i, (titulo, texto) in enumerate(insights):
        with col_i[i % 3]:
            st.info(f"**{titulo}**\n\n{texto}")
