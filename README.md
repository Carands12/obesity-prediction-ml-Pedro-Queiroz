# Predição de Obesidade com Machine Learning

Projeto desenvolvido como entregável do Tech Challenge da Fase 4 do curso de Data Analytics da POSTECH/FIAP.

A ideia foi construir um modelo preditivo para auxiliar a equipe médica de um hospital a identificar o nível de obesidade de pacientes com base em dados como hábitos alimentares, estilo de vida e histórico familiar.

---

## O que foi desenvolvido

- Pipeline completa de Machine Learning com feature engineering
- Comparação entre 3 algoritmos (Random Forest, Gradient Boosting e Regressão Logística)
- Aplicação interativa no Streamlit com sistema preditivo e dashboard analítico

O modelo escolhido foi o **Random Forest**, que atingiu **98,1% de acurácia** no conjunto de teste.

---

## Estrutura do projeto

```
├── app.py               # Aplicação Streamlit
├── train_model.py       # Pipeline de treinamento
├── Obesity.csv          # Dataset
├── requirements.txt     # Dependências
└── README.md
```

---

## Como rodar localmente

```bash
# Clone o repositório
git clone https://github.com/Carands12/obesity-prediction-ml-Pedro-Queiroz.git
cd obesity-prediction-ml-Pedro-Queiroz

# Instale as dependências
pip install -r requirements.txt

# Execute o app
streamlit run app.py
```

---

## Sobre o modelo

Foram testados três algoritmos com validação cruzada de 5 folds:

| Modelo | Acurácia (CV) |
|---|---|
| Random Forest | 98,9% |
| Gradient Boosting | 97,5% |
| Regressão Logística | 82,8% |

As principais transformações aplicadas foram:
- Criação do IMC a partir de peso e altura
- Arredondamento das variáveis ordinais com ruído decimal
- Encoding das variáveis categóricas
- One-Hot Encoding para o meio de transporte

---

## Principais achados

- Pacientes com histórico familiar de obesidade têm risco significativamente maior
- A falta de atividade física é um dos fatores mais associados à obesidade
- O IMC foi a variável mais importante para o modelo
- Consumo frequente de alimentos calóricos também aparece como fator relevante
