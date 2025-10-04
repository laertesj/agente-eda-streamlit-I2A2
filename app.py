# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import openai

# --- Importações do Langchain ---
from langchain_openai import OpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.agents.agent_types import AgentType

# --- Configuração da Página e Chave de API ---
st.set_page_config(
    page_title="Agente de Análise de Dados (EDA)",
    page_icon="🤖",
    layout="wide"
)

# Carrega a chave de API dos segredos do Streamlit
openai.api_key = st.secrets["OPENAI_API_KEY"]


# --- Funções de Geração de Gráficos com Plotly (sem alterações) ---
def generate_plotly_histogram(df, column):
    fig = px.histogram(df, x=column, title=f'Histograma de {column}',
                       template='plotly_dark', color_discrete_sequence=['#87CEEB'])
    fig.update_layout(bargap=0.1)
    return fig

def generate_plotly_boxplot(df, column):
    fig = px.box(df, y=column, title=f'Box Plot de {column}',
                 template='plotly_dark', color_discrete_sequence=['#87CEEB'])
    return fig

def generate_plotly_heatmap(df):
    corr = df.select_dtypes(include=['number']).corr()
    fig = px.imshow(corr, title='Mapa de Calor de Correlação',
                    template='plotly_dark', color_continuous_scale='RdBu_r',
                    text_auto=False)
    fig.update_layout(height=700)
    return fig

def generate_plotly_temporal(df, time_column):
    if time_column in df.columns:
        fig = px.histogram(df, x=time_column, title=f'Distribuição de Eventos ao Longo do Tempo ({time_column})',
                           template='plotly_dark', color_discrete_sequence=['#87CEEB'])
        return fig
    return None

# --- LÓGICA DO AGENTE LANGCHAIN (SIMPLIFICADA) ---

def create_agent(df: pd.DataFrame):
    """Cria e retorna um agente Langchain para interagir com um DataFrame."""
    llm = OpenAI(temperature=0)
    # Voltamos para uma criação de agente mais simples para evitar o conflito de parâmetros.
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        allow_dangerous_code=True
    )
    return agent

def run_proactive_analysis(df):
    """Executa a análise proativa, gerando todos os artefatos com Plotly."""
    with st.spinner("Iniciando análise proativa... Isso pode levar alguns minutos."):
        results = {"stats": None, "plots": {}, "conclusions": ""}
        results['stats'] = df.describe().T
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        plots_dict = {"individual": {}}
        for col in numeric_cols:
            plots_dict["individual"][col] = {
                'histogram': generate_plotly_histogram(df, col),
                'boxplot': generate_plotly_boxplot(df, col)
            }
        plots_dict['heatmap'] = generate_plotly_heatmap(df)
        plots_dict['temporal'] = generate_plotly_temporal(df, 'Time')
        results['plots'] = plots_dict
        results['conclusions'] = (
            f"A análise proativa foi concluída. O dataset contém **{df.shape[0]} registros** e **{df.shape[1]} colunas**. "
            "Foram gerados gráficos interativos e estatísticas descritivas. "
            "Utilize as abas para explorar os resultados ou faça uma pergunta específica ao agente."
        )
        st.session_state.analysis_results = results
        st.session_state.analysis_complete = True

# --- Interface Principal do Streamlit ---
st.title("🤖 Agente de Análise de Dados (EDA)")
st.write("Faça upload de um arquivo CSV para começar a análise proativa e interativa.")

if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader("Selecione um arquivo CSV", type="csv")

if uploaded_file is not None and not st.session_state.agent:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.session_state.agent = create_agent(df)
        run_proactive_analysis(df)
        st.rerun()
    except Exception as e:
        st.error(f"Erro ao processar o arquivo: {e}")

if st.session_state.analysis_complete:
    df = st.session_state.df
    results = st.session_state.analysis_results

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Pergunte ao Agente", "📊 Estatísticas", "📈 Gráficos", 
        "⏳ Tendências Temporais", "📝 Conclusões"
    ])

    with tab1:
        st.header("Converse com o Agente")
        
        if not st.session_state.chat_history:
            st.markdown("""
            **Sugestões de perguntas:**
            - *Qual a correlação entre as colunas V1 e V10?*
            - *Existem valores nulos neste dataset?*
            - *Qual a porcentagem de transações fraudulentas (Class=1)?*
            - *Qual é o valor máximo da coluna 'Amount'?*
            """)

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if user_question := st.chat_input("Qual a sua pergunta?"):
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)
            with st.chat_message("assistant"):
                with st.spinner("O agente está pensando..."):
                    try:
                        # Adicionamos a instrução de idioma diretamente na pergunta
                        prompt_com_idioma = f"Responda em Português do Brasil. {user_question}"
                        response = st.session_state.agent.invoke(prompt_com_idioma)
                        st.markdown(response['output'])
                        st.session_state.chat_history.append({"role": "assistant", "content": response['output']})
                    except Exception as e:
                        st.error(f"Ocorreu um erro ao consultar o agente: {e}")

    with tab2:
        st.header("Estatísticas Descritivas")
        st.dataframe(results['stats'])
    with tab3:
        st.header("Visualizações Gráficas")
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        selected_col = st.selectbox("Selecione uma variável para visualizar:", numeric_cols)
        if selected_col:
            st.subheader(f'Histograma de {selected_col}')
            st.plotly_chart(results['plots']['individual'][selected_col]['histogram'], use_container_width=True)
            st.subheader(f'Box Plot de {selected_col}')
            st.plotly_chart(results['plots']['individual'][selected_col]['boxplot'], use_container_width=True)
        st.divider()
        st.subheader('Mapa de Calor de Correlação')
        st.plotly_chart(results['plots']['heatmap'], use_container_width=True)
    with tab4:
        st.header("Análise de Tendências Temporais")
        if results['plots']['temporal']:
            st.plotly_chart(results['plots']['temporal'], use_container_width=True)
        else:
            st.warning("Não foi possível gerar um gráfico de tendência temporal.")
    with tab5:
        st.header("Conclusões do Agente")
        st.markdown(results['conclusions'])