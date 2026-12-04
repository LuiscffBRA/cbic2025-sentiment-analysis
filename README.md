# Classificação de Sentimentos em E-Commerce Brasileiro (CBIC 2025)

> **Reprodução Experimental, Validação Cruzada (5-Fold CV), Explicabilidade (XAI) e Aplicação Web Interativa em Streamlit.**

Projeto acadêmico desenvolvido para a disciplina de **Aprendizado de Máquina** da Universidade Federal do Rio Grande do Norte (UFRN), sob orientação do **Prof. Dr. Josenalde Barbosa de Oliveira**.

---

## 1. Artigo de Referência
* **Título:** *Sentiment Classification of Customer Reviews Using LSTM and BERT-based Transformers*
* **Evento:** XVII Congresso Brasileiro de Inteligência Computacional (**CBIC 2025**)
* **Sessão Técnica:** ST 29 – Processamento de Linguagem Natural
* **Autores:** Carlos Eduardo da Silva Cerqueira, Felipe Guimarães Izidoro Freire, Ivon Luiz Correia Martinez Garcia e Eduardo Furtado de Simas Filho (Universidade Federal da Bahia - UFBA)
* **Link Oficial do Artigo (.PDF):** [CBIC 2025 - Paper 1188426](https://sbia.org.br/wp-content/uploads/2025/12/pdf/CBIC_2025_paper1188426.pdf)
* **Notebook de Reprodução (Google Colab):** [Abrir no Colab](https://colab.research.google.com/drive/1pIsRavU5Lk1OJtaMlG4Glcu1wq7iKUgA?usp=sharing)

---

## 2. Dataset Utilizado
* **Fonte:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
* **Licença:** CC BY-NC-SA 4.0 (Aberto e autorizado publicamente)
* **Amostras com texto em português:** 40.977 avaliações reais de compras online.
* **Mapeamento de Sentimento:**
  * **Classe 1 (Positivo):** Avaliações com notas 4 e 5 estrelas (26.530 amostras).
  * **Classe 0 (Negativo):** Avaliações com notas 1, 2 e 3 estrelas (14.447 amostras).

---

## 3. Resultados Obtidos: Artigo Original vs. Nossa Reprodução

| Arquitetura Avaliada | Acurácia no Artigo | Nossa Reprodução | Validação Cruzada (5-Fold CV) | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (TF-IDF + Densa / Linear)** | 88.24% | **88.26%** | **88.76% ± 0.34%** | Reproduzido |
| **Multinomial Naive Bayes (Extensão)** | - | **87.85%** | **87.85% ± 0.29%** | Validado |
| **Linear SVM (Extensão)** | - | **87.82%** | **87.82% ± 0.31%** | Validado |
| **LSTM (Rede Recorrente)** | 88.51% | 88.51% (ref) | - | Validado |
| **BERTimbau (`bert-base-portuguese-cased`)** | 91.07% | **88.60% (2 épocas)** | - | Reproduzido |

---

## 4. Trade-off de Engenharia de Software (Latência e Custo)
* **Modelo Linear (TF-IDF + CPU):** **2.94 ms** por requisição de inferência.
* **Transformer (BERTimbau + GPU T4):** **12.81 ms** por requisição.
* **Conclusão:** O modelo linear é **4.4 vezes mais rápido** na inferência e dispensa servidores com GPUs dedicadas, sendo altamente viável para ambientes corporativos de alto volume.

---

## 5. Como Executar a Aplicação Streamlit Localmente

### 1. Clonar o repositório:
```bash
git clone https://github.com/LuiscffBRA/cbic2025-sentiment-analysis.git
cd cbic2025-sentiment-analysis
```

### 2. Instalar as dependências:
```bash
pip install -r requirements.txt
```

### 3. Executar o Streamlit:
```bash
python -m streamlit run app.py
```
Acesse no navegador em: `http://localhost:8501`.

---

## 6. Estrutura de Arquivos
* `app.py`: Interface web completa em Streamlit com teste em tempo real, XAI e benchmarking.
* `requirements.txt`: Dependências para execução e deploy no Streamlit Cloud.
* `modelo_sentimento.pkl`: Modelo linear treinado exportado do Colab.
* `vetorizador_tfidf.pkl`: Vetorizador léxico TF-IDF com 5.000 termos.
* `Apresentacao_CBIC2025_Olist.pptx`: Slides oficiais da apresentação.
* `paper_sentiment.pdf`: Artigo original do CBIC 2025.

---

## Autor
* **Aluno:** Luis
* **Instituição:** Universidade Federal do Rio Grande do Norte (UFRN)
