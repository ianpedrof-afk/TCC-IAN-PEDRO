<div align="center">

# 🛡️ Detecção de URLs de *Phishing* com Aprendizado de Máquina

**Desenvolvimento e avaliação de um sistema baseado em aprendizado de máquina para detecção de URLs de phishing**

Trabalho de Conclusão de Curso · Engenharia da Computação · Universidade Veiga de Almeida · 2026

[![Abrir o aplicativo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tcc-ian-pedro-nmijq66eawwzx6sjmzftmt.streamlit.app)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ianpedrof-afk/TCC-IAN-PEDRO/blob/main/TCC_colab_ian.ipynb)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/status-protótipo%20v1-1B4F72)

<img src="docs/img/tela_analise.png" alt="Telas do aplicativo: resultados nas três faixas de risco" width="760">

</div>

---

## Sumário

- [Sobre o projeto](#sobre-o-projeto)
- [Principais resultados](#principais-resultados)
- [Por que 99% de acurácia não significava 99%](#por-que-99-de-acurácia-não-significava-99)
- [Como o sistema funciona](#como-o-sistema-funciona)
- [Metodologia](#metodologia)
- [Resultados detalhados](#resultados-detalhados)
- [O protótipo](#o-protótipo)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Limitações](#limitações)
- [Próximos passos](#próximos-passos)
- [Autoria e como citar](#autoria-e-como-citar)

---

## Sobre o projeto

*Phishing* é uma fraude em que o atacante imita uma instituição conhecida para levar a vítima a uma página falsa e roubar credenciais ou dados financeiros. As listas de bloqueio só reconhecem endereços já denunciados, e uma campanha de *phishing* costuma durar poucas horas. Por isso, há mais de uma década se estuda o uso de aprendizado de máquina para classificar URLs **a partir do próprio endereço**, sem acessar a página.

Este projeto:

- 🔬 compara **quatro algoritmos** (Regressão Logística, Árvore de Decisão, Random Forest e SVM linear) em **três conjuntos de características**;
- 🧪 adota um protocolo que **separa treino e teste por domínio registrado**, para evitar vazamento de dados;
- 🕵️ **investiga os vieses** da base pública [PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), que explicam os resultados quase perfeitos obtidos com ela;
- 🌐 testa o modelo com **dados externos** coletados em 2026 (OpenPhish e lista Tranco);
- 💻 disponibiliza um **protótipo web** que classifica qualquer URL em três faixas de risco, **sem nunca acessar a página**.

> **A principal contribuição é metodológica:** mostrar como vieses de coleta inflam as métricas e adotar um protocolo de avaliação que os expõe, em vez de buscar apenas uma acurácia elevada.

---

## Principais resultados

| Cenário | Características usadas | Recall (*phishing*) no teste | O que isso significa |
|:---:|---|:---:|---|
| **A** | Todos os 50 atributos numéricos da base | **1,000** | Inflado: um atributo reproduz o rótulo |
| **B1** | 19 atributos da URL completa (extração própria) | **0,992** | Inflado: o modelo aprende o formato das URLs legítimas |
| **B2** ✅ | 13 atributos do nome do host + TLD | **0,734** | Desempenho realista; modelo usado no protótipo |

<sub>Random Forest no conjunto de teste (44.035 URLs, sem nenhum domínio em comum com o treino). No cenário B2, o limiar foi fixado para 10% de falsos positivos.</sub>

**Em números:**

- 📉 Ao remover os atalhos da base, o recall caiu de **~99% para 73%**, com 10% de falsos positivos.
- ⚖️ Os quatro algoritmos ficaram **tecnicamente empatados** em cada cenário: o conjunto de características pesou muito mais que o algoritmo.
- 🎯 Na faixa **"provável phishing"**, **97,5%** das URLs do teste eram de fato *phishing*.
- 🌍 Na avaliação externa, o modelo sinalizou **93,7%** das URLs de *phishing* do OpenPhish, mas marcou **31,7%** dos domínios legítimos da lista Tranco.

---

## Por que 99% de acurácia não significava 99%

A análise exploratória revelou que a base PhiUSIIL contém **atalhos** que permitem acertar quase tudo sem detectar *phishing* de verdade:

1. **Vazamento de dados.** O atributo `URLSimilarityIndex` vale exatamente 100 em **todas** as 134.850 URLs legítimas. A regra de uma linha *"índice menor que 100 = phishing"* acerta **99,67%**, sem nenhum aprendizado.
2. **Viés de formato.** Todas as URLs legítimas são páginas iniciais no formato `https://www.dominio`: 100% usam HTTPS e nenhuma tem caminho. Entre as de *phishing*, só 49,1% usam HTTPS e 27,1% têm caminho.

<div align="center">
<img src="docs/img/vieses.png" alt="Proporção de URLs com cada propriedade, por classe" width="620">
</div>

**A prova:** um modelo treinado com a URL completa (cenário B1) teve recall de 0,96 na validação, mas classificou como *phishing*, com pontuação 1,00, endereços legítimos como a Wikipédia, o GitHub, o gov.br e a documentação do Python. Ele havia aprendido que *"URL com caminho ou sem HTTPS = phishing"*, uma regra válida na base e falsa no mundo real.

A solução foi o **cenário B2**, que analisa somente o **nome do host**, descartando protocolo, `www` e caminho:

<div align="center">
<img src="docs/img/anatomia_url.png" alt="Partes de uma URL e trecho analisado pelo protótipo" width="680">
</div>

---

## Como o sistema funciona

```mermaid
flowchart LR
    A["URL informada"] --> B{"Entrada<br/>válida?"}
    B -- não --> X["Aviso de<br/>URL inválida"]
    B -- sim --> C["Redução ao host<br/>(sem protocolo, www e caminho)"]
    C --> D["Extração de 13<br/>características + TLD"]
    D --> E["Random Forest<br/>pontuação de 0 a 1"]
    E --> F{"Pontuação"}
    F -- "≥ 0,676" --> G["🔴 Provável phishing"]
    F -- "0,323 a 0,676" --> H["🟡 Suspeita"]
    F -- "< 0,323" --> I["🟢 Sem indícios"]
```

As **14 características** do cenário B2:

| Característica | Descrição |
|---|---|
| `tam_host`, `tam_dominio`, `tam_tld` | Tamanho do host, do domínio registrado e do sufixo público |
| `n_subdominios` | Quantidade de subdomínios (sem contar o `www`) |
| `n_digitos`, `prop_digitos`, `maior_seq_digitos` | Quantidade, proporção e maior sequência de dígitos |
| `n_hifens` | Quantidade de hifens |
| `entropia_host` | Entropia de Shannon (alta em nomes aleatórios) |
| `prop_vogais` | Proporção de vogais no domínio |
| `eh_ip`, `tem_punycode` | Host é endereço IP; usa Punycode (`xn--`) |
| `tem_palavra_suspeita` | Contém termos como *login*, *secure*, *verify*, *bank*, *pay* |
| `tld` | Sufixo público, convertido pela taxa de *phishing* observada no treino |

A mesma função de extração é usada no notebook de treinamento e no aplicativo, garantindo que o protótipo gere **exatamente** os atributos que o modelo espera.

<div align="center">
<img src="docs/img/arquitetura.png" alt="Arquitetura geral do sistema" width="720">
</div>

---

## Metodologia

<div align="center">
<img src="docs/img/protocolo.png" alt="Protocolo experimental" width="720">
</div>

| Etapa | Como foi feito |
|---|---|
| **Base** | PhiUSIIL Phishing URL Dataset (Prasad e Chandra, 2024): 235.795 URLs, 54 atributos |
| **Limpeza** | Remoção de 425 URLs duplicadas, restando 235.370 |
| **Divisão** | 80% / 20% **por domínio registrado** (`GroupShuffleSplit`): nenhum domínio aparece no treino e no teste |
| **Validação** | Validação cruzada estratificada e agrupada por domínio, com 5 partições (`StratifiedGroupKFold`) |
| **Algoritmos** | Regressão Logística, Árvore de Decisão, Random Forest e SVM linear |
| **Ajuste** | Busca em grade (`GridSearchCV`) com AUC como critério |
| **Limiares** | Definidos pela taxa máxima de falsos positivos (1% e 10%), e não pelo limiar padrão de 0,5 |
| **Teste** | Usado **uma única vez**, com modelos e limiares já fixados |
| **Avaliação externa** | 126 URLs do OpenPhish e 4.812 domínios da lista Tranco, coletados em 13/11/2026, sem recalibração |
| **Reprodutibilidade** | Semente 42 em todos os sorteios; transformações dentro de `Pipeline` |

---

## Resultados detalhados

### Cenário B2 no conjunto de teste

| Algoritmo | Acurácia | Precisão | Recall | F1 | AUC | Falsos negativos | Falsos positivos |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Regressão Logística | 0,8290 | 0,8183 | 0,7189 | 0,7653 | 0,8722 | 4.804 | 2.728 |
| Árvore de Decisão | 0,8365 | 0,8313 | 0,7261 | 0,7751 | 0,8838 | 4.680 | 2.518 |
| **Random Forest** | 0,8357 | 0,8232 | **0,7341** | **0,7761** | **0,8871** | **4.543** | 2.694 |
| SVM linear | 0,8278 | 0,8173 | 0,7164 | 0,7635 | 0,8711 | 4.846 | 2.737 |

A tabela completa, com os três cenários, está em [`resultados_teste.csv`](resultados_teste.csv).

<table>
<tr>
<td width="50%"><img src="docs/img/recall_cenarios.png" alt="Recall por cenário e algoritmo"></td>
<td width="50%"><img src="matrizes_b2.png" alt="Matrizes de confusão do cenário B2"></td>
</tr>
<tr>
<td align="center"><sub>Recall da classe <i>phishing</i> por cenário</sub></td>
<td align="center"><sub>Matrizes de confusão do cenário B2</sub></td>
</tr>
<tr>
<td width="50%"><img src="curva_pr_b2.png" alt="Curva precisão-recall"></td>
<td width="50%"><img src="docs/img/importancia.png" alt="Importância por permutação"></td>
</tr>
<tr>
<td align="center"><sub>Curva precisão-recall (validação cruzada)</sub></td>
<td align="center"><sub>Importância das características: o TLD e os subdomínios dominam</sub></td>
</tr>
</table>

### Faixas de risco

| Faixa | Pontuação | Teste: *phishing* entre as URLs da faixa | OpenPhish: URLs de *phishing* na faixa | Tranco: domínios legítimos na faixa |
|---|:---:|:---:|:---:|:---:|
| 🔴 Provável phishing | ≥ 0,676 | 97,5% | 81,7% | 10,0% |
| 🟡 Suspeita | 0,323 a 0,676 | 48,1% | 11,9% | 21,7% |
| 🟢 Sem indícios | < 0,323 | 15,8% | 6,3% | 68,3% |

<div align="center">
<img src="docs/img/faixas.png" alt="Distribuição pelas faixas no teste e na base externa" width="680">
</div>

---

## O protótipo

🔗 **Acesse:** [tcc-ian-pedro-nmijq66eawwzx6sjmzftmt.streamlit.app](https://tcc-ian-pedro-nmijq66eawwzx6sjmzftmt.streamlit.app)

O aplicativo, feito em [Streamlit](https://streamlit.io), tem quatro abas:

| Aba | O que faz |
|---|---|
| **Analisar URL** | Classifica uma URL, mostra a pontuação em uma régua com os limiares, destaca em cores o trecho analisado e lista os sinais observados |
| **Análise em lote** | Recebe um arquivo `.txt` ou `.csv` com até 2.000 URLs e permite baixar o resultado |
| **Histórico** | Reúne as URLs analisadas na sessão, com contagem por faixa (nada é armazenado) |
| **Sobre o modelo** | Explica o funcionamento e reproduz os resultados e as limitações |

<div align="center">
<img src="docs/img/tela_lote_historico.png" alt="Abas de análise em lote e histórico" width="720">
</div>

> ⚠️ **Aviso:** o resultado é uma estimativa estatística e pode errar nos dois sentidos. O protótipo **não substitui** antivírus, filtros do navegador nem a atenção do usuário.

---

## Estrutura do repositório

```
TCC-IAN-PEDRO/
├── TCC_colab_ian.ipynb      # Notebook com todos os experimentos, em ordem e com as saídas
├── app.py                   # Aplicativo Streamlit (protótipo)
├── modelo_b2.joblib         # Pipeline treinado (Random Forest, cenário B2) e limiares
├── requirements.txt         # Bibliotecas com versões fixadas
├── resultados_teste.csv     # Métricas dos 12 modelos no conjunto de teste
├── matrizes_b2.png          # Matrizes de confusão do cenário B2
├── curva_pr_b2.png          # Curva precisão-recall do cenário B2
├── .streamlit/config.toml   # Tema do aplicativo
└── docs/img/                # Figuras usadas neste README
```

---

## Como executar

### 1. Usar o aplicativo online

Basta abrir o [link do aplicativo](https://tcc-ian-pedro-nmijq66eawwzx6sjmzftmt.streamlit.app). Nenhuma instalação é necessária.

### 2. Rodar o aplicativo localmente

Use a mesma versão do Python do Google Colab, pois o arquivo do modelo depende das versões das bibliotecas listadas em `requirements.txt`.

```bash
git clone https://github.com/ianpedrof-afk/TCC-IAN-PEDRO.git
cd TCC-IAN-PEDRO
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

O aplicativo abre em `http://localhost:8501`.

### 3. Reproduzir os experimentos

1. Baixe o **PhiUSIIL Phishing URL Dataset** no [repositório UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). A base não é redistribuída aqui.
2. No seu Google Drive, crie a pasta `TCC IAN` e coloque nela o arquivo `PhiUSIIL_Phishing_URL_Dataset.csv`. Para usar outra pasta, ajuste os caminhos no notebook.
3. Abra o notebook pelo botão [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ianpedrof-afk/TCC-IAN-PEDRO/blob/main/TCC_colab_ian.ipynb) e execute as células em ordem.
4. Para a avaliação externa, coloque na mesma pasta o `feed.txt` do [OpenPhish](https://openphish.com) e o `top-1m.csv` da [lista Tranco](https://tranco-list.eu). Como esses feeds mudam diariamente, os números dessa etapa variam conforme a data da coleta.

A divisão dos dados e as partições de validação usam semente fixa (42) e são reproduzidas exatamente.

---

## Limitações

- O modelo analisa **apenas o nome do host**: golpes em domínio próprio com nome comum, ou hospedados no caminho de um site legítimo comprometido, tendem a passar despercebidos.
- Há um **viés residual de subdomínio** herdado da base: serviços legítimos com subdomínio, como `mail.google.com`, podem receber pontuação alta.
- Os limiares foram calibrados em uma base cujas URLs legítimas diferem das encontradas na navegação, o que explica o aumento dos falsos positivos fora dela.
- A amostra externa de *phishing* é pequena (126 URLs) e foi coletada em um único dia.
- O modelo é estático, enquanto as campanhas de *phishing* mudam continuamente.

---

## Próximos passos

Este é o **protótipo v1**. As próximas versões estão planejadas assim:

- [ ] Retreinar com URLs legítimas reais, com subdomínios e caminhos, e recalibrar os limiares
- [ ] Atualizar o modelo periodicamente com novas coletas de feeds públicos
- [ ] Incluir informações externas opcionais: idade do domínio, certificado TLS, registros DNS e listas de bloqueio
- [ ] Avaliar *gradient boosting* e redes neurais sobre caracteres
- [ ] Substituir os sinais descritivos por explicações calculadas pelo próprio modelo
- [ ] Disponibilizar uma API e uma extensão de navegador
- [ ] Realizar testes com usuários e permitir reportar erros de classificação

---

## Autoria e como citar

| | |
|---|---|
| **Autor** | Ian Pedro Ferreira de Paula |
| **Orientador** | Prof. Vitor Amadeu Souza |
| **Instituição** | Universidade Veiga de Almeida · Engenharia da Computação · 2026 |

```text
PAULA, Ian Pedro Ferreira de. Desenvolvimento e avaliação de um sistema baseado em
aprendizado de máquina para detecção de URLs de phishing. 2026. Trabalho de Conclusão
de Curso (Bacharelado em Engenharia da Computação) – Universidade Veiga de Almeida,
Rio de Janeiro, 2026.
```

**Base de dados:** PRASAD, A.; CHANDRA, S. PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. *Computers & Security*, v. 136, 103545, 2024.

**Uso de inteligência artificial:** a ferramenta Claude, da Anthropic, foi utilizada como apoio no planejamento da metodologia, no desenvolvimento e na depuração do código, na busca de fontes e na redação e revisão do texto. Todo o conteúdo foi revisado e validado pelo autor, conforme a declaração incluída no TCC.
