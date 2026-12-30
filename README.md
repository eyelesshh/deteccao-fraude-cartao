# Detecção de fraude em cartão de crédito

Projeto do bootcamp Santander - Dados com Python e IA (DIO). O notebook [deteccao_fraude.ipynb](deteccao_fraude.ipynb) treina, compara e explica modelos que identificam transações fraudulentas.

## O problema

Só 0,17% das transações da base são fraude. Com esse desbalanceamento, a acurácia engana: um modelo que nunca acusa fraude acerta 99,8% das vezes e não encontra nenhuma. Por isso, a avaliação usa as métricas da classe fraude:

- **Recall:** das fraudes reais, quantas o modelo encontrou
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo
- **F1:** equilíbrio entre as duas

Dados: [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), lidos direto pelo link.

## Preparação dos dados

- Remoção de 1.081 linhas duplicadas, para a mesma transação não aparecer no treino e no teste
- Logaritmo do valor da transação (`np.log1p`)
- Hora aproximada do dia, calculada a partir de `Time`
- Padronização com `StandardScaler` dentro de um `Pipeline`, na regressão logística
- Separação em treino (60%), validação (20%) e teste (20%) com `stratify`, mantendo a proporção de fraudes

O desbalanceamento é tratado com pesos: `class_weight="balanced"` na regressão logística e no Random Forest, e `scale_pos_weight` no XGBoost.

## Comparação dos modelos

Classe fraude, no conjunto de validação, com limiar 0,5:

| Modelo | Recall | Precisão | F1 | PR AUC |
|---|---|---|---|---|
| Regressão logística | 0,915 | 0,052 | 0,099 | 0,790 |
| Random Forest | 0,830 | 0,907 | 0,867 | 0,863 |
| **XGBoost** | **0,851** | **0,920** | **0,884** | **0,881** |

A regressão logística encontra mais fraudes, mas só 5% dos seus alertas estão certos. O XGBoost teve a melhor PR AUC e foi o escolhido.

O `GridSearchCV` na regressão logística, com escolha pelo recall, indicou `C = 0.01`, com recall médio de 0,897 na validação cruzada. A precisão continuou em 5%.

## Limiar e resultado final

Usei o limiar 0,3, sugerido no desafio. Na validação, ele manteve o recall de 0,851 e reduziu a precisão de 0,920 para 0,879 em relação ao limiar 0,5. Ou seja, neste modelo, baixar o limiar para 0,3 não trouxe ganho; só em 0,1 o recall subiu para 0,883, com precisão de 0,669.

Resultado no teste, usado uma única vez:

| Recall | Precisão | F1 |
|---|---|---|
| 0,779 | 0,860 | 0,818 |

O modelo encontrou 74 das 95 fraudes e gerou 12 alarmes falsos em 56.651 transações normais. O recall ficou abaixo do visto na validação. Com menos de 100 fraudes em cada conjunto, alguma variação é esperada.

## O que o SHAP mostrou

As variáveis que mais pesaram foram **V14**, **V4**, **V12**, **V11** e **V10**. Valores baixos de V14 e V12 e valores altos de V4 empurram a previsão para fraude. Como V1 a V28 passaram por PCA para proteger a privacidade, não dá para saber o que cada uma significa no mundo real.

## O que foi além do roteiro do desafio

- Conjunto de validação separado para escolher modelo e limiar, deixando o teste só para o resultado final
- Remoção das transações duplicadas antes da separação
- Variável de hora do dia
- Escolha do modelo pela PR AUC

## Próximos passos

- Comparar undersampling e oversampling com o uso de pesos
- Ajustar os hiperparâmetros do XGBoost
- Escolher o limiar a partir do custo de uma fraude perdida e de um alarme falso

## Como rodar

Abra o notebook no Google Colab e use **Ambiente de execução > Executar tudo**. Leva cerca de 3 minutos.
