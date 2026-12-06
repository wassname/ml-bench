<!-- Text before the first heading sits above the chart on the page. Every section below it sits
     under the table, so the chart stays near the top. -->

# wassname-ml-bench

Which machine learning model should you work with? This bench asks twelve questions from
[wassname](https://wassname.org)'s own research and scores each answer against the one he reached at
the time, so 1.00 is his answer. The work is obscure and some of it is newer than the models, which
means a model has to work the answer out rather than recall it. Code and numbers:
[github.com/wassname/ml-bench](https://github.com/wassname/ml-bench).

## Score against cost

### Table: wassname-ml-bench

12 problems from the research of [wassname](https://wassname.org). The best model scores
0.88, where 1.00 is wassname's own answer.

| model                            |   score↑ | +-     | answered   |   answers/q |      $/run↓ |   tok/answer↓ |   pts/Mtok↑ |   AP#1↑ |   CW#2↑ |   KL#3↑ |   MC#4↑ |   NP#5↑ |   OL#6↑ |   PC#7↑ |   SV#8↑ |   TR#9↑ |   TS#10↑ |   VG#11↑ |   VJ#12↑ |
|:---------------------------------|------------------:|:-------|:-----------------------|------------:|------------:|----------------------------:|------------------------:|----------------------------:|---------------------------------:|-----------------------------:|---------------------:|----------------------:|--------------------------:|----------------------:|-----------------------:|-----------------------:|------------------------------:|--------------------------------:|----------------------:|
| qwen4-max                        |         **+0.88** | ±0.051 | 12/12                  |           1 |       $0.31 |                       4,873 |                      15 |                       +0.69 |                        **+0.88** |                        +0.89 |                +0.81 |             **+1.19** |                     +1.11 |             **+0.88** |              **+0.88** |                  +0.93 |                         +0.86 |                           +0.51 |                 +0.96 |
| claude-fable-5.2                 |         **+0.88** | ±0.046 | 12/12                  |           1 |        $1.6 |                       3,063 |                      24 |                   **+1.01** |                            +0.68 |                        +0.84 |                +0.71 |                 +1.04 |                 **+1.16** |             **+0.84** |              **+0.86** |                  +1.00 |                         +0.83 |                           +0.62 |                 +0.98 |
| claude-opus-5.5 (with fallback)  |         **+0.87** | ±0.035 | 11/12                  |           1 |       $0.76 |                       2,882 |                      25 |                       +0.73 |                        **+0.87** |                        +0.79 |                +0.81 |                 +1.04 |                     +1.11 |                 +0.75 |                  +0.76 |                  +0.90 |                       *+0.81* |                       **+0.89** |                 +0.97 |
| gemini-4-carbon                  |         **+0.86** | ±0.053 | 12/12                  |           1 |       $0.58 |                       2,171 |                      33 |                       +0.74 |                            +0.58 |                        +0.92 |                +0.80 |                 +1.11 |                 **+1.19** |                 +0.63 |              **+0.88** |                  +0.86 |                         +0.70 |                       **+0.86** |                 +1.01 |
| claude-fable-5.1 (with fallback) |         **+0.85** | ±0.049 | 11/12                  |           1 |        $2.0 |                       3,033 |                      23 |                       +0.72 |                            +0.78 |                        +0.58 |                +0.86 |                 +1.06 |                     +1.11 |                 +0.77 |              **+0.88** |                  +0.97 |                         +0.81 |                         *+0.62* |             **+1.06** |
| claude-opus-5                    |         **+0.85** | ±0.050 | 12/12                  |           1 |       $0.78 |                       2,354 |                      30 |                       +0.73 |                            +0.79 |                        +0.62 |                +0.96 |                 +1.01 |                     +1.06 |                 +0.80 |                  +0.67 |                  +1.06 |                         +0.81 |                           +0.61 |             **+1.06** |
| claude-fable-5 (with fallback)   |         **+0.84** | ±0.052 | 9/12                   |           1 |       $0.98 |                       1,444 |                      48 |                   **+1.01** |                            +0.79 |                        +0.71 |                +0.72 |                 +0.89 |                 **+1.16** |                 +0.69 |              **+0.86** |              **+1.14** |                         +0.67 |                           +0.61 |                 +0.82 |
| gemini-4-neon                    |         **+0.84** | ±0.049 | 12/12                  |           1 |       $0.76 |                       3,439 |                      20 |                       +0.67 |                            +0.54 |                        +0.62 |                +0.82 |                 +1.09 |                     +1.05 |             **+0.88** |              **+0.88** |                  +0.86 |                         +0.90 |                           +0.74 |                 +1.01 |
| gpt-6-astra                      |         **+0.82** | ±0.054 | 12/12                  |           1 |       $0.87 |                       1,354 |                      50 |                       +0.73 |                            +0.83 |                        +0.66 |                +0.61 |                 +1.07 |                     +1.07 |                 +0.74 |              **+0.87** |                  +0.51 |                         +0.89 |                           +0.76 |             **+1.07** |
| gpt-5.6-terra                    |             +0.80 | ±0.043 | 12/12                  |           1 |       $0.46 |                       3,110 |                      21 |                       +0.60 |                            +0.57 |                        +0.96 |                +0.72 |                 +0.97 |                     +1.01 |                 +0.74 |              **+0.85** |                  +0.63 |                         +0.82 |                           +0.83 |                 +0.91 |
| muse-wonder                      |             +0.79 | ±0.054 | 12/12                  |           1 |       $0.52 |                       2,044 |                      32 |                       +0.63 |                        **+0.83** |                        +0.72 |            **+1.08** |                 +1.01 |                     +1.06 |                 +0.77 |              **+0.87** |                  +0.60 |                         +0.57 |                           +0.57 |                 +0.82 |
| gpt-5.6-sol                      |             +0.76 | ±0.095 | 12/12                  |           1 |       $0.68 |                       1,809 |                      35 |                       +0.73 |                            -0.10 |                        +0.88 |                +0.81 |                 +1.13 |                     +1.01 |                 +0.79 |              **+0.85** |                  +0.47 |                     **+0.96** |                           +0.56 |             **+1.04** |
| claude-opus-4.8                  |             +0.75 | ±0.083 | 12/12                  |           1 |       $0.79 |                       2,444 |                      26 |                       +0.70 |                        **+0.88** |                        +0.55 |                +0.08 |                 +0.91 |                     +1.06 |                 +0.69 |                  +0.52 |                  +1.06 |                         +0.86 |                           +0.64 |             **+1.06** |
| gpt-6.2-sol                      |             +0.74 | ±0.065 | 12/12                  |           1 |       $0.10 |                         756 |                      82 |                       +0.73 |                            +0.64 |                    **+1.01** |                +0.61 |                 +0.92 |                     +1.03 |                 +0.76 |                  +0.63 |                  +0.41 |                         +0.85 |                           +0.36 |                 +0.97 |
| gpt-6.2-astra                    |             +0.74 | ±0.058 | 12/12                  |           1 |       $0.36 |                         643 |                  **96** |                       +0.71 |                            +0.81 |                        +0.78 |                +0.67 |                 +0.82 |                     +1.07 |                 +0.67 |                  +0.63 |                  +0.46 |                         +0.87 |                           +0.40 |             **+1.04** |
| gpt-5.5                          |             +0.74 | ±0.078 | 12/12                  |           1 |       $0.99 |                       2,605 |                      24 |                       +0.73 |                            +0.74 |                        +0.51 |                +0.22 |                 +1.01 |                 **+1.17** |                 +0.60 |                  +0.76 |                  +0.43 |                     **+0.95** |                           +0.73 |                 +0.99 |
| glm-5.3-flash                    |             +0.73 | ±0.051 | 12/12                  |           1 | **$0.0017** |                       1,456 |                      42 |                       +0.70 |                            +0.49 |                        +0.65 |                +0.74 |                 +0.94 |                     +1.11 |                 +0.58 |                  +0.66 |                  +0.62 |                         +0.64 |                           +0.73 |                 +0.95 |
| kimi-k3                          |             +0.68 | ±0.067 | 12/12                  |           1 |       $0.38 |                       1,992 |                      29 |                       +0.37 |                            +0.69 |                        +0.55 |                +0.26 |                 +1.01 |                     +1.02 |                 +0.70 |                  +0.69 |                  +0.71 |                         +0.72 |                           +0.55 |                 +0.94 |
| glm-5.3                          |             +0.68 | ±0.074 | 12/12                  |           1 |      $0.023 |                       1,345 |                      42 |                       +0.73 |                            +0.19 |                        +0.49 |                +0.38 |                 +0.97 |                     +1.03 |                 +0.81 |              **+0.83** |                  +0.43 |                         +0.67 |                           +0.69 |                 +0.89 |
| gemini-3.8-flash                 |             +0.68 | ±0.078 | 12/12                  |           1 |      $0.070 |                       1,277 |                      44 |                       +0.62 |                            +0.03 |                        +0.55 |                +0.81 |                 +0.99 |                     +1.04 |                 +0.79 |                  +0.77 |                  +0.46 |                         +0.61 |                           +0.59 |                 +0.87 |
| muse-spark-1.2                   |             +0.68 | ±0.093 | 12/12                  |           1 |       $0.10 |                       1,880 |                      30 |                       +0.73 |                            +0.06 |                        +0.69 |                +0.18 |                 +1.01 |                     +1.11 |                 +0.52 |              **+0.84** |                  +0.51 |                         +0.77 |                           +0.69 |                 +1.01 |
| glm-5.4                          |             +0.67 | ±0.086 | 12/12                  |           1 |      $0.082 |                       1,361 |                      41 |                       +0.71 |                            -0.07 |                        +0.61 |                +0.74 |                 +1.01 |                     +1.11 |                 +0.68 |                  +0.72 |                  +0.56 |                         +0.57 |                           +0.51 |                 +0.91 |
| kimi-k3.1-pro                    |             +0.66 | ±0.077 | 12/12                  |           1 |       $0.31 |                       3,196 |                      17 |                       +0.67 |                            +0.31 |                        +0.71 |                +0.14 |                 +0.99 |                     +1.01 |                 +0.59 |                  +0.75 |                  +0.55 |                     **+0.92** |                           +0.50 |                 +0.84 |
| muse-spark-1.3                   |             +0.66 | ±0.071 | 12/12                  |           1 |      $0.081 |                       1,406 |                      39 |                       +0.66 |                            +0.61 |                        +0.51 |                +0.15 |                 +1.01 |                     +1.06 |                 +0.55 |                  +0.82 |                  +0.59 |                         +0.64 |                           +0.53 |                 +0.86 |
| gemini-3.7-flash                 |             +0.66 | ±0.060 | 12/12                  |           1 |      $0.062 |                       1,249 |                      44 |                       +0.74 |                            +0.53 |                        +0.62 |                +0.22 |                 +0.97 |                     +0.96 |                 +0.63 |                  +0.62 |                  +0.51 |                         +0.75 |                           +0.52 |                 +0.84 |
| gemini-3.6-flash                 |             +0.65 | ±0.059 | 12/12                  |           1 |      $0.070 |                       1,428 |                      38 |                       +0.69 |                            +0.57 |                        +0.44 |                +0.51 |                 +0.84 |                     +1.07 |                 +0.56 |                  +0.59 |                  +0.55 |                         +0.79 |                           +0.37 |                 +0.87 |
| deepseek-v4.1-flash              |             +0.64 | ±0.095 | 12/12                  |           1 |      $0.032 |                       5,420 |                      10 |                       +0.71 |                            -0.06 |                        +0.78 |                +0.18 |                 +0.99 |                     +1.13 |                 +0.61 |                  +0.44 |                  +0.73 |                         +0.60 |                           +0.83 |                 +0.74 |
| gpt-5.6-luna                     |             +0.63 | ±0.094 | 12/12                  |           1 |      $0.026 |                       1,742 |                      30 |                       +0.73 |                            -0.11 |                        +0.74 |                +0.17 |                 +1.01 |                     +0.93 |                 +0.76 |                  +0.61 |                  +0.46 |                         +0.84 |                       **+0.84** |                 +0.65 |
| grok-4.5                         |             +0.62 | ±0.076 | 12/12                  |           1 |       $0.12 |                       1,396 |                      37 |                       +0.73 |                            +0.09 |                        +0.70 |                +0.29 |                 +0.87 |                     +1.08 |                 +0.61 |                  +0.73 |                  +0.51 |                         +0.74 |                           +0.42 |                 +0.67 |
| claude-sonnet-5                  |             +0.60 | ±0.091 | 12/12                  |           1 |       $0.26 |                       2,016 |                      25 |                       +0.70 |                            -0.06 |                        +0.55 |                +0.09 |                 +0.97 |                     +1.01 |                 +0.58 |                  +0.54 |                  +0.57 |                         +0.81 |                           +0.65 |                 +0.76 |
| qwen3.8-max                      |             +0.59 | ±0.079 | 12/12                  |           1 |             |                       4,123 |                      12 |                       +0.80 |                            +0.02 |                        +0.72 |                +0.22 |                 +0.88 |                     +0.94 |                 +0.61 |                  +0.43 |                  +0.56 |                         +0.62 |                           +0.44 |                 +0.82 |
| mimo-v2.5-pro                    |             +0.58 | ±0.070 | 12/12                  |           1 |             |                       5,178 |                       9 |                       +0.73 |                            +0.13 |                        +0.43 |                +0.24 |                 +0.87 |                     +0.95 |                 +0.56 |                  +0.61 |                  +0.62 |                         +0.59 |                           +0.47 |                 +0.77 |
| grok-4.6                         |             +0.56 | ±0.075 | 12/12                  |           1 |       $0.10 |                       1,169 |                      40 |                       +0.69 |                            -0.03 |                        +0.40 |                +0.29 |                 +0.76 |                     +0.85 |                 +0.58 |                  +0.66 |                  +0.61 |                         +0.53 |                           +0.51 |                 +0.92 |
| inkling-2-mini                   |             +0.56 | ±0.087 | 12/12                  |           1 |      $0.012 |                       3,542 |                      13 |                       +0.73 |                            +0.02 |                        +0.41 |                +0.09 |                 +0.88 |                     +0.99 |                 +0.79 |                  +0.49 |                  +0.67 |                         +0.33 |                           +0.70 |                 +0.58 |
| deepseek-v4-pro-0813             |             +0.52 | ±0.067 | 12/12                  |           1 |       $0.27 |                       5,026 |                       9 |                       +0.63 |                            -0.06 |                        +0.51 |                +0.34 |                 +0.59 |                     +0.87 |                 +0.60 |                  +0.40 |                  +0.71 |                         +0.64 |                           +0.58 |                 +0.45 |
| deepseek-v4-flash-vision-exp     |             +0.49 | ±0.082 | 12/12                  |           1 |      $0.040 |                       4,978 |                       8 |                       +0.69 |                            -0.08 |                        +0.35 |                +0.06 |                 +0.76 |                     +0.91 |                 +0.64 |                  +0.63 |                  +0.34 |                         +0.51 |                           +0.52 |                 +0.57 |
| inkling                          |             +0.48 | ±0.076 | 12/12                  |           1 |      $0.044 |                         745 |                      54 |                       +0.73 |                            -0.06 |                        +0.25 |                +0.20 |                 +0.92 |                     +0.60 |                 +0.59 |                  +0.51 |                  +0.46 |                         +0.45 |                           +0.42 |                 +0.71 |
| qwen3.6-27b                      |             +0.46 | ±0.080 | 12/12                  |           1 |       $0.15 |                       6,038 |                       6 |                       +0.24 |                            -0.04 |                        +0.34 |                +0.17 |                 +0.86 |                     +0.97 |                 +0.58 |                  +0.45 |                  +0.53 |                         +0.49 |                           +0.53 |                 +0.45 |
| deepseek-v4-flash-0731           |             +0.46 | ±0.080 | 12/12                  |           1 |      $0.012 |                       5,062 |                       8 |                       +0.42 |                            -0.03 |                        +0.53 |                +0.15 |                 +0.84 |                     +0.94 |                 +0.69 |                  +0.28 |                  +0.43 |                         +0.27 |                           +0.46 |                 +0.57 |
| glm-5.1                          |             +0.43 | ±0.077 | 12/12                  |           1 |       $0.27 |                       4,681 |                       8 |                       +0.23 |                            -0.01 |                        +0.31 |                +0.04 |                 +0.74 |                     +0.74 |                 +0.58 |                  +0.27 |                  +0.49 |                         +0.78 |                           +0.49 |                 +0.57 |
| claude-haiku-4.5                 |             +0.43 | ±0.083 | 12/12                  |           1 |      $0.089 |                       1,350 |                      27 |                       +0.72 |                            -0.07 |                        +0.34 |                +0.04 |                 +0.13 |                     +0.77 |                 +0.51 |                  +0.50 |                  +0.76 |                         +0.28 |                           +0.64 |                 +0.58 |
| qwen3.5-27b                      |             +0.42 | ±0.072 | 12/12                  |           1 |       $0.18 |                       5,664 |                       6 |                       +0.33 |                            +0.01 |                        +0.28 |                +0.04 |                 +0.80 |                     +0.67 |                 +0.58 |                  +0.28 |                  +0.61 |                         +0.44 |                           +0.39 |                 +0.66 |
| glm-5.2                          |             +0.41 | ±0.071 | 12/12                  |           1 |       $0.35 |                       4,985 |                       7 |                       +0.35 |                            +0.17 |                        +0.51 |                -0.06 |                 +0.49 |                     +0.88 |                 +0.51 |                  +0.36 |                  +0.59 |                         +0.63 |                           +0.35 |                 +0.21 |
| gpt-oss-120b                     |             +0.39 | ±0.079 | 12/12                  |           1 |             |                             |                         |                       +0.37 |                            -0.03 |                        +0.31 |                +0.13 |                 +0.07 |                     +0.83 |                 +0.65 |                  +0.36 |                  +0.66 |                         +0.28 |                           +0.36 |                 +0.76 |
| o1                               |             +0.33 | ±0.070 | 12/12                  |           1 |             |                       3,120 |                       9 |                       +0.39 |                            -0.06 |                        +0.14 |                +0.02 |                 +0.40 |                     +0.71 |                 +0.56 |                  +0.09 |                  +0.51 |                         +0.48 |                           +0.23 |                 +0.51 |
| qwen3.5-9b                       |             +0.21 | ±0.069 | 12/12                  |           1 |      $0.012 |                       6,871 |                       3 |                       +0.24 |                            -0.06 |                        +0.03 |                -0.01 |                 -0.01 |                     +0.35 |                 +0.58 |                  +0.37 |                  -0.16 |                         +0.38 |                           +0.44 |                 +0.38 |
| gpt-4                            |             +0.11 | ±0.053 | 12/12                  |           1 |             |                     **502** |                      18 |                       +0.30 |                            -0.13 |                        +0.33 |                -0.12 |                 +0.07 |                     +0.20 |                 +0.29 |                  +0.10 |                  -0.10 |                         +0.29 |                           +0.15 |                 -0.12 |
| minimax-m3                       |                   |        | 6/12                   |           1 |      $0.090 |                       5,985 |                         |                           * |                            +0.00 |                        +0.45 |                    * |                 +0.88 |                     +0.93 |                 +0.67 |                      * |                      * |                             * |                           +0.62 |                     * |
| ergo-1.0                         |                   |        | 4/12                   |           1 |             |                             |                         |                           * |                                * |                            * |                    * |                 +1.01 |                     +1.11 |                 +0.68 |                      * |                      * |                             * |                               * |                 +1.01 |

1.00 is on par with wassname's own answer, and a negative score means the answer hit a trap. Bold is
used to mark the best value and every cell within one error bar of it. A `*` marks a question with
no gradable answer, for example because the provider blocked it or the response hit the token
limit. Models use their lowest listed thinking effort, or the provider default when no levels are
listed. Eval version 97. <!-- PI/OpenAI -->

## How is ML capability uplifted with a skill or method?

| model                  | arm                          |    score↑ | +-     |   tok/answer |
|:-----------------------|:-----------------------------|----------:|:-------|-------------:|
| deepseek-v4-flash-0731 | high effort                  | **+0.61** |        |       21,625 |
| deepseek-v4-flash-0731 | high effort + skill:ml-debug |     +0.57 | ±0.036 |       24,116 |

Each row is the same model on the same 12 questions with one more thing changed: the
reasoning rung, then a skill document on top of the high rung. `lift` is against the row above,
paired by question, so it counts only when it beats `lift +-`. A model's rows share one thinking
budget, since a document read under a budget the model was already spending on thinking measures
crowding rather than the document.
 
## Score vs release date

When will a model be as good as me (wassname)? <!-- -- wassname -->

The solid step shows the best standalone score so far by model release date. The dashed line
fits records set within 365 days of the newest plotted release and stops at the last fitted record.
Runs with borrowed answers are shown as points but do not set records. This is a summary of the
measured scores, not a forecast of when a model will reach 1.00. <!-- PI/OpenAI -->

![score against release date](timeline.png)

## Which public benchmark predicts this one?

This check compares our score with [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models)
metrics for 25 matched models. It uses AA rows marked `max`, plus rows AA gives no effort label, and
excludes provider fallback rows. `LOO R²` asks how well a linear fit predicts one held-out model,
compared with predicting the mean. The table is a 2026-09-10 snapshot. <!-- -- PI[k3] -->

| AA metric | n | LOO R² ↑ | Pearson r | Spearman ρ |
|:--|--:|--:|--:|--:|
| Intelligence Index | 25 | +0.79 | +0.90 | +0.87 |
| Analyst Agent | 9 | +0.76 | +0.90 | +0.93 |
| HLE | 24 | +0.68 | +0.85 | +0.88 |
| Terminal-Bench v2.1 | 22 | +0.67 | +0.83 | +0.90 |
| GDPval | 23 | +0.67 | +0.83 | +0.75 |
| Terminal-Bench v4.0 | 20 | +0.67 | +0.83 | +0.82 |
| Critical Point | 24 | +0.66 | +0.83 | +0.82 |
| Omniscience score | 25 | +0.65 | +0.83 | +0.78 |
| Terminal-Bench hard | 11 | +0.65 | +0.85 | +0.80 |
| Omniscience accuracy | 25 | +0.60 | +0.79 | +0.80 |
| SciCode | 21 | +0.59 | +0.79 | +0.85 |
| IT-Bench SRE | 9 | +0.56 | +0.79 | +0.70 |
| long-context reasoning | 24 | +0.42 | +0.69 | +0.68 |
| GPQA | 25 | +0.33 | +0.74 | +0.87 |
| τ²-Bench banking | 22 | +0.32 | +0.62 | +0.63 |
| MMMU-Pro | 15 | +0.21 | +0.79 | +0.89 |
| IFBench | 12 | +0.04 | +0.48 | +0.31 |
| τ²-Bench | 11 | -0.02 | +0.21 | +0.02 |
| Omniscience non-hallucination | 25 | -0.05 | +0.10 | +0.01 |

The strongest broad predictor in this snapshot is AA's Intelligence Index. `n` varies because AA
does not report every metric for every model. <!-- -- PI[k3] -->

## Notes on the main table

Muse Wonder is the API model, not Muse Wonder Full in Muse Code. Inkling 2 Mini ran on a
4-bit DeepInfra endpoint. <!-- PI/OpenAI -->

claude-fable-5 refuses questions its provider blocks, 3 of 12 in at least one draw. The 3 it never answered (AP#1, OL#6, SV#8). Those cells take claude-fable-5.2's score, shown in italic. The row then measures a pair of models, and $/run counts only its own tokens.

claude-fable-5.1 refuses questions its provider blocks, 1 of 12 in at least one draw. The 1 it never answered (VG#11). Those cells take claude-fable-5.2's score, shown in italic. The row then measures a pair of models, and $/run counts only its own tokens.

claude-opus-5.5 refuses questions its provider blocks, 1 of 12 in at least one draw. The 1 it never answered (TS#10). Those cells take claude-sonnet-5's score, shown in italic. The row then measures a pair of models, and $/run counts only its own tokens.

What the `+-` bar is made of, measured on deepseek-v4-flash-0731 (skill:ml-debug-v2 effort:high budget:64000) over 5 answers to each question, in row units and added in quadrature: between questions 0.066, between answers 0.021, between judges 0.016. They come to 0.071, against 0.083 on a single answer, and that row's own `+-` of 0.075, which is the spread of its 12 cells, is the other way of measuring the same bar. Only the middle part shrinks with more answers; the first needs more questions.

### The judges

We use multiple judges. To avoid bias each judge is read through its own two anchors, so a point
means the same on every judge. To avoid self bias we remove all judgement of models from the same
company, including their own. This is fine because the calibration and the number of judges keep the
mean score about the same. <!-- -- wassname -->

Below we show how each judge grades an off topic answer (should be zero) and an ideal answer (should
be one).

| judge                           |   judgments |   off-topic |   gold |    gap |   leniency |
|:--------------------------------|------------:|------------:|-------:|-------:|-----------:|
| openai/gpt-oss-120b             |        1707 |      -0.016 | +0.996 | +1.012 |     +0.060 |
| google/gemma-4-31b-it           |        1793 |      +0.010 | +0.990 | +0.980 |     -0.001 |
| thinkingmachines/inkling-small  |        1827 |      -0.020 | +0.988 | +1.008 |     -0.002 |
| qwen/qwen3.7-flash              |        1720 |      -0.004 | +0.992 | +0.996 |     -0.020 |
| deepseek/deepseek-v4-flash-0731 |         874 |      -0.008 | +0.997 | +1.005 |     -0.037 |

## Related benchmarks

This bench scores written answers to 12 private ML research questions. These benchmarks
measure related skills under different conditions, so their scores are not directly comparable:

- [FantasticML](https://fantastic-ml.com/leaderboard/): coding agents develop methods on 48 ML research tasks at their highest reasoning effort.
- [TasteVal](https://pzeroresearch.com/work/tasteval/): models choose experiments and interpret results; a fixed coding agent runs them.
- [WeirdML](https://htihle.github.io/weirdml.html): agents implement and improve solutions on unfamiliar ML tasks.
- [Taste-Bench](https://www.wenbo.io/publications/taste-bench/): models choose between two directions at a decision point in an engineering or research task.
<!-- PI/OpenAI -->
