# HealthCare Schedule Planning

Projeto inicial de **aprendizado por reforço** para planejar escalas de
profissionais de saúde. O agente deve distribuir profissionais por turno,
atendendo à demanda de pacientes e respeitando restrições legais e de bem-estar.

## Objetivos

- Modelar a demanda de pacientes por turno.
- Representar profissionais, turnos, disponibilidade e restrições.
- Treinar um agente de aprendizado por reforço para criar escalas viáveis.
- Avaliar qualidade da escala, cobertura da demanda e respeito às restrições.

## Estrutura do projeto

```text
.
├── pyproject.toml  # Metadados, dependências e grupos do uv
├── src/
│   ├── data/                      
│   │   ├─── raw                   # Bases CSV do projeto
│   │   └─── processed             # Bases CSV processadas 
│   ├── notebooks/
│   │    ├─── gymnasium_rooms/health_gym_room.py  # Notebook que cria o ambiente principal de treinamento do modelo
│   │    ├─── 01_EDA.ipynb                        # Notebook inicial de exploração de dados
│   │    └─── 02_agent_training.ipynb             # Notebook de treinamento do agente  
│   └── healthcare_schedule_planning/
│       └── __init__.py                # Ponto de entrada inicial
└── README.md
```

## Requisitos

- Python 3.12 (`.python-version` fixa essa versão)
- [uv](https://docs.astral.sh/uv/) instalado

O `uv` pode baixar a versão correta do Python e criar o ambiente virtual
`.venv` automaticamente.


## Bases de dados

Os arquivos CSV disponíveis em `src/data/raw` são:

- `staff_scheduling_dataset.csv`
- `cleveland_shifts.csv`
- `cleveland_cancel_logs.csv`
- `cleveland_booking_logs.csv`

Fonte original:
[Healthcare Staff Scheduling](https://www.kaggle.com/code/issraamahmoud/healthcare-staff-scheduling/input).

## Passo a Passo
1. Explorar e documentar as colunas das bases CSV.
2. Definir o espaço de estados, ações e recompensas.
3. Criar um ambiente compatível com Gymnasium.
4. Implementar uma política inicial e um agente de referência.
5. Treinar, avaliar e comparar estratégias.