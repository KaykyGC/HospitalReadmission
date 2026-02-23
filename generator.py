"""
generator.py
------------
Gerador de dados sintéticos hospitalares para o projeto de predição de readmissão.
Adaptado do pipeline ETL original (CM.py) com variáveis clínicas adicionais.
"""

import pandas as pd
import numpy as np
import os
from faker import Faker

fake = Faker('pt_BR')

# ─── CONFIGURAÇÕES ────────────────────────────────────────────────────────────

START_DATE   = pd.to_datetime('01-01-2024', format='%d-%m-%Y')
END_DATE     = pd.to_datetime('31-12-2024', format='%d-%m-%Y')
NUM_PACIENTES = 2000  # Mais registros = modelo mais robusto

# ─── TABELAS DE REFERÊNCIA ────────────────────────────────────────────────────

tabela_precos = {
    'Oncologia':         {'cons': 523.42, 'trat_nome': 'Sessão de Quimioterapia',  'trat_valor': 1856.32},
    'Dermatologia':      {'cons': 365.85, 'trat_nome': 'Cauterização de Lesão',    'trat_valor': 266.45},
    'Pneumologia':       {'cons': 412.30, 'trat_nome': 'Espirometria Completa',    'trat_valor': 245.88},
    'Cardiologia':       {'cons': 468.75, 'trat_nome': 'Ecocardiograma',           'trat_valor': 634.20},
    'Neurologia':        {'cons': 615.50, 'trat_nome': 'Eletroencefalograma',      'trat_valor': 328.90},
    'Gastroenterologia': {'cons': 425.60, 'trat_nome': 'Endoscopia Digestiva',     'trat_valor': 1344.92},
    'Ortopedia':         {'cons': 385.40, 'trat_nome': 'Infiltração Articular',    'trat_valor': 845.55},
    'Oftalmologia':      {'cons': 312.15, 'trat_nome': 'Mapeamento de Retina',     'trat_valor': 287.66},
    'Fisioterapia':      {'cons': 165.80, 'trat_nome': 'Sessão de Reabilitação',   'trat_valor': 118.45},
    'Psiquiatria':       {'cons': 532.10, 'trat_nome': 'Estimulação Magnética',    'trat_valor': 489.90},
    'Pediatria':         {'cons': 345.50, 'trat_nome': 'Nebulização Assistida',    'trat_valor': 45.30},
}

medicos_db = {
    'Oncologia':         ['Dr. Alves', 'Dra. Martins'],
    'Dermatologia':      ['Dra. Carvalho', 'Dr. Souza'],
    'Pneumologia':       ['Dr. Lima', 'Dra. Rocha'],
    'Cardiologia':       ['Dr. Ferreira', 'Dra. Costa'],
    'Neurologia':        ['Dra. Oliveira', 'Dr. Santos'],
    'Gastroenterologia': ['Dr. Pereira', 'Dra. Mendes'],
    'Ortopedia':         ['Dr. Barbosa', 'Dra. Ribeiro'],
    'Oftalmologia':      ['Dra. Nunes', 'Dr. Gomes'],
    'Fisioterapia':      ['Dr. Teixeira', 'Dra. Araújo'],
    'Psiquiatria':       ['Dra. Freitas', 'Dr. Moreira'],
    'Pediatria':         ['Dr. Cunha', 'Dra. Pinto'],
}

# Clínicas de alto risco para readmissão (baseado em literatura clínica)
CLINICAS_ALTO_RISCO = {'Oncologia', 'Cardiologia', 'Neurologia', 'Pneumologia'}

lista_convenios = ["Unimed", "Bradesco", "Sulamerica", "Amil", "Golden Cross", "Particular"]

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def random_dates(start, end, n):
    """Gera datas aleatórias dentro de um intervalo, com horário comercial."""
    days = np.random.randint(0, (end - start).days, n)
    dates = start + pd.to_timedelta(days, unit='D')
    hours   = np.random.randint(8, 19, n)
    minutes = np.random.randint(0, 60, n)
    seconds = np.random.randint(0, 60, n)
    return dates + pd.to_timedelta(hours, unit='h') \
                 + pd.to_timedelta(minutes, unit='m') \
                 + pd.to_timedelta(seconds, unit='s')


def calcular_prob_readmissao(clinica, idade, num_visitas, num_comorbidades, dias_internacao, tipo):
    """
    Calcula probabilidade de readmissão em 30 dias baseada em fatores clínicos.
    Lógica inspirada no LACE Index (Literature-based readmission model).
    """
    prob = 0.10  # base

    # Fator clínica
    if clinica in CLINICAS_ALTO_RISCO:
        prob += 0.18

    # Fator idade
    if idade >= 75:
        prob += 0.15
    elif idade >= 60:
        prob += 0.08

    # Fator histórico de visitas (multimorbidade)
    if num_visitas >= 5:
        prob += 0.12
    elif num_visitas >= 3:
        prob += 0.06

    # Fator comorbidades
    if num_comorbidades >= 3:
        prob += 0.10
    elif num_comorbidades >= 2:
        prob += 0.05

    # Fator internação longa
    if dias_internacao >= 7:
        prob += 0.08

    # Fator tipo (tratamentos são mais complexos)
    if tipo == 'Tratamento':
        prob += 0.05

    return min(prob, 0.85)  # teto de 85%

# ─── GERAÇÃO PRINCIPAL ────────────────────────────────────────────────────────

def gerar_dados(n=NUM_PACIENTES, seed=42):
    np.random.seed(seed)
    Faker.seed(seed)

    datas      = random_dates(START_DATE, END_DATE, n)
    lista_clinicas = list(tabela_precos.keys())

    registros = []

    print(f"Gerando {n} registros sintéticos...")

    for i in range(n):
        # Dados demográficos
        sexo = np.random.choice(['M', 'F'])
        nome = fake.name_male() if sexo == 'M' else fake.name_female()
        clinica = np.random.choice(lista_clinicas)
        idade = np.random.randint(0, 15) if clinica == 'Pediatria' else np.random.randint(15, 91)

        # Tipo de atendimento
        tipo = np.random.choice(['Consulta', 'Tratamento'], p=[0.65, 0.35])
        if tipo == 'Consulta':
            procedimento = 'Consulta Eletiva'
            valor = tabela_precos[clinica]['cons']
        else:
            procedimento = tabela_precos[clinica]['trat_nome']
            valor = tabela_precos[clinica]['trat_valor']

        # ── NOVAS VARIÁVEIS CLÍNICAS ──────────────────────────────────────────
        # Distribuições ajustadas para refletir realidade hospitalar
        num_visitas_anteriores = int(np.random.exponential(scale=2.5))
        num_visitas_anteriores = min(num_visitas_anteriores, 15)

        num_comorbidades = int(np.random.exponential(scale=1.2))
        num_comorbidades = min(num_comorbidades, 6)

        # Internações mais longas em clínicas de risco
        if clinica in CLINICAS_ALTO_RISCO:
            dias_internacao = int(np.random.exponential(scale=5)) + 1
        else:
            dias_internacao = int(np.random.exponential(scale=2)) + 1
        dias_internacao = min(dias_internacao, 30)

        # Variável alvo: readmissão em 30 dias
        prob = calcular_prob_readmissao(
            clinica, idade, num_visitas_anteriores,
            num_comorbidades, dias_internacao, tipo
        )
        readmitido_30d = int(np.random.choice([0, 1], p=[1 - prob, prob]))

        # Status financeiro
        setor = np.random.choice(
            ['Recepção', 'Atendimento', 'Faturamento', 'Em trânsito'],
            p=[0.10, 0.30, 0.50, 0.10]
        )
        if setor in ['Recepção', 'Atendimento', 'Em trânsito']:
            status_fin = 'Aberto'
        else:
            status_fin = np.random.choice(
                ['Pago', 'Glosa Parcial', 'Glosa Total', 'Auditoria'],
                p=[0.70, 0.15, 0.10, 0.05]
            )

        registros.append({
            'id_paciente':           str(fake.unique.random_int(min=1, max=999999)).zfill(6),
            'nome':                  nome,
            'sexo':                  sexo,
            'idade':                 idade,
            'convenio':              np.random.choice(lista_convenios),
            'clinica':               clinica,
            'medico':                np.random.choice(medicos_db[clinica]),
            'tipo':                  tipo,
            'procedimento':          procedimento,
            'valor_r$':              round(valor, 2),
            'dias_internacao':       dias_internacao,
            'num_visitas_anteriores':num_visitas_anteriores,
            'num_comorbidades':      num_comorbidades,
            'setor':                 setor,
            'status_financeiro':     status_fin,
            'readmitido_30d':        readmitido_30d,   # TARGET
            'data':                  pd.Series(datas).iloc[i].strftime('%d/%m/%Y'),
            'hora':                  pd.Series(datas).iloc[i].strftime('%H:%M:%S'),
        })

    df = pd.DataFrame(registros)
    print(f"[OK] {len(df)} registros gerados.")
    print(f"  Taxa de readmissao: {df['readmitido_30d'].mean():.1%}")
    return df


if __name__ == '__main__':
    df = gerar_dados()
    out = os.path.join(os.path.dirname(__file__), '..', 'data', 'pacientes.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[OK] CSV salvo em: {os.path.abspath(out)}")
    print(df.head())
