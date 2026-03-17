"""
=============================================================================
ANÁLISE EXPLORATÓRIA DE DADOS - UBER RIDE ANALYTICS DASHBOARD 2024
=============================================================================
Autor    : Adilson Costa
Curso    : Introdução à Inteligência Artificial - SCTEC / SENAI SC
Programa : Carreira Tech - Trilha Inteligência Artificial
Dataset  : Uber Ride Analytics Dashboard (Kaggle - yashdevladdha)
  URL    : https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard/data
Data     : Março de 2026
Material : https://colab.research.google.com/drive/1uJEaRiNYOVCxhDDTgSOhIGv4lRzpXOwe
=============================================================================
OBJETIVO
--------
Realizar uma Análise Exploratória de Dados (AED) sobre o conjunto de dados
da Uber (2024) identificando: padrões de utilização do serviço, variações
temporais, características das corridas, comportamento de cancelamento,
avaliações e métodos de pagamento. A AED prepara a base para futura
aplicação de modelos de Inteligência Artificial (regressão e classificação).
=============================================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings('ignore')

# -- Configurações ------------------------------------------------------------
OUTPUT_DIR = '/kaggle/working/visualizacoes'
os.makedirs(OUTPUT_DIR, exist_ok=True)

CORES = {
    'azul_escuro': '#1a237e', 'azul_medio': '#1565c0', 'azul_claro': '#42a5f5',
    'verde':       '#2e7d32', 'vermelho':   '#c62828', 'amarelo':    '#f9a825',
    'roxo':        '#6a1b9a', 'cinza':      '#546e7a',
}
PALETA = list(CORES.values())
sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({'figure.dpi': 150, 'savefig.bbox': 'tight',
                     'savefig.facecolor': 'white'})


def salvar(fig, nome):
    fig.savefig(os.path.join(OUTPUT_DIR, nome))
    plt.close(fig)
    print(f"  ✔ {nome}")


# =============================================================================
# 1. CARREGAMENTO E INSPEÇÃO INICIAL
# =============================================================================
print("=" * 65)
print("  AED - UBER RIDE ANALYTICS DASHBOARD 2024")
print("=" * 65)

CSV = '/kaggle/input/datasets/yashdevladdha/uber-ride-analytics-dashboard/ncr_ride_bookings.csv'
df = pd.read_csv(CSV, parse_dates=['Date'])

print(f"\n[1] VISÃO GERAL DO DATASET")
print(f"    Total de registros : {len(df):,}")
print(f"    Colunas            : {df.shape[1]}")
print(f"    Período            : {df['Date'].min().strftime('%d/%m/%Y')} "
      f"a {df['Date'].max().strftime('%d/%m/%Y')}")

print(f"\n    TIPOS E VALORES NULOS:")
info = pd.DataFrame({'Tipo': df.dtypes, 'Nulos': df.isnull().sum(),
                     '% Nulo': (df.isnull().mean() * 100).round(1)})
print(info.to_string())

print(f"\n    ESTATÍSTICAS DESCRITIVAS (variáveis numéricas):")
num_cols = ['Avg VTAT', 'Avg CTAT', 'Ride Distance', 'Booking Value',
            'Driver Ratings', 'Customer Rating']
print(df[num_cols].describe().round(2).to_string())


# =============================================================================
# 2. LIMPEZA E PREPARAÇÃO
# =============================================================================
print(f"\n[2] LIMPEZA E PREPARAÇÃO")

df['Month']      = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.strftime('%b')
df['DayOfWeek']  = df['Date'].dt.day_name()
df['Hour']       = pd.to_datetime(df['Time'], format='%H:%M', errors='coerce').dt.hour

def turno(h):
    if pd.isna(h):    return 'Indefinido'
    if  0 <= h <  6:  return 'Madrugada'
    if  6 <= h < 12:  return 'Manha'
    if 12 <= h < 18:  return 'Tarde'
    return 'Noite'

df['Turno'] = df['Hour'].apply(turno)

df_ok = df[df['Booking Status'] == 'Completed'].copy()

taxa_ok  = len(df_ok) / len(df) * 100
taxa_cc  = (df['Booking Status'] == 'Cancelled by Customer').sum() / len(df) * 100
taxa_cd  = (df['Booking Status'] == 'Cancelled by Driver').sum()   / len(df) * 100
taxa_inc = (df['Booking Status'] == 'Incomplete').sum()             / len(df) * 100

print(f"    Concluídas         : {len(df_ok):,}  ({taxa_ok:.1f}%)")
print(f"    Cancel. Cliente    : {(df['Booking Status']=='Cancelled by Customer').sum():,}  ({taxa_cc:.1f}%)")
print(f"    Cancel. Motorista  : {(df['Booking Status']=='Cancelled by Driver').sum():,}  ({taxa_cd:.1f}%)")
print(f"    Incompletas        : {(df['Booking Status']=='Incomplete').sum():,}  ({taxa_inc:.1f}%)")


# =============================================================================
# 3. VISUALIZAÇÕES
# =============================================================================
print(f"\n[3] GERANDO VISUALIZAÇÕES...")

# -- FIG 1 -- Status das corridas ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Visão Geral - Status das Corridas', fontsize=14, fontweight='bold')

status_cnt = df['Booking Status'].value_counts()
cores_status = [CORES['verde'], CORES['vermelho'], CORES['cinza'], CORES['amarelo']]
axes[0].pie(status_cnt, labels=status_cnt.index, autopct='%1.1f%%',
            colors=cores_status[:len(status_cnt)], startangle=140,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[0].set_title('Distribuição por Status')

axes[1].barh(status_cnt.index, status_cnt.values, color=cores_status[:len(status_cnt)],
             edgecolor='white')
axes[1].set_xlabel('Quantidade de Corridas')
axes[1].set_title('Quantidade por Status')
for bar, v in zip(axes[1].patches, status_cnt.values):
    axes[1].text(v + 10, bar.get_y() + bar.get_height()/2, f'{v:,}', va='center', fontsize=9)
plt.tight_layout()
salvar(fig, 'fig1_status_corridas.png')

# -- FIG 2 -- Volume mensal ---------------------------------------------------
meses_pt = {1:'Jan',2:'Fev',3:'Mar',4:'Abr',5:'Mai',6:'Jun',
            7:'Jul',8:'Ago',9:'Set',10:'Out',11:'Nov',12:'Dez'}
vol_mes = df.groupby('Month').size().reset_index(name='total')
vol_mes['mes'] = vol_mes['Month'].map(meses_pt)

fig, ax = plt.subplots(figsize=(12, 5))
ax.fill_between(vol_mes['mes'], vol_mes['total'], alpha=0.25, color=CORES['azul_medio'])
ax.plot(vol_mes['mes'], vol_mes['total'], color=CORES['azul_escuro'],
        linewidth=2.5, marker='o', markersize=7)
for x, y in zip(vol_mes['mes'], vol_mes['total']):
    ax.annotate(str(y), (x, y), xytext=(0, 9), textcoords='offset points',
                ha='center', fontsize=8.5)
ax.set_title('Volume Mensal de Reservas (2024)', fontsize=14, fontweight='bold')
ax.set_xlabel('Mes')
ax.set_ylabel('Numero de Reservas')
plt.tight_layout()
salvar(fig, 'fig2_volume_mensal.png')

# -- FIG 3 -- Padrão temporal -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Padrao Temporal das Corridas', fontsize=14, fontweight='bold')

vol_hora = df.groupby('Hour').size()
axes[0].bar(vol_hora.index, vol_hora.values, color=CORES['azul_medio'],
            alpha=0.85, edgecolor='white')
axes[0].set_title('Reservas por Hora do Dia')
axes[0].set_xlabel('Hora')
axes[0].set_ylabel('Quantidade')
axes[0].set_xticks(range(0, 24, 2))

ordem_turno = ['Madrugada', 'Manha', 'Tarde', 'Noite']
vol_turno = df['Turno'].value_counts().reindex(ordem_turno)
cores_t = [CORES['azul_escuro'], CORES['amarelo'], CORES['vermelho'], CORES['azul_claro']]
axes[1].bar(vol_turno.index, vol_turno.values, color=cores_t, edgecolor='white')
axes[1].set_title('Reservas por Turno')
axes[1].set_xlabel('Turno')
axes[1].set_ylabel('Quantidade')
for bar, v in zip(axes[1].patches, vol_turno.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 f'{v:,}', ha='center', fontsize=9)
plt.tight_layout()
salvar(fig, 'fig3_padrao_temporal.png')

# -- FIG 4 -- Tipo de veículo -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Analise por Tipo de Veiculo', fontsize=14, fontweight='bold')

v_cnt = df['Vehicle Type'].value_counts()
axes[0].pie(v_cnt, labels=v_cnt.index, autopct='%1.1f%%',
            colors=PALETA[:len(v_cnt)], startangle=140,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[0].set_title('Participacao por Tipo de Veiculo')

taxa_v = (df[df['Booking Status']=='Completed']['Vehicle Type'].value_counts() /
          df['Vehicle Type'].value_counts() * 100).dropna().sort_values()
bars = axes[1].barh(taxa_v.index, taxa_v.values,
                    color=PALETA[:len(taxa_v)], edgecolor='white')
axes[1].set_title('Taxa de Conclusao por Tipo de Veiculo (%)')
axes[1].set_xlabel('Taxa de Conclusao (%)')
axes[1].axvline(taxa_v.mean(), color='red', linestyle='--', linewidth=1.5,
                label=f'Media: {taxa_v.mean():.1f}%')
axes[1].legend()
for bar, v in zip(bars, taxa_v.values):
    axes[1].text(v + 0.3, bar.get_y() + bar.get_height()/2,
                 f'{v:.1f}%', va='center', fontsize=9)
plt.tight_layout()
salvar(fig, 'fig4_tipo_veiculo.png')

# -- FIG 5 -- Distância e valor -----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Distribuicao de Distancia e Valor da Corrida', fontsize=14, fontweight='bold')

axes[0].hist(df_ok['Ride Distance'], bins=40, color=CORES['azul_medio'],
             alpha=0.82, edgecolor='white')
axes[0].axvline(df_ok['Ride Distance'].median(), color=CORES['vermelho'],
                linestyle='--', linewidth=2,
                label=f"Mediana: {df_ok['Ride Distance'].median():.1f} km")
axes[0].set_title('Distribuicao da Distancia (km)')
axes[0].set_xlabel('Distancia (km)')
axes[0].set_ylabel('Frequencia')
axes[0].legend()

axes[1].hist(df_ok['Booking Value'], bins=40, color=CORES['roxo'],
             alpha=0.82, edgecolor='white')
axes[1].axvline(df_ok['Booking Value'].median(), color=CORES['amarelo'],
                linestyle='--', linewidth=2,
                label=f"Mediana: {df_ok['Booking Value'].median():.0f}")
axes[1].set_title('Distribuicao do Valor da Reserva')
axes[1].set_xlabel('Valor')
axes[1].set_ylabel('Frequencia')
axes[1].legend()
plt.tight_layout()
salvar(fig, 'fig5_distancia_valor.png')

# -- FIG 6 -- Valor médio + pagamento -----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Valor Medio e Metodo de Pagamento', fontsize=14, fontweight='bold')

val_veiculo = df_ok.groupby('Vehicle Type')['Booking Value'].mean().sort_values()
bars = axes[0].barh(val_veiculo.index, val_veiculo.values,
                    color=PALETA[:len(val_veiculo)], edgecolor='white')
axes[0].set_title('Valor Medio por Tipo de Veiculo')
axes[0].set_xlabel('Valor Medio')
for bar, v in zip(bars, val_veiculo.values):
    axes[0].text(v + 5, bar.get_y() + bar.get_height()/2,
                 f'{v:.0f}', va='center', fontsize=9)

pag_cnt = df_ok['Payment Method'].value_counts()
axes[1].pie(pag_cnt, labels=pag_cnt.index, autopct='%1.1f%%',
            colors=PALETA[2:2+len(pag_cnt)], startangle=90,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[1].set_title('Metodos de Pagamento (corridas concluidas)')
plt.tight_layout()
salvar(fig, 'fig6_valor_pagamento.png')

# -- FIG 7 -- Cancelamentos ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Analise de Cancelamentos', fontsize=14, fontweight='bold')

mc = df[df['Reason for cancelling by Customer'].notna() &
        (df['Reason for cancelling by Customer'] != '')][
        'Reason for cancelling by Customer'].value_counts()
axes[0].barh(mc.index, mc.values, color=CORES['vermelho'], alpha=0.8, edgecolor='white')
axes[0].set_title('Motivos de Cancelamento pelo Cliente')
axes[0].set_xlabel('Quantidade')
for bar, v in zip(axes[0].patches, mc.values):
    axes[0].text(v + 1, bar.get_y() + bar.get_height()/2,
                 str(v), va='center', fontsize=9)

md = df[df['Driver Cancellation Reason'].notna() &
        (df['Driver Cancellation Reason'] != '')][
        'Driver Cancellation Reason'].value_counts()
axes[1].barh(md.index, md.values, color=CORES['amarelo'], alpha=0.9, edgecolor='white')
axes[1].set_title('Motivos de Cancelamento pelo Motorista')
axes[1].set_xlabel('Quantidade')
for bar, v in zip(axes[1].patches, md.values):
    axes[1].text(v + 1, bar.get_y() + bar.get_height()/2,
                 str(v), va='center', fontsize=9)
plt.tight_layout()
salvar(fig, 'fig7_cancelamentos.png')

# -- FIG 8 -- Avaliações ------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Analise de Avaliacoes', fontsize=14, fontweight='bold')

for ax, col, titulo, cor in [
    (axes[0], 'Driver Ratings',   'Avaliacao do Motorista', CORES['azul_medio']),
    (axes[1], 'Customer Rating',  'Avaliacao do Cliente',   CORES['verde']),
]:
    cnt = df_ok[col].value_counts().sort_index()
    ax.bar(cnt.index.astype(str), cnt.values, color=cor, edgecolor='white', width=0.6)
    ax.set_xlabel('Nota')
    ax.set_ylabel('Quantidade')
    media = df_ok[col].mean()
    for bar, v in zip(ax.patches, cnt.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(v), ha='center', fontsize=9)
    ax.set_title(f'{titulo}\n(Media: {media:.2f} / 5.0)')
plt.tight_layout()
salvar(fig, 'fig8_avaliacoes.png')

# -- FIG 9 -- Dispersão -------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6))
for i, vt in enumerate(df_ok['Vehicle Type'].unique()):
    m = df_ok['Vehicle Type'] == vt
    ax.scatter(df_ok.loc[m, 'Ride Distance'], df_ok.loc[m, 'Booking Value'],
               alpha=0.4, s=15, label=vt, color=PALETA[i])
z = np.polyfit(df_ok['Ride Distance'], df_ok['Booking Value'], 1)
xr = np.linspace(df_ok['Ride Distance'].min(), df_ok['Ride Distance'].max(), 100)
ax.plot(xr, np.poly1d(z)(xr), 'k--', linewidth=2, label='Tendencia linear')
ax.set_title('Relacao Distancia x Valor da Corrida por Tipo de Veiculo',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Distancia (km)')
ax.set_ylabel('Valor da Reserva')
ax.legend(loc='upper left', fontsize=8.5)
plt.tight_layout()
salvar(fig, 'fig9_dispersao_distancia_valor.png')

# -- FIG 10 -- Correlação -----------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
num_df = df_ok[['Avg VTAT', 'Avg CTAT', 'Ride Distance',
                'Booking Value', 'Driver Ratings', 'Customer Rating']].corr()
mascara = np.triu(np.ones_like(num_df, dtype=bool))
sns.heatmap(num_df, mask=mascara, annot=True, fmt='.2f', cmap='Blues',
            center=0, vmin=-1, vmax=1, linewidths=0.5, ax=ax, annot_kws={'size': 10})
ax.set_title('Matriz de Correlacao - Variaveis Numericas',
             fontsize=14, fontweight='bold')
plt.tight_layout()
salvar(fig, 'fig10_correlacao.png')


# =============================================================================
# 4. SUMÁRIO DOS INSIGHTS
# =============================================================================
print(f"\n[4] PRINCIPAIS INSIGHTS")
print(f"    Total de reservas       : {len(df):,}")
print(f"    Taxa de conclusao       : {taxa_ok:.1f}%")
print(f"    Cancelamento - cliente  : {taxa_cc:.1f}%")
print(f"    Cancelamento - motorista: {taxa_cd:.1f}%")
print(f"    Tipo de veiculo lider   : {df['Vehicle Type'].value_counts().index[0]}")
print(f"    Distancia mediana       : {df_ok['Ride Distance'].median():.1f} km")
print(f"    Valor mediano           : {df_ok['Booking Value'].median():.0f}")
print(f"    Avaliacao motorista     : {df_ok['Driver Ratings'].mean():.2f} / 5.0")
print(f"    Avaliacao cliente       : {df_ok['Customer Rating'].mean():.2f} / 5.0")
print(f"    Pagamento preferido     : {df_ok['Payment Method'].value_counts().index[0]}")
r = df_ok['Ride Distance'].corr(df_ok['Booking Value'])
print(f"    Correlacao dist./valor  : {r:.3f}")

print(f"\n[5] POTENCIAL PARA MODELOS DE IA")
print(f"    Regressao     : Prever Booking Value com base em Ride Distance, Avg CTAT, Vehicle Type")
print(f"    Classificacao : Prever Booking Status (concluida vs cancelada)")
print(f"    Clusterizacao : Segmentar perfis de uso por veiculo, turno e distancia")

print(f"\n{'='*65}")
print(f"  Analise concluida. Visualizacoes salvas em /kaggle/working/visualizacoes/")
print(f"{'='*65}")
