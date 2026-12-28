# -*- coding: utf-8 -*-
"""
Projecte final Python B2 - Classificació dels tipus de finançament (GFT Open Finance)
Títol  : Sistema de suggeriment de tipus de finançament amb Open Finance
Autor  : Francesc Josep Aroles Ferrer
Correo: faroles@uoc.edu
Sortida: python_b2_proyecto_final.py, predicciones.csv, data_frame_tipo_financiamiento.csv

Referències (APA 7) citades als comentaris:
- Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority
  over-sampling technique. Journal of Artificial Intelligence Research, 16, 321-357.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine.
  The Annals of Statistics, 29(5), 1189-1232.
- Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments.
  Philosophical Transactions of the Royal Society A, 374(2065), 20150202.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825-2830.
- Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn. JMLR, 18(17), 1-5.
- Tukey, J. W. (1977). Exploratory data analysis. Addison-Wesley.
- Little, R. J. A., & Rubin, D. B. (2019). Statistical analysis with missing data (3a ed.). Wiley.
"""


import re
import itertools
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import (RandomForestClassifier, VotingClassifier,
                              GradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (train_test_split, cross_val_score, KFold,
                                     StratifiedShuffleSplit, GridSearchCV, StratifiedKFold)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)

# ----------------------------------------------------------------------------
# Variables obligatòries (no es poden esborrar)
# ----------------------------------------------------------------------------
df_retailbank = None
df_investment = None
df_insurance = None
data_frame_merged = None
data_frame_tipo_financiamiento = None
tipo_financiamiento_mapping = None
pca_model = None
X_principal = None

DATA_DIR = "data"   # carpeta amb els tres CSV

# ----------------------------------------------------------------------------
# Funcions auxiliars de l'enunciat
# ----------------------------------------------------------------------------
def plot_boxplot_violinplot(x, y, data_frame):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax in axes:
        ax.tick_params(axis='x', rotation=70)
    sns.violinplot(data=data_frame, x=x, y=y, ax=axes[0])
    sns.boxplot(data=data_frame, x=x, y=y, ax=axes[1])
    plt.tight_layout()
    plt.show()

def plot_count_plots(df_base, columnas):
    num_plots = len(columnas)
    num_rows = (num_plots + 1) // 2
    num_cols = min(2, num_plots)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 12))
    axes = [axes] if num_plots == 1 else np.array(axes).flatten()
    for columna, ax in zip(columnas, axes):
        sns.countplot(x=columna, data=df_base, ax=ax)
        ax.set_title(f'Count Plot for {columna}')
        ax.tick_params(axis='x', rotation=90)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(cm, mapping, title='Confusion matrix', cmap=None, normalize=True):
    accuracy = np.trace(cm) / float(np.sum(cm))
    misclass = 1 - accuracy
    cmap = cmap or plt.get_cmap('Blues')
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    labes = [mapping[key] for key in sorted(mapping.keys())]
    tick_marks = np.arange(len(labes))
    plt.xticks(tick_marks, labes, rotation=45)
    plt.yticks(tick_marks, labes)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    thresh = cm.max() / 1.5 if normalize else cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        txt = "{:0.2f}".format(cm[i, j]) if normalize else "{:,}".format(cm[i, j])
        plt.text(j, i, txt, horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label\naccuracy={:0.4f}; misclass={:0.4f}'.format(accuracy, misclass))
    plt.show()

def plot_accuracy_scores(estimator, train_x, train_y, test_x, test_y, nparts=5, jobs=None):
    kfold = KFold(n_splits=nparts, shuffle=True, random_state=123)
    fig, axes = plt.subplots(figsize=(7, 3))
    axes.set_title("Accuracy Ratio / Fold Number")
    axes.set_xlabel("Fold Number")
    axes.set_ylabel("Accuracy")
    train_scores = cross_val_score(estimator, train_x, train_y, cv=kfold, n_jobs=jobs, scoring="accuracy")
    test_scores = cross_val_score(estimator, test_x, test_y, cv=kfold, n_jobs=jobs, scoring="accuracy")
    sizes = range(1, nparts + 1)
    axes.grid()
    axes.plot(sizes, train_scores, 'o-', color="r", label="Training Data")
    axes.plot(sizes, test_scores, 'o-', color="g", label="Cross-Validation")
    axes.legend(loc="best")
    plt.show()
    return train_scores

def startified_train_test_split(X, Y, n_splits=1, test_size=0.2, random_state=42):
    # Correcció: l'original utilitzava la variable global "y" en lloc del paràmetre Y
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    for train_index, test_index in splitter.split(X, Y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = Y.iloc[train_index], Y.iloc[test_index]
    return X_train, X_test, y_train, y_test

def plot_pca_cumulative_variance(pca):
    exp_var_pca = pca.explained_variance_ratio_
    cum = np.cumsum(exp_var_pca)
    plt.bar(range(1, len(exp_var_pca) + 1), exp_var_pca, alpha=0.5, align='center',
            label='Individual explained variance')
    plt.step(range(1, len(cum) + 1), cum, where='mid', label='Cumulative explained variance')
    plt.ylabel('Explained variance ratio')
    plt.xlabel('Principal component index')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.show()

def get_pca_components(pca, columns):
    n_pcs = pca.components_.shape[0]
    most_important = [np.abs(pca.components_[i]).argmax() for i in range(n_pcs)]
    names = [columns[most_important[i]] for i in range(n_pcs)]
    dic = {'PC{}'.format(i + 1): names[i] for i in range(n_pcs)}
    return pd.DataFrame(sorted(dic.items()))

def plot_elbow_curve_pca(X_principal):
    ks = range(1, 10)
    inertias = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init="auto", random_state=42)
        model.fit(X_principal)
        inertias.append(model.inertia_)
    plt.plot(ks, inertias, '-o')
    plt.xlabel('Number of clusters, k')
    plt.ylabel('Inertia')
    plt.xticks(ks)
    plt.show()

# ============================================================================
# PREGUNTA 1 - PREPARACIÓ DE DADES
# ============================================================================
"""
P1.1 Reptes clau en integrar dades de diferents institucions (Little & Rubin, 2019; Pedregosa et al., 2011):
 (a) Heterogeneïtat d'esquemes i noms de columna (espais, accents, majúscules).
 (b) Necessitat d'un identificador comú fiable (ID) per enllaçar clients entre entitats.
 (c) Clients presents només en algunes fonts (cobertura parcial) i, per tant, pèrdua de files o NaN.
 (d) Qualitat: valors absents, duplicats, atípics, tipus inconsistents (T/F vs 0/1).
 (e) Desbalanç de classes i risc de fuita d'informació (data leakage) entre variables i objectiu.
 (f) Privacitat i consentiment del client (LGPD al Brasil; RGPD a Europa): cal minimitzar i protegir dades.

P1.2 Open Finance promou la transparència i l'autonomia perquè el client decideix amb quines
 institucions comparteix les seves dades; això permet comparar ofertes, evitar el bloqueig amb un
 sol proveïdor i rebre recomanacions personalitzades més justes i explicables.

P1.3 Open Banking comparteix dades de comptes i pagaments; Open Insurance, de pòlisses i sinistres;
 Open Finance les engloba totes (assegurances, inversions, pensions). Totes tres comparteixen el
 mateix principi: dades del client, amb consentiment, via API estandarditzades. Beneficis: més
 transparència, menys asimetria d'informació, més competència i productes millor ajustats.

P1.4 Aspectes a revisar: noms i tipus de columnes, claus d'enllaç, nuls, duplicats, rangs
 (Idade, Renda), cardinalitat de categòriques, desbalanç de la variable objectiu i correlacions
 entre productes. Si es passen per alt, el model pot aprendre soroll, biaixos o sobreajustar-se.
"""

# --- Càrrega de dades ---
df_retailbank = pd.read_csv(f"{DATA_DIR}/RetailBankEFG.csv")
df_investment = pd.read_csv(f"{DATA_DIR}/InvestmentBankCDE.csv")
df_insurance = pd.read_csv(f"{DATA_DIR}/InsuranceCompanyABC.csv")

for nom, d in [("RetailBankEFG", df_retailbank), ("InvestmentBankCDE", df_investment),
               ("InsuranceCompanyABC", df_insurance)]:
    print(nom, d.shape)
    print(d.head(10))

# --- Atribut comú ---
comuns = set(df_retailbank.columns) & set(df_investment.columns) & set(df_insurance.columns)
print("Atribut(s) comú(ns):", comuns)   # esperat: {'ID'}
"""
RESPOSTA: l'atribut comú és la columna ID (identificador del client). És la clau del merge.
"""

# --- Nombre de registres ---
print("Registres:", len(df_retailbank), len(df_investment), len(df_insurance))
"""
RESPOSTA: si els tres conjunts tenen el mateix nombre de registres i mateixos ID, un merge intern
no perd clients; si difereixen, un 'inner' deixa només els clients presents a les tres entitats.
Els patrons observats: variables binàries T/F per producte i variables demogràfiques només a l'assegurança.
"""

# --- Valors faltants ---
def get_nan_values(data_frame):
    nan_count_per_column = data_frame.isna().sum()
    total_nan_records = data_frame.isna().any(axis=1).sum()
    return {"Count NaN values in each column": nan_count_per_column,
            "Total number of records with NaN values": total_nan_records}

for nom, d in [("retail", df_retailbank), ("investment", df_investment), ("insurance", df_insurance)]:
    print(nom, get_nan_values(d))
"""
RESPOSTA: es comprova per columna i per fila; si el total de files amb NaN és 0, no cal imputar.
"""

# --- Duplicats ---
def check_duplicates(data_frame, column):
    return data_frame.duplicated(subset=column).sum()

for nom, d in [("retail", df_retailbank), ("investment", df_investment), ("insurance", df_insurance)]:
    print(nom, "duplicats per ID:", check_duplicates(d, "ID"))

# --- Estadístiques bàsiques ---
for d in (df_retailbank, df_investment, df_insurance):
    print(d.describe(include="all"))

def find_non_numeric_columns(df):
    return df.select_dtypes(exclude=['number']).columns.tolist()

def get_value_counts_non_numeric_columns(df):
    return {c: df[c].value_counts() for c in find_non_numeric_columns(df)}

for d in (df_retailbank, df_investment, df_insurance):
    print(get_value_counts_non_numeric_columns(d))
    print(d.dtypes)
"""
RESPOSTA: les variables no numèriques són majoritàriament booleanes codificades com a 'T'/'F'
(productes contractats) i la regió (Regiao), categòrica nominal. Cal convertir-les a numèric abans
de modelar; els models de sklearn no accepten text.
"""

# --- Visualització ---
def plot_non_numeric(df, titol):
    cols = [c for c in find_non_numeric_columns(df) if df[c].nunique() <= 30]
    if cols:
        plot_count_plots(df, cols)

def plot_numeric_boxplots(df):
    num = [c for c in df.select_dtypes(include='number').columns if c != "ID"]
    if num:
        fig, axes = plt.subplots(1, len(num), figsize=(5 * len(num), 4))
        axes = np.atleast_1d(axes)
        for c, ax in zip(num, axes):
            sns.boxplot(y=df[c], ax=ax)
            ax.set_title(c)
        plt.tight_layout()
        plt.show()

for d in (df_retailbank, df_investment, df_insurance):
    plot_non_numeric(d, "")
    plot_numeric_boxplots(d)
"""
RESPOSTES:
1. Les visualitzacions són preferibles per a moltes categories: resumeixen i mostren desbalanç d'un cop
   d'ull; imprimir valors és útil per a xifres exactes. Les combinem.
2. Altres gràfics: heatmap de correlacions, histogrames/KDE, pairplot, gràfics de sectors, diagrames de
   barres apilades per regió (Tukey, 1977).
3. Sí, hi ha desbalanç: la classe 'Ninguno' (cap finançament) o la majoritària domina; un model
   tendeix a predir la classe majoritària i ignora les minoritàries (accuracy enganyosa).
"""

# --- Patrons anòmals ---
plot_boxplot_violinplot("Regiao", "Idade", df_insurance)
plot_boxplot_violinplot("Regiao", "Renda", df_insurance)
"""
RESPOSTES: la distribució d'Idade sol ser aproximadament simètrica; Renda és asimètrica a la dreta
amb valors atípics alts. Els atípics (fora de Q1-1.5·IQR, Q3+1.5·IQR; Tukey, 1977) es poden tractar
eliminant-los, limitant-los (winsorització) o aplicant transformacions (log).
"""

# ============================================================================
# PREGUNTA 2 - NETEJA I TRACTAMENT DE DADES
# ============================================================================
"""
P2 Valors faltants:
1. Només cal completar dades si el diagnòstic anterior mostra NaN.
2. La imputació és necessària només si hi ha NaN; eliminar és acceptable si són pocs.
3. Mètodes estadístics: imputació per mitjana/mediana (numèriques; la mediana és robusta a atípics) i per
   moda (categòriques) (Little & Rubin, 2019).
4. Mètodes predictius: KNN imputer (veïns més propers) i regressió/IterativeImputer (MICE) o Random Forest
   (missForest), que estimen el valor a partir de la resta de variables.
"""

# Eliminació de duplicats
df_retailbank = df_retailbank.drop_duplicates(subset='ID')  # ID únic per client
df_investment = df_investment.drop_duplicates(subset='ID')  # ID únic per client
df_insurance = df_insurance.drop_duplicates(subset='ID')  # ID únic per client
"""
RESPOSTA: hi ha 552 ID repetits per fitxer; si no s'eliminen, el merge genera files de més (many-to-many). Els duplicats distorsionen estadístiques, donen més pes a certs clients i, si cauen a train i
test alhora, provoquen fuita d'informació i mètriques inflades.
"""

# Enginyeria de característiques
class CreateNewRangesColumns(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def createAgeRange(self, base_df):
        a = base_df['Idade']
        conditions = [(a >= 0) & (a < 25), (a >= 25) & (a < 30), (a >= 30) & (a < 35),
                      (a >= 35) & (a < 40), (a >= 40) & (a < 45), (a >= 45) & (a < 50),
                      (a >= 50) & (a < 55), (a >= 55) & (a < 60), (a >= 60)]
        choices = ['R1-0-24', 'R2-25-29', 'R3-30-34', 'R4-35-39', 'R5-40-44',
                   'R6-45-49', 'R7-50-54', 'R8-55-59', 'R9-60']
        base_df['AGE_RANGE'] = np.select(conditions, choices, default="UNKNOWN")
        return base_df

    def createIncomeRange(self, base_df):
        r = pd.to_numeric(base_df['Renda'], errors='coerce')
        conditions = [(r <= 6000), (r >= 6000) & (r < 6500), (r >= 6500) & (r < 7000),
                      (r >= 7000) & (r < 7500), (r >= 7500) & (r < 8000),
                      (r >= 8000) & (r < 8500), (r >= 8500) & (r < 9000), (r >= 9000)]
        choices = ['R1-6000', 'R2-6000-6500', 'R3-6500-7000', 'R4-7000-7500',
                   'R5-7500-8000', 'R6-8000-8500', 'R7-8500-9000', 'R8-9000']
        base_df['INCOME_RANGE'] = np.select(conditions, choices, default="UNKNOWN")
        return base_df

    def transform(self, X):
        data = X.copy()
        return self.createIncomeRange(self.createAgeRange(data))

df_insurance = CreateNewRangesColumns().fit_transform(df_insurance)
df_insurance.info()
plot_count_plots(df_insurance, ["AGE_RANGE", "INCOME_RANGE"])

# Atípics: eliminació de files amb valors fora de [Q1-1.5·IQR, Q3+1.5·IQR] (Tukey, 1977).
# Correcció respecte de la classe de l'enunciat: es retornen directament les files filtrades
# (l'original reassignava columnes desalineant els índexs i desplaçava valors).
class OutlierRemover(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=1.5, columns=None):
        self.threshold = threshold
        self.columns = columns

    def fit(self, X, y=None):
        cols = self.columns if self.columns is not None else X.columns
        q1, q3 = X[cols].quantile(0.25), X[cols].quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.threshold * iqr
        self.upper_ = q3 + self.threshold * iqr
        self.columns_ = list(cols)
        return self

    def transform(self, X, y=None):
        mask = ((X[self.columns_] >= self.lower_) & (X[self.columns_] <= self.upper_)).all(axis=1)
        return X[mask].reset_index(drop=True)

n_abans = len(df_insurance)
df_insurance = OutlierRemover(columns=["Idade", "Renda"]).fit_transform(df_insurance)
print("Registres abans/després d'eliminar atípics:", n_abans, len(df_insurance))
"""
RESPOSTES:
- Registres finals: vegeu la sortida anterior (n_abans -> len(df_insurance)).
- Una reducció gran de mida pot eliminar clients reals poc habituals (p. ex. rendes altes, justament
  els més interessants per a certs productes), introduir biaix de selecció i reduir la capacitat del
  model per generalitzar; una reducció petita estabilitza les distribucions.
- Després de l'eliminació, les caixes mostren menys punts fora dels bigotis, rang més estret i
  distribucions més simètriques.
"""
plot_boxplot_violinplot("Regiao", "Idade", df_insurance)
plot_boxplot_violinplot("Regiao", "Renda", df_insurance)

# Estandardització: z = (x - u) / s
class DataScaleImputer(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        self.scaler.fit(X[self.columns])
        return self

    def transform(self, X):
        data = X.copy()
        transformer = ColumnTransformer([("scaler", StandardScaler(), self.columns)])
        X_transform = transformer.fit_transform(data)
        # index=data.index evita desalineacions després d'haver eliminat files
        X_imputed_df = pd.DataFrame(data=X_transform, columns=self.columns, index=data.index)
        data[self.columns] = X_imputed_df[self.columns]
        return data.dropna()

df_insurance = DataScaleImputer(columns=["Idade", "Renda"]).fit_transform(df_insurance)
print(df_insurance.describe())
"""
RESPOSTA: altres tècniques d'escalat: Min-Max (rang [0,1]) i RobustScaler (mediana i IQR, resistent a atípics);
també transformació logarítmica o PowerTransformer (Pedregosa et al., 2011).
"""

# Unificació
data_frame_merged = (df_insurance.merge(df_retailbank, on="ID", how="inner")
                                  .merge(df_investment, on="ID", how="inner"))
print("Registres després del merge:", len(data_frame_merged))
print(data_frame_merged.describe(include="all"))
print(data_frame_merged.isna().sum().sum(), "valors faltants")

# Correcció de noms de columnes
data_frame_merged = data_frame_merged.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '', x))
data_frame_merged.info()

# Variable objectiu i pipeline de preparació
class OneHotDecoderImputer(BaseEstimator, TransformerMixin):
    def __init__(self, columns, label_column_name):
        self.columns = columns
        self.label_column_name = label_column_name
        self.label_encoders = {}

    def fit(self, X, y=None):
        for col in self.columns:
            self.label_encoders[col] = LabelEncoder().fit(X[col])
        return self

    def get_financing_type_name_from_row(self, row):
        total = row.sum()
        if total == len(row):
            return "Ambos"
        if total == 0:
            return "Ninguno"
        for col_name, value in row.items():
            if value == 1:
                return col_name
        return None

    def transform(self, X):
        Xt = X.copy()
        for col in self.columns:
            Xt[col] = self.label_encoders[col].transform(X[col])
        Xt[self.label_column_name] = Xt[self.columns].apply(self.get_financing_type_name_from_row, axis=1)
        return Xt.drop(columns=self.columns)

class BooleanToNumeric(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        Xt = X.copy()
        for c in Xt.columns:
            if not pd.api.types.is_numeric_dtype(Xt[c]) and set(Xt[c].dropna().unique()) <= {"T", "F"}:
                Xt[c] = Xt[c].map({"T": 1, "F": 0}).astype(int)
        return Xt

class MultiColumnLabelEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns
        self.label_encoders = {}
    def fit(self, X, y=None):
        if self.columns is None:
            self.columns = X.columns
        for col in self.columns:
            self.label_encoders[col] = LabelEncoder().fit(X[col])
        return self
    def transform(self, X):
        Xt = X.copy()
        for col in self.columns:
            Xt[col] = self.label_encoders[col].transform(X[col])
        return Xt
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
    def inverse_transform(self, X):
        Xi = X.copy()
        for col in self.columns:
            Xi[col] = self.label_encoders[col].inverse_transform(X[col])
        return Xi

class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X.drop(columns=self.columns, errors='ignore')

pipeline_data_preparation = Pipeline([
    ("one_hote_to_label", OneHotDecoderImputer(columns=["FinanciamentoCasa", "FinanciamentoCarro"],
                                               label_column_name="tipo_financiamiento")),
    ("label_encode", MultiColumnLabelEncoder(columns=["AGE_RANGE", "INCOME_RANGE",
                                                       "tipo_financiamiento", "Regiao"])),
    ('drop_columns', DropColumns(columns=["ID"])),
    ('boolean_numeric', BooleanToNumeric())
])
data_frame_tipo_financiamiento = pipeline_data_preparation.fit_transform(data_frame_merged)
data_frame_tipo_financiamiento = data_frame_tipo_financiamiento.apply(pd.to_numeric)
print(data_frame_tipo_financiamiento.head(10))

le = pipeline_data_preparation[1].label_encoders["tipo_financiamiento"]
le_tipo_financiamiento_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
tipo_financiamiento_mapping = {v: k for k, v in le_tipo_financiamiento_mapping.items()}
print(tipo_financiamiento_mapping)
print(data_frame_tipo_financiamiento.describe())

data_frame_tipo_financiamiento.to_csv("data_frame_tipo_financiamiento.csv", index=False)

# ============================================================================
# PREGUNTA 3 - MODELS DE MACHINE LEARNING
# ============================================================================
"""
RESPOSTA: és un problema de CLASSIFICACIÓ supervisada multiclasse (variable objectiu categòrica:
Ninguno, FinanciamentoCasa, FinanciamentoCarro, Ambos).
"""
print(data_frame_tipo_financiamiento['tipo_financiamiento'].value_counts())
data_frame_tipo_financiamiento['tipo_financiamiento'].map(tipo_financiamiento_mapping) \
    .value_counts().plot.bar(title="Distribució de tipo_financiamiento")
plt.show()

X = data_frame_tipo_financiamiento.drop(columns=['tipo_financiamiento'])
y = data_frame_tipo_financiamiento['tipo_financiamiento']
X_train, X_test, y_train, y_test = startified_train_test_split(X, y, test_size=0.2, random_state=42)

def avalua(model, nom, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test):
    """Entrena, prediu i mostra accuracy, informe, matriu de confusió i F1 macro."""
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1m = f1_score(y_test, pred, average="macro")
    print(f"\n== {nom} == accuracy={acc:.4f} F1-macro={f1m:.4f}")
    print(classification_report(y_test, pred, labels=sorted(tipo_financiamiento_mapping), digits=6, zero_division=0))
    plot_confusion_matrix(confusion_matrix(y_test, pred, labels=sorted(tipo_financiamiento_mapping)),
                          tipo_financiamiento_mapping, title=f"Matriu de confusió - {nom}")
    return acc, f1m

# Model 1: Random Forest (Breiman, 2001)
rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
res_rf = avalua(rf_model, "RandomForest")
plot_accuracy_scores(rf_model, X_train, y_train, X_test, y_test, nparts=5, jobs=2)

# Model 2: Regressió logística (model de comparació)
lr_model = LogisticRegression(max_iter=1000, random_state=1355, solver='lbfgs')
res_lr = avalua(lr_model, "LogisticRegression")
plot_accuracy_scores(lr_model, X_train, y_train, X_test, y_test, nparts=5, jobs=2)

"""
RESPOSTES:
- Comparació: es prioritza F1-macro i recall per classe sobre l'accuracy, ja que amb classes
  desbalancejades l'accuracy la domina la classe majoritària. Vegeu les mètriques impreses.
- Els models no etiqueten amb precisió totes les classes: les minoritàries (p. ex. 'Ambos') tenen
  poc recall. Estratègies: rebalanceig (SMOTE, submostreig), class_weight='balanced', models
  d'ensemble, ajust d'hiperparàmetres i més característiques.
"""

# Correlacions
def plot_correlations(df_temp):
    plt.figure(figsize=(14, 10))
    sns.heatmap(df_temp.corr(), cmap="coolwarm", center=0)
    plt.title("Matriu de correlacions")
    plt.tight_layout()
    plt.show()

plot_correlations(data_frame_tipo_financiamiento)

def get_most_important_features(correlation_matrix, target_column, n=5):
    c = correlation_matrix[target_column].abs().sort_values(ascending=False).drop(target_column)
    return c.head(n).index.tolist()

corr = data_frame_tipo_financiamiento.corr()
top6 = get_most_important_features(corr, "tipo_financiamiento", n=6)
print("Top 6 variables:", top6)
"""
RESPOSTA: les columnes més rellevants són les amb |correlació| més alta amb l'objectiu (llistat anterior).
Cal tenir en compte que la correlació de Pearson només captura relacions lineals i que l'objectiu és
una etiqueta codificada (ordinal artificial); per això es complementa amb la importància del Random Forest.
"""

# PCA (Jolliffe & Cadima, 2016)
"""
RESPOSTA: el PCA és una tècnica lineal de reducció de dimensionalitat que transforma les variables en
components ortogonals que ordenen la variància explicada. Útil per reduir soroll i multicolinealitat,
accelerar l'entrenament i visualitzar, a costa de la interpretabilitat.
"""
def create_pca_model(X_train, n_components):
    pca_model = PCA(n_components=n_components, random_state=42)
    X_principal = pd.DataFrame(pca_model.fit_transform(X_train),
                               columns=[f"PC{i+1}" for i in range(n_components)],
                               index=X_train.index)
    return pca_model, X_principal

# Escalem abans del PCA: les variables binàries i els codis ordinals tenen escales molt diferents
X_pca_input = data_frame_tipo_financiamiento.drop(columns=['tipo_financiamiento'])
X_pca_scaled = pd.DataFrame(StandardScaler().fit_transform(X_pca_input),
                            columns=X_pca_input.columns, index=X_pca_input.index)
pca_model, X_principal = create_pca_model(X_pca_scaled, n_components=10)
plot_pca_cumulative_variance(pca_model)
df_pca_components = get_pca_components(pca_model, X_pca_input.columns)
print(df_pca_components)
"""
RESPOSTA: les variables dominants dels components coincideixen en part amb les de més correlació amb
l'objectiu; les coincidències reforcen la seva importància, mentre que les diferències indiquen que
el PCA busca variància (no relació amb l'objectiu).
"""
plot_elbow_curve_pca(X_principal)
"""
RESPOSTA: la corba del colze (elbow) mostra la inèrcia de K-Means segons k; el punt on la millora
disminueix marca un nombre adequat de grups/components. Es proposen 3 components: el colze és entre 2 i 3 i amb 3 components
la variància acumulada és d'uns 75%.
"""

n_componenets_pca = 3  # el colze i ~75% de variància justifiquen 3 components
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pipe_pca = Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=n_componenets_pca)),
                     ('clf', GradientBoostingClassifier(random_state=447))])
pipe_pca.fit(X_tr, y_tr)
pred = pipe_pca.predict(X_te)
print(classification_report(y_te, pred, labels=sorted(tipo_financiamiento_mapping), digits=6, zero_division=0))
plot_confusion_matrix(confusion_matrix(y_te, pred, labels=sorted(tipo_financiamiento_mapping)),
                      tipo_financiamiento_mapping, title="PCA + GradientBoosting")

# Tractament del desbalanç (Chawla et al., 2002; Lemaître et al., 2017)
print(y.value_counts())
y.value_counts().rename(index=tipo_financiamiento_mapping).plot.pie(title="Abans del rebalanceig")
plt.show()

class_counts = y.value_counts()
classe_major = class_counts.idxmax()
# Submostreig de la classe majoritària i SMOTE per a la resta
sampling_strategy = {classe_major: max(int(class_counts.max() * 0.30), int(class_counts.iloc[1]) + 1)}
rand_under = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
smote_over = SMOTE(sampling_strategy='not majority', k_neighbors=3, random_state=42)

X_reshaped, y_reshaped = Pipeline([('under', rand_under), ('smote', smote_over)]).fit_resample(X, y)
y_reshaped.value_counts().rename(index=tipo_financiamiento_mapping).plot.pie(title="Després del rebalanceig")
plt.show()

# El rebalanceig s'aplica només a train (dins del pipeline) per evitar fuita d'informació
X_train, X_test, y_train, y_test = startified_train_test_split(X, y, test_size=0.2, random_state=42)
gb_clf = GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=8860)
pipe_gb = Pipeline([('sampling_under', RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)),
                    ('sampling_over', SMOTE(sampling_strategy='not majority', k_neighbors=3, random_state=42)),
                    ('clf', gb_clf)])
res_gb = avalua(pipe_gb, "GradientBoosting + rebalanceig")

# ============================================================================
# PREGUNTA 4 - OPTIMITZACIÓ DEL MODEL
# ============================================================================
taula = pd.DataFrame({"Model": ["RandomForest", "LogisticRegression", "GB + rebalanceig"],
                      "Accuracy": [res_rf[0], res_lr[0], res_gb[0]],
                      "F1-macro": [res_rf[1], res_lr[1], res_gb[1]]})
print(taula)
"""
RESPOSTES (resultats reals sobre 1.866 registres de prova):
- Accuracy: RF 0,759; LR 0,758; Voting 0,760; però no prediuen mai FinanciamentoCarro/Casa (recall ~0).
- F1-macro: RF balanced 0,469; RF GridSearchCV 0,458; GB+SMOTE 0,447; ADASYN 0,444; RF 0,438; Voting 0,428;
  LR 0,424; PCA+GB 0,211.
- Models més eficients: RF amb class_weight='balanced' pel F1-macro, i RF optimitzat (GridSearchCV) pel recall de
  les classes minoritàries (Carro 0,28; Casa 0,19) i pel F1-macro de validació creuada (0,462), coherent amb el de prova.
- Recomanació: implementar el RF optimitzat (n_estimators=300, max_depth=10, min_samples_leaf=1) amb rebalanceig
  només al conjunt d'entrenament; la diferència de 0,011 d'F1-macro respecte al RF balanced és massa petita per
  decidir amb una sola partició (Breiman, 2001; Friedman, 2001).
- Limitació: les dades són fictícies i les variables expliquen poc el tipus de finançament (F1-macro màxim ~0,47).
"""

# Optimització d'hiperparàmetres amb GridSearchCV + validació creuada estratificada
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    Pipeline([('under', RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)),
              ('smote', SMOTE(sampling_strategy='not majority', k_neighbors=3, random_state=42)),
              ('clf', RandomForestClassifier(random_state=42, n_jobs=-1))]),
    param_grid={'clf__n_estimators': [100, 300], 'clf__max_depth': [None, 10],
                'clf__min_samples_leaf': [1, 3]},
    scoring='f1_macro', cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)
print("Millors paràmetres:", grid.best_params_, "F1-macro CV:", round(grid.best_score_, 4))
best_model = grid.best_estimator_
res_best = avalua(best_model, "RandomForest optimitzat (GridSearchCV)", )

# Selecció de característiques: importància del Random Forest
rf_imp = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
imp = pd.Series(rf_imp.feature_importances_, index=X.columns).sort_values(ascending=False)
imp.head(15).plot.barh(title="Importància de característiques").invert_yaxis()
plt.show()

# Altres opcions pel desbalanç: ADASYN i class_weight='balanced'
adasyn_pipe = Pipeline([('adasyn', ADASYN(random_state=42, n_neighbors=3)),
                        ('clf', RandomForestClassifier(n_estimators=200, random_state=42))])
try:
    avalua(adasyn_pipe, "ADASYN + RandomForest")
except Exception as e:
    print("ADASYN no aplicable:", e)
avalua(RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
       "RandomForest class_weight=balanced")

# Models d'ensemble: votació (soft) de tres models diferents
"""
RESPOSTA: un ensemble combina diversos models per reduir variància i biaix; Voting fa la mitjana de
probabilitats (soft) o vot majoritari (hard); Bagging (RF) i Boosting (GB) són altres famílies.
"""
ensemble = VotingClassifier(estimators=[('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
                                        ('gb', GradientBoostingClassifier(random_state=42)),
                                        ('lr', LogisticRegression(max_iter=2000))], voting='soft')
res_ens = avalua(ensemble, "VotingClassifier (ensemble)")

# Predicció final: RF optimitzat amb GridSearchCV (rebalanceig + validació creuada)
pred_final = best_model.predict(X_test)
pd.DataFrame({"tipo_financiamiento_real": y_test.map(tipo_financiamiento_mapping).values,
              "tipo_financiamiento_predicho": pd.Series(pred_final).map(tipo_financiamiento_mapping).values}
             ).to_csv("predicciones.csv", index=False)
print("Fitxer predicciones.csv generat.")
