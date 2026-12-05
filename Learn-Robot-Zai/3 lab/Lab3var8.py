import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
import warnings

warnings.filterwarnings('ignore')

col_names = [
    'state', 'county', 'community', 'communityname', 'fold',
    'population', 'householdsize', 'racepctblack', 'racePctWhite', 'racePctAsian', 'racePctHisp',
    'agePct12t21', 'agePct12t29', 'agePct16t24', 'agePct65up', 'numbUrban', 'pctUrban',
    'medIncome', 'pctWWage', 'pctWFarmSelf', 'pctWInvInc', 'pctWSocSec', 'pctWPubAsst',
    'pctWRetire', 'medFamInc', 'perCapInc', 'whitePerCap', 'blackPerCap', 'indianPerCap',
    'AsianPerCap', 'OtherPerCap', 'HispPerCap', 'NumUnderPov', 'PctPopUnderPov',
    'PctLess9thGrade', 'PctNotHSGrad', 'PctBSorMore', 'PctUnemployed', 'PctEmploy',
    'PctEmplManu', 'PctEmplProfServ', 'PctOccupManu', 'PctOccupMgmtProf', 'MalePctDivorce',
    'MalePctNevMarr', 'FemalePctDiv', 'TotalPctDiv', 'PersPerFam', 'PctFam2Par',
    'PctKids2Par', 'PctYoungKids2Par', 'PctTeen2Par', 'PctWorkMomYoungKids', 'PctWorkMom',
    'NumIlleg', 'PctIlleg', 'NumImmig', 'PctImmigRecent', 'PctImmigRec5', 'PctImmigRec8',
    'PctImmigRec10', 'PctRecentImmig', 'PctRecImmig5', 'PctRecImmig8', 'PctRecImmig10',
    'PctSpeakEnglOnly', 'PctNotSpeakEnglWell', 'PctLargHouseFam', 'PctLargHouseOccup',
    'PersPerOccupHous', 'PersPerOwnOccHous', 'PersPerRentOccHous', 'PctPersOwnOccup',
    'PctPersDenseHous', 'PctHousLess3BR', 'MedNumBR', 'HousVacant', 'PctHousOccup',
    'PctHousOwnOcc', 'PctVacantBoarded', 'PctVacMore6Mos', 'MedYrHousBuilt', 'PctHousNoPhone',
    'PctWOFullPlumb', 'OwnOccLowQuart', 'OwnOccMedVal', 'OwnOccHiQuart', 'RentLowQ',
    'RentMedian', 'RentHighQ', 'MedRent', 'MedRentPctHousInc', 'MedOwnCostPctInc',
    'MedOwnCostPctIncNoMtg', 'NumInShelters', 'NumStreet', 'PctForeignBorn', 'PctBornSameState',
    'PctSameHouse85', 'PctSameCity85', 'PctSameState85', 'LemasSwornFT', 'LemasSwFTPerPop',
    'LemasSwFTFieldOps', 'LemasSwFTFieldPerPop', 'LemasTotalReq', 'LemasTotReqPerPop',
    'PolicReqPerOffic', 'PolicPerPop', 'RacialMatchCommPol', 'PctPolicWhite', 'PctPolicBlack',
    'PctPolicHisp', 'PctPolicAsian', 'PctPolicMinor', 'OfficAssgnDrugUnits', 'NumKindsDrugsSeiz',
    'PolicAveOTWorked', 'LandArea', 'PopDens', 'PctUsePubTrans', 'PolicCars', 'PolicOperBudg',
    'LemasPctPolicOnPatr', 'LemasGangUnitDeploy', 'LemasPctOfficDrugUn', 'PolicBudgPerPop',
    'ViolentCrimesPerPop'
]

df = pd.read_csv('communities.data', names=col_names, na_values='?')
drop_cols = ['state', 'county', 'community', 'communityname', 'fold']
df = df.drop(columns=drop_cols, errors='ignore')
df = df.dropna()
print(f"Размер выборки после удаления пропусков: {df.shape}", flush=True)

X = df.drop('ViolentCrimesPerPop', axis=1).values
y = df['ViolentCrimesPerPop'].values

def manual_train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    n = X.shape[0]
    indices = np.random.permutation(n)
    test_n = int(n * test_size)
    test_idx = indices[:test_n]
    train_idx = indices[test_n:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

X_train, X_test, y_train, y_test = manual_train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}", flush=True)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)

mse_train_lin = mean_squared_error(y_train, lin_reg.predict(X_train_scaled))
mse_test_lin = mean_squared_error(y_test, lin_reg.predict(X_test_scaled))

print(f"\n--- Линейная регрессия ---", flush=True)
print(f"MSE Train: {mse_train_lin:.6f}", flush=True)
print(f"MSE Test:  {mse_test_lin:.6f}", flush=True)

degrees = list(range(1, 3))
train_errors_poly = []
test_errors_poly = []
valid_degrees = []

print(f"\n--- Полиномиальная регрессия ---", flush=True)
for d in degrees:
    try:
        print(f"  Обработка degree={d}...", flush=True)
        model = make_pipeline(
            PolynomialFeatures(degree=d, include_bias=False),
            StandardScaler(),
            LinearRegression()
        )
        model.fit(X_train, y_train)

        mse_tr = mean_squared_error(y_train, model.predict(X_train))
        mse_te = mean_squared_error(y_test, model.predict(X_test))

        train_errors_poly.append(mse_tr)
        test_errors_poly.append(mse_te)
        valid_degrees.append(d)
        print(f"  Degree {d}: Train MSE={mse_tr:.6f}, Test MSE={mse_te:.6f}", flush=True)
    except MemoryError:
        print(f"  Degree {d}: пропущено (не хватило памяти)", flush=True)
        break

alphas = np.logspace(-3, 4, 20)
train_errors_ridge = []
test_errors_ridge = []

print(f"\n--- Ridge Регрессия (подбор alpha) ---", flush=True)
best_alpha = None
best_test_mse = float('inf')

for a in alphas:
    ridge = Ridge(alpha=a)
    ridge.fit(X_train_scaled, y_train)

    mse_tr = mean_squared_error(y_train, ridge.predict(X_train_scaled))
    mse_te = mean_squared_error(y_test, ridge.predict(X_test_scaled))

    train_errors_ridge.append(mse_tr)
    test_errors_ridge.append(mse_te)

    if mse_te < best_test_mse:
        best_test_mse = mse_te
        best_alpha = a

print(f"Лучшая alpha: {best_alpha:.4f}, Test MSE: {best_test_mse:.6f}", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(valid_degrees, train_errors_poly, 'o-', label='Train MSE')
axes[0].plot(valid_degrees, test_errors_poly, 's-', label='Test MSE')
axes[0].set_xlabel('Степень полинома')
axes[0].set_ylabel('MSE')
axes[0].set_title('MSE vs степень полинома')
axes[0].legend()
axes[0].grid(True)
axes[0].set_yscale('log')

axes[1].plot(alphas, train_errors_ridge, 'o-', label='Train MSE')
axes[1].plot(alphas, test_errors_ridge, 's-', label='Test MSE')
axes[1].axvline(x=best_alpha, color='red', linestyle='--',
                label=f'Best alpha = {best_alpha:.4f}')
axes[1].set_xlabel('Alpha (коэффициент регуляризации)')
axes[1].set_ylabel('MSE')
axes[1].set_title('MSE vs alpha (Ridge)')
axes[1].set_xscale('log')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('lab3_graphs.png', dpi=150, bbox_inches='tight')
print("\nГрафики сохранены в файл: lab3_graphs.png", flush=True)

try:
    plt.show()
except Exception as e:
    print(f"Окно не открылось (бэкенд Agg): {e}", flush=True)