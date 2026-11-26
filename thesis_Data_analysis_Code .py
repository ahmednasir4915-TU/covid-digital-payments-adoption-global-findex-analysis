"""
Digital Payments Adoption and the COVID-19 Pandemic: Evidence from Global Findex Microdata, 2014-2024
Master's thesis, Muhammad Ahmed Nasir, TU Ilmenau.

This script reproduces the numbers of Chapters 4 and 6 from the original data files (Tab. 8 and the economy-level
figures in Sections 4.5 and 6.5 follow from the sheet Economy_shares):
  1. builds the outcome "made a digital payment" from questions asked in all four Findex rounds,
  2. selects the sample (low- and middle-income economies in all four rounds),
  3. estimates the weighted logit with economy fixed effects and a broken time trend (equation 3),
  4. computes the speeds of adoption (average marginal effects, percentage points per year) and the tests of H1 and H2,
  5. writes the Excel file with all tables and the figure for Chapter 6.

Input files (same folder, or give the folder as first argument):
  micro_world_2014.csv            Global Findex 2014 microdata (World Bank Microdata Library, WLD_2014_FINDEX)
  micro_world_2017.csv            Global Findex 2017 microdata (WLD_2017_FINDEX)
  micro_world_139countries.csv    Global Findex 2021 microdata (WLD_2021_FINDEX, includes the 2022 fieldwork)
  findex_microdata_2025_labelled_update112425.csv   Global Findex 2025 microdata (2024 round)
  GlobalFindexDatabase2025.xlsx   published Global Findex Database 2025 (income groups and published indicator)
  survey_mode.csv                 phone interviews in 2021 and 2024 by economy (Table A.1 of the 2021 methodology
                                  and of Klapper et al. 2025)
Run:  python3 thesis_analysis.py [folder]
Requires: pandas, numpy, statsmodels, openpyxl, matplotlib
"""
import sys, os, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings('ignore')
D = sys.argv[1] if len(sys.argv) > 1 else '.'
P = lambda f: os.path.join(D, f)
FILES = {2014: 'micro_world_2014.csv', 2017: 'micro_world_2017.csv',
         2021: 'micro_world_139countries.csv', 2024: 'findex_microdata_2025_labelled_update112425.csv'}

# ------------------------------------------------------------------ 1. outcome, harmonised over rounds
def yes(s): return s == 1
def build(d, yr):
    acc = d.account == 1
    if yr == 2014:
        util = yes(d.q31b) | yes(d.q31c); rem = yes(d.q27b) | yes(d.q27c); onl = yes(d.q16)
        female = d.female == 2          # 2014 and 2017: 1 = male, 2 = female
    elif yr == 2017:
        util = yes(d.fin31a) | yes(d.fin31b); rem = yes(d.fin27a) | yes(d.fin27b)
        onl = yes(d.fin14a) | (yes(d.fin14b) & yes(d.fin14c)); female = d.female == 2
    elif yr == 2021:
        util = yes(d.fin31a) | yes(d.fin31b); rem = yes(d.fin27_1)
        onl = yes(d.fin14a) | (yes(d.fin14b) & yes(d.fin14c)); female = d.female == 1   # 2021, 2024: 1 = female
    else:
        util = yes(d.fin31a) | yes(d.fin31b); rem = yes(d.fin28)
        onl = yes(d.fin26a) | (yes(d.fin26b) & yes(d.fin27)); female = d.female == 1
    out = pd.DataFrame({'round': yr, 'year': d['year'] if 'year' in d else yr, 'economycode': d.economycode,
                        'economy': d.economy, 'wgt': d.wgt, 'female': female.astype(int), 'age': d.age,
                        'educ': d.educ, 'inc_q': d.inc_q, 'account': acc.astype(int),
                        'util': (util & acc).astype(int), 'rem': (rem & acc).astype(int), 'onl': (onl & acc).astype(int)})
    out['made'] = ((out.util + out.rem + out.onl) > 0).astype(int)
    return out
# economies without the questions used for the outcome in at least one round (abridged 2024 questionnaire,
# no payment questions in Russia 2024, remittance question missing in 2017 or 2021)
EXCLUDE = {'DZA', 'CHN', 'IRN', 'LBY', 'MUS', 'UKR', 'RUS', 'IRQ'}
raw = {yr: pd.read_csv(P(f), low_memory=False, encoding='latin1') for yr, f in FILES.items()}
A = pd.concat([build(d, yr) for yr, d in raw.items()], ignore_index=True)

pub = pd.read_excel(P('GlobalFindexDatabase2025.xlsx'), sheet_name='Data', header=0).iloc[1:]  # 2nd row = labels
pub = pub[pub['group'] == 'all']
inc = pub[pub.year.astype(str) == '2024'].set_index('codewb').incomegroupwb24
LMIC = set(inc[inc.isin(['Low income', 'Lower middle income', 'Upper middle income'])].index)
A['income_group'] = A.economycode.map(inc)
S = A[A.economycode.isin(LMIC) & ~A.economycode.isin(EXCLUDE)]
n_rounds = S.groupby('economycode')['round'].nunique()
S = S[S.economycode.isin(n_rounds[n_rounds == 4].index)]
S = S[S.educ.isin([1, 2, 3]) & S.inc_q.isin([1, 2, 3, 4, 5]) & S.age.notna()].copy()
mode = pd.read_csv(P('survey_mode.csv')).set_index('economycode')
assert set(S.economycode) <= set(mode.index), 'survey mode missing for some economies'
S['phone'] = 0
S.loc[S['round'] == 2021, 'phone'] = S.loc[S['round'] == 2021, 'economycode'].map(mode.phone_2021)
S.loc[S['round'] == 2024, 'phone'] = S.loc[S['round'] == 2024, 'economycode'].map(mode.phone_2024)
print('sample:', len(S), 'adults,', S.economycode.nunique(), 'economies')

# ------------------------------------------------------------------ 2. descriptive statistics (Tab. 5)
def eshare(c):  # weighted share within each economy, then average over economies
    return S.groupby(['round', 'economycode']).apply(lambda x: np.average(x[c], weights=x.wgt)).groupby('round').mean() * 100
S['primary'] = (S.educ == 1).astype(int)
desc = pd.DataFrame({
    'Adults in the regression': S.groupby('round').size(),
    'Economies': S.groupby('round').economycode.nunique(),
    'Economies surveyed by phone': S[S.phone == 1].groupby('round').economycode.nunique().reindex([2014, 2017, 2021, 2024]).fillna(0),
    'Economies surveyed in 2022': S[S.year == 2022].groupby('round').economycode.nunique().reindex([2014, 2017, 2021, 2024]).fillna(0),
    'Made a digital payment (%)': eshare('made'), 'Paid a utility bill digitally (%)': eshare('util'),
    'Sent money digitally (%)': eshare('rem'), 'Paid online (%)': eshare('onl'), 'Has an account (%)': eshare('account'),
    'Women (%)': eshare('female'),
    'Mean age (years)': S.groupby(['round', 'economycode']).apply(lambda x: np.average(x.age, weights=x.wgt)).groupby('round').mean(),
    'Primary education or less (%)': eshare('primary')}).T.round(1)
print(desc)
econ = S.groupby(['economycode', 'round']).apply(lambda x: pd.Series({c: np.average(x[c], weights=x.wgt) * 100 for c in ['made', 'util', 'rem', 'onl', 'account']} | {'made_account_owners': np.average(x.made[x.account == 1], weights=x.wgt[x.account == 1]) * 100, 'adults': len(x), 'survey_year': int(x.year.iloc[0]), 'phone': int(x.phone.iloc[0])})).reset_index()
names = S.drop_duplicates('economycode').set_index('economycode')[['economy', 'income_group']]
econ = econ.join(names, on='economycode')
# check against the published indicator "made a digital payment" (g20.made)
p2 = pub[pub.year.astype(str).isin(['2014', '2017', '2021', '2022', '2024'])].copy()
p2['round'] = p2.year.astype(str).replace({'2022': '2021'}).astype(int)
p2 = p2.drop_duplicates(['codewb', 'round'])[['codewb', 'round', 'g20.made']].rename(columns={'codewb': 'economycode'})
econ = econ.merge(p2, on=['economycode', 'round'], how='left'); econ['g20.made'] = pd.to_numeric(econ['g20.made'], errors='coerce') * 100
check = econ.groupby('round').apply(lambda g: pd.Series({'correlation': g.made.corr(g['g20.made']), 'mean (own measure)': g.made.mean(), 'mean (published)': g['g20.made'].mean()})).round(3)
print(check)

# ------------------------------------------------------------------ 3. logit with broken trend (equation 3)
S['t'] = S.year - 2014; S['k17'] = np.maximum(S.year - 2017, 0); S['k21'] = np.maximum(S.year - 2021, 0)
S['age2'] = S.age ** 2 / 100
X = pd.concat([S[['t', 'k17', 'k21', 'phone', 'female', 'age', 'age2']].astype(float),
               pd.get_dummies(S.educ.astype(int), prefix='educ', drop_first=True).astype(float),
               pd.get_dummies(S.inc_q.astype(int), prefix='inc', drop_first=True).astype(float),
               pd.get_dummies(S.economycode, prefix='e', drop_first=True).astype(float)], axis=1)
X = sm.add_constant(X); y = S.made.values; w = S.wgt.values
res = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(S.economycode)[0]})
b = res.params; V = res.cov_params().values; names_ = list(b.index); Xv = X.values
p = 1 / (1 + np.exp(-(Xv @ b.values))); lam = p * (1 - p)
coef = pd.DataFrame({'coefficient': b, 'std. error': res.bse, 'z': b / res.bse, 'p-value': res.pvalues})
coef = coef[~coef.index.str.startswith('e_')].round(4)
print(coef)

# ------------------------------------------------------------------ 4. speeds of adoption and tests
def speed(rounds, terms):
    sel = S['round'].isin(rounds).values; wn = np.where(sel, w, 0); wn = wn / wn.sum()
    lin = sum(b[k] for k in terms); md = np.sum(wn * lam)
    g = (Xv * (wn * lam * (1 - 2 * p))[:, None]).sum(0) * lin
    for k in terms: g[names_.index(k)] += md
    return 100 * md * lin, 100 * g
def row(label, val, g):
    se = np.sqrt(g @ V @ g); z = val / se
    from scipy.stats import norm
    return {'': label, 'estimate (pp)': val, 'std. error': se, 'z': z, 'p-value': 2 * (1 - norm.cdf(abs(z)))}
s1 = speed([2014, 2017], ['t']); s2 = speed([2017, 2021], ['t', 'k17']); s3 = speed([2021, 2024], ['t', 'k17', 'k21'])
def dummy_ame(col, rounds=None, zero_cols=()):
    sel = np.ones(len(S), bool) if rounds is None else S['round'].isin(rounds).values
    wn = np.where(sel, w, 0); wn = wn / wn.sum()
    X1 = Xv.copy(); X0 = Xv.copy(); j = names_.index(col)
    for zc in zero_cols: X1[:, names_.index(zc)] = 0; X0[:, names_.index(zc)] = 0
    X1[:, j] = 1; X0[:, j] = 0
    p1 = 1 / (1 + np.exp(-(X1 @ b.values))); p0 = 1 / (1 + np.exp(-(X0 @ b.values)))
    g = (X1 * (wn * p1 * (1 - p1))[:, None]).sum(0) - (X0 * (wn * p0 * (1 - p0))[:, None]).sum(0)
    return 100 * np.sum(wn * (p1 - p0)), 100 * g
speeds = pd.DataFrame([
    row('Speed 2014-2017 (pp per year)', *s1), row('Speed 2017-2021 (pp per year)', *s2), row('Speed 2021-2024 (pp per year)', *s3),
    row('H1: speed 2017-2021 minus speed 2014-2017', s2[0] - s1[0], s2[1] - s1[1]),
    row('H2: speed 2021-2024 minus speed 2014-2017', s3[0] - s1[0], s3[1] - s1[1]),
    row('Speed 2021-2024 minus speed 2017-2021', s3[0] - s2[0], s3[1] - s2[1]),
    row('Phone interview (pp, adults in 2021 and 2024)', *dummy_ame('phone', [2021, 2024]))]).round(3)
print(speeds)
# controls (average marginal effects over all adults)
wn = w / w.sum(); ba, ba2 = b['age'], b['age2']; dage = lam * (ba + 2 * ba2 * S.age.values / 100)
g = (Xv * (wn * lam * (1 - 2 * p) * (ba + 2 * ba2 * S.age.values / 100))[:, None]).sum(0)
g[names_.index('age')] += np.sum(wn * lam); g[names_.index('age2')] += np.sum(wn * lam * 2 * S.age.values / 100)
ctrl = pd.DataFrame([row('Woman', *dummy_ame('female')), row('Age (per year)', 100 * np.sum(wn * dage), 100 * g),
                     row('Secondary education (vs primary or less)', *dummy_ame('educ_2', zero_cols=['educ_3'])),
                     row('Tertiary education (vs primary or less)', *dummy_ame('educ_3', zero_cols=['educ_2'])),
                     row('Income quintile 2 (vs poorest)', *dummy_ame('inc_2', zero_cols=['inc_3', 'inc_4', 'inc_5'])),
                     row('Income quintile 3 (vs poorest)', *dummy_ame('inc_3', zero_cols=['inc_2', 'inc_4', 'inc_5'])),
                     row('Income quintile 4 (vs poorest)', *dummy_ame('inc_4', zero_cols=['inc_2', 'inc_3', 'inc_5'])),
                     row('Richest quintile (vs poorest)', *dummy_ame('inc_5', zero_cols=['inc_2', 'inc_3', 'inc_4']))]).round(3)
print(ctrl)
# fitted share and share on the pre-pandemic path (slope changes set to zero)
Xc = Xv.copy(); Xc[:, names_.index('k17')] = 0; Xc[:, names_.index('k21')] = 0
pc = 1 / (1 + np.exp(-(Xc @ b.values)))
paths = pd.DataFrame({r: {'fitted share (%)': 100 * np.average(p[S['round'] == r], weights=w[S['round'] == r]),
                          'pre-pandemic path (%)': 100 * np.average(pc[S['round'] == r], weights=w[S['round'] == r]),
                          'observed share (%)': 100 * np.average(y[S['round'] == r], weights=w[S['round'] == r])}
                      for r in [2014, 2017, 2021, 2024]}).T.round(1)
print(paths)

# ------------------------------------------------------------------ 5. figure for Chapter 6
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size': 10})
fig, ax = plt.subplots(figsize=(5.9, 2.9), dpi=300)
yrs = [2014, 2017, 2021, 2024]
ax.axvspan(2020, 2022, color='0.92', lw=0, zorder=0); ax.text(2021, 3, 'pandemic', ha='center', fontsize=9, color='0.3')
ax.plot(yrs, paths['pre-pandemic path (%)'], color='0.55', lw=1.6, ls='--', marker='o', ms=4, label='Pre-pandemic path (2014–2017 trend continued)')
ax.plot(yrs, paths['observed share (%)'], color='0.0', lw=1.6, marker='o', ms=4, label='Observed share')
for xx, yy in zip(yrs, paths['observed share (%)']): ax.annotate(f'{yy:.1f}', (xx, yy), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8.5)
for xx, yy in zip(yrs[2:], paths['pre-pandemic path (%)'][2:]): ax.annotate(f'{yy:.1f}', (xx, yy), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=8.5, color='0.35')
ax.set_xlim(2013.5, 2024.5); ax.set_ylim(0, 70); ax.set_xticks(yrs)
ax.set_ylabel('Adults who made a digital payment (%)')
for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc='upper left'); fig.tight_layout(); fig.savefig(P('fig2.png'))

# ------------------------------------------------------------------ 6. Excel file
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter
wb = Workbook(); F = Font(name='Times New Roman', size=11); FB = Font(name='Times New Roman', size=11, bold=True)
def sheet(title, df, note=None, index=True):
    ws = wb.create_sheet(title); r0 = 1
    if note:
        for line in note: ws.cell(row=r0, column=1, value=line).font = F; r0 += 1
        r0 += 1
    d = df.reset_index() if index else df
    for j, c in enumerate(d.columns, 1): ws.cell(row=r0, column=j, value=str(c)).font = FB
    for i, rowv in enumerate(d.itertuples(index=False), r0 + 1):
        for j, v in enumerate(rowv, 1):
            v = v.item() if hasattr(v, 'item') else v
            ws.cell(row=i, column=j, value=v).font = F
    for j in range(1, d.shape[1] + 1): ws.column_dimensions[get_column_letter(j)].width = 46 if j == 1 else 18
    return ws, r0
ws = wb.active; ws.title = 'Notes'
notes = ['Data analysis for the master\'s thesis "Digital Payments Adoption and the COVID-19 Pandemic: Evidence from Global Findex Microdata, 2014-2024" (Muhammad Ahmed Nasir, TU Ilmenau).',
         'All numbers are produced by thesis_analysis.py from the Global Findex microdata of 2014, 2017, 2021 and 2024 (World Bank 2015, 2018, 2023a, 2025b).',
         'Outcome: adult has an account and, in the past 12 months, paid a utility bill using an account or mobile phone, sent money to relatives or friends through an account or mobile phone, or paid bills or purchases online (Tab. 4).',
         'Sample: low- and middle-income economies (World Bank FY2024 classification) in all four rounds of the microdata (77); excluded for missing outcome questions: Algeria, China, Mauritius, Ukraine, Russia (2024 questionnaire), Iraq (2017 microdata). Iran and Libya are not in the 2014 microdata.',
         'Survey mode: Nicaragua 2024 was partly interviewed by phone (Klapper et al. 2025: 286) and is coded face to face; coding it as phone changes the third test of Tab. 6 to 0.83 pp (p = 0.11).',
         'Model: weighted logit with economy fixed effects, a time trend whose slope may change after 2017 and after 2021, controls for gender, age, age squared, education and income quintile, and a dummy for phone interviews; standard errors clustered by economy (71 clusters).',
         'Speeds: average marginal effects of the trend in percentage points per year, averaged over adults interviewed in the two rounds that bound each period; differences tested with the delta method.',
         'Shares in Tab5 and Economy_shares are weighted shares within each economy; Tab5 averages them over the 71 economies.',
         'Sheets: Tab5_descriptives, Tab6_speeds_tests, Tab6_controls, Logit_coefficients, Paths_Fig2, Components_per_year (formulas), Economy_shares, Check_vs_published.']
for i, n in enumerate(notes, 1): ws.cell(row=i, column=1, value=n).font = F
ws.column_dimensions['A'].width = 160
sheet('Tab5_descriptives', desc.rename_axis('Variable'))
speeds = speeds.rename(columns={'': 'Result (Tab. 6, Panels A and B)'})
sheet('Tab6_speeds_tests', speeds, ['Tab. 6, Panels A and B: speed of adoption in percentage points (pp) per year and tests of H1 and H2.', 'A p-value shown as 0 means p < 0.001.'], index=False)
ctrl = ctrl.rename(columns={'': 'Variable (Tab. 6, Panel D)'})
sheet('Tab6_controls', ctrl, ['Tab. 6, Panel D: average marginal effects in percentage points, averaged over all adults in the sample.', 'A p-value shown as 0 means p < 0.001.'], index=False)
LAB = {'const': 'Constant', 't': 't: years since 2014 (beta1, slope before the pandemic)', 'k17': '(t - 2017)+: years after 2017 (beta2, change in slope after 2017)', 'k21': '(t - 2021)+: years after 2021 (beta3, change in slope after 2021)', 'phone': 'Interview by phone (1 = yes)', 'female': 'Woman (1 = yes)', 'age': 'Age (years)', 'age2': 'Age squared / 100', 'educ_2': 'Secondary education (vs primary or less)', 'educ_3': 'Tertiary education (vs primary or less)', 'inc_2': 'Income quintile 2 (vs poorest)', 'inc_3': 'Income quintile 3 (vs poorest)', 'inc_4': 'Income quintile 4 (vs poorest)', 'inc_5': 'Richest quintile (vs poorest)'}
coef.index = [LAB.get(i, i) for i in coef.index]
sheet('Logit_coefficients', coef.rename_axis('Variable'), ['Logit coefficients of equation (3) on the log-odds scale (Tab. 6, Panel C shows the three trend coefficients). 70 economy fixed effects not shown. N = %d adults, 71 economies.' % len(S), 'A p-value shown as 0 means p < 0.001.'])
sheet('Paths_Fig2', paths.rename_axis('Round'), ['Weighted average over all adults in the regression sample of each round. Pre-pandemic path: slope changes after 2017 and 2021 set to zero.'])
ws, r0 = sheet('Components_per_year', desc.loc[['Made a digital payment (%)', 'Paid a utility bill digitally (%)', 'Sent money digitally (%)', 'Paid online (%)', 'Has an account (%)']].rename_axis('Share (%)'),
               ['Average change per year in percentage points (columns F to H are formulas: change between rounds divided by the years between them).'])
ws.cell(row=r0, column=6, value='2014-2017 (pp per year)').font = FB; ws.cell(row=r0, column=7, value='2017-2021 (pp per year)').font = FB; ws.cell(row=r0, column=8, value='2021-2024 (pp per year)').font = FB
for i in range(r0 + 1, r0 + 6):
    ws.cell(row=i, column=6, value=f'=ROUND((C{i}-B{i})/3,1)').font = F
    ws.cell(row=i, column=7, value=f'=ROUND((D{i}-C{i})/4,1)').font = F
    ws.cell(row=i, column=8, value=f'=ROUND((E{i}-D{i})/3,1)').font = F
ECOL = {'economycode': 'Economy code', 'economy': 'Economy', 'income_group': 'Income group (FY2024)', 'round': 'Round', 'survey_year': 'Year of interviews', 'phone': 'Surveyed by phone (1 = yes)', 'adults': 'Adults in sample', 'made': 'Made a digital payment (%)', 'util': 'Paid a utility bill digitally (%)', 'rem': 'Sent money digitally (%)', 'onl': 'Paid online (%)', 'account': 'Has an account (%)', 'made_account_owners': 'Made a digital payment, among account owners (%)', 'g20.made': 'Published World Bank indicator g20.made (%)'}
sheet('Economy_shares', econ[list(ECOL)].round(2).rename(columns=ECOL), ['Weighted shares by economy and round (basis of Tab. 5, 7 and 8 and Sections 4.5 and 6.5). Shares in percent of adults in the regression sample.'], index=False)
sheet('Check_vs_published', check.rename(columns={'correlation': 'Correlation', 'mean (own measure)': 'Mean, own measure (%)', 'mean (published)': 'Mean, published g20.made (%)'}).rename_axis('Round'), ['Correlation across the 71 economies between the own measure and the published indicator g20.made (World Bank 2025a).'])
wb.save(P('Thesis_data_analysis.xlsx'))
print('written Thesis_data_analysis.xlsx and fig2.png')
