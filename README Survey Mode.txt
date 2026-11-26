Master's thesis: Digital Payments Adoption and the COVID-19 Pandemic: Evidence from Global Findex Microdata, 2014-2024
Muhammad Ahmed Nasir, Matr.-No. 65688, TU Ilmenau, Department of Economic Policy

Files
- Nasir_Thesis_Final.pdf / .docx   The thesis.
- Thesis_data_analysis.xlsx        All results of Chapters 4 and 6 (see the sheet "Notes" for what each sheet contains).
- thesis_analysis.py               Python code that produces Thesis_data_analysis.xlsx and Fig. 2 from the original data.
- survey_mode.csv                  Survey mode of each economy in the 2021 and 2024 rounds, used for the control
                                   "interview by phone" in the regression.
                                   Columns: economycode = World Bank three-letter code (ISO 3166 alpha-3, e.g. BRA = Brazil);
                                   economy = name; phone_2021 / phone_2024 = 1 if surveyed by phone in that round,
                                   0 if face to face; mode_2021 / mode_2024 = the same in words.
                                   Sources: World Bank (2023b: 6-17) and Klapper et al. (2025: 271-294); same content as Tab. A.1 of the thesis.

How to reproduce the results
1. Download the Global Findex microdata (World Bank Microdata Library) for 2014, 2017, 2021 and 2025 and the
   Global Findex Database 2025 (Excel). Rename the 2014 and 2017 files to micro_world_2014.csv and micro_world_2017.csv.
2. Put them in one folder with thesis_analysis.py and survey_mode.csv.
3. Run: python3 thesis_analysis.py   (requires pandas, numpy, statsmodels, openpyxl, matplotlib, scipy)
