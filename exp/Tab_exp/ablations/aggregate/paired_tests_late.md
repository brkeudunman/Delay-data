# Paired DeLong tests (same test rows), target `late`

test_hash 85b5d4f539810aa8, n_test 2547088. `p_max` = largest per-seed p-value; `delta_std` = spread of ΔAUC across seeds (training noise), `se_mean` = DeLong SE (test-sampling noise).

| A | B | extraction | model | p2 | seeds | ΔAUC mean | ΔAUC std (seeds) | DeLong SE | p_max |
|---|---|---|---|---|---|---|---|---|---|
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | AutoInt | 0.1 | 3 | -0.0146 | 0.0023 | 0.0004 | 4.2e-162 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | AutoInt | 1.0 | 3 | -0.0147 | 0.0028 | 0.0004 | 2.5e-130 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | CatBoost | 0.1 | 3 | -0.0188 | 0.0006 | 0.0004 | 0 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | CatBoost | 1.0 | 3 | -0.0161 | 0.0008 | 0.0004 | 1.3e-250 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | FTTransformer | 0.1 | 3 | -0.0127 | 0.0009 | 0.0004 | 1.2e-139 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | FTTransformer | 1.0 | 3 | -0.0171 | 0.0028 | 0.0005 | 3.7e-210 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | LightGBM | 0.1 | 3 | -0.0183 | 0.0008 | 0.0004 | 0 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | LightGBM | 1.0 | 3 | -0.0173 | 0.0007 | 0.0004 | 0 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | MLP | 0.1 | 3 | -0.0041 | 0.0092 | 0.0004 | 1.8e-50 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | MLP | 1.0 | 3 | -0.0038 | 0.0019 | 0.0004 | 3.4e-10 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | ResNet | 0.1 | 3 | -0.0032 | 0.0068 | 0.0004 | 7.5e-05 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | ResNet | 1.0 | 3 | -0.0076 | 0.0042 | 0.0004 | 4.1e-26 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | XGBoost | 0.1 | 3 | -0.0166 | 0.0012 | 0.0004 | 0 |
| shap/02_shap_only | baseline/01b_baseline_matched_training | 03_2020_train_late | XGBoost | 1.0 | 3 | -0.0167 | 0.0003 | 0.0004 | 0 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | AutoInt | 0.1 | 3 | -0.0149 | 0.0036 | 0.0004 | 3.3e-163 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | AutoInt | 1.0 | 3 | -0.0070 | 0.0038 | 0.0004 | 2.4e-20 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | CatBoost | 0.1 | 3 | -0.0184 | 0.0095 | 0.0004 | 4.8e-287 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | CatBoost | 1.0 | 3 | -0.0137 | 0.0005 | 0.0004 | 5.3e-232 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | FTTransformer | 0.1 | 2 | -0.0107 | 0.0002 | 0.0004 | 7.9e-138 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | FTTransformer | 1.0 | 1 | -0.0143 |  | 0.0005 | 7.9e-200 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | LightGBM | 0.1 | 3 | -0.0123 | 0.0005 | 0.0003 | 4.5e-258 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | LightGBM | 1.0 | 3 | -0.0124 | 0.0002 | 0.0003 | 7.6e-294 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | MLP | 0.1 | 3 | +0.0046 | 0.0096 | 0.0004 | 0.015 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | MLP | 1.0 | 3 | +0.0056 | 0.0014 | 0.0004 | 1.3e-29 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | ResNet | 0.1 | 3 | +0.0066 | 0.0045 | 0.0004 | 2e-05 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | ResNet | 1.0 | 3 | +0.0028 | 0.0021 | 0.0004 | 0.037 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | XGBoost | 0.1 | 3 | -0.0115 | 0.0003 | 0.0004 | 3e-200 |
| huim/03_shap_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | XGBoost | 1.0 | 3 | -0.0134 | 0.0002 | 0.0004 | 2e-304 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | AutoInt | 0.1 | 3 | -0.0003 | 0.0037 | 0.0003 | 4.3e-05 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | AutoInt | 1.0 | 3 | +0.0077 | 0.0038 | 0.0003 | 3.2e-35 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | CatBoost | 0.1 | 3 | +0.0003 | 0.0098 | 0.0003 | 1.5e-78 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | CatBoost | 1.0 | 3 | +0.0024 | 0.0010 | 0.0003 | 1e-05 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | FTTransformer | 0.1 | 2 | +0.0018 | 0.0011 | 0.0004 | 0.0019 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | FTTransformer | 1.0 | 1 | -0.0003 |  | 0.0003 | 0.32 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | LightGBM | 0.1 | 3 | +0.0060 | 0.0009 | 0.0003 | 1.7e-77 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | LightGBM | 1.0 | 3 | +0.0049 | 0.0005 | 0.0002 | 1.8e-85 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | MLP | 0.1 | 3 | +0.0086 | 0.0005 | 0.0003 | 8.2e-188 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | MLP | 1.0 | 3 | +0.0094 | 0.0024 | 0.0003 | 7.2e-101 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | ResNet | 0.1 | 3 | +0.0098 | 0.0025 | 0.0003 | 1.8e-126 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | ResNet | 1.0 | 3 | +0.0103 | 0.0024 | 0.0003 | 9.1e-152 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | XGBoost | 0.1 | 3 | +0.0050 | 0.0010 | 0.0003 | 1.6e-44 |
| huim/03_shap_plus_huim | shap/02_shap_only | 03_2020_train_late | XGBoost | 1.0 | 3 | +0.0033 | 0.0001 | 0.0002 | 9.1e-48 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | AutoInt | 0.1 | 3 | -0.0002 | 0.0023 | 0.0003 | 7.8e-05 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | AutoInt | 1.0 | 3 | +0.0032 | 0.0027 | 0.0003 | 3e-06 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | CatBoost | 0.1 | 3 | -0.0007 | 0.0010 | 0.0002 | 0.21 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | CatBoost | 1.0 | 3 | +0.0003 | 0.0006 | 0.0001 | 0.019 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | FTTransformer | 0.1 | 3 | +0.0019 | 0.0003 | 0.0003 | 5.8e-09 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | FTTransformer | 1.0 | 3 | +0.0001 | 0.0013 | 0.0003 | 0.017 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | LightGBM | 0.1 | 3 | -0.0007 | 0.0001 | 0.0001 | 5.8e-06 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | LightGBM | 1.0 | 3 | -0.0002 | 0.0002 | 0.0001 | 0.61 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | MLP | 0.1 | 3 | +0.0044 | 0.0084 | 0.0003 | 9.8e-71 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | MLP | 1.0 | 3 | +0.0053 | 0.0005 | 0.0002 | 3.3e-75 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | ResNet | 0.1 | 3 | +0.0103 | 0.0070 | 0.0003 | 1.8e-33 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | ResNet | 1.0 | 3 | +0.0046 | 0.0036 | 0.0002 | 1e-20 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | XGBoost | 0.1 | 3 | -0.0010 | 0.0008 | 0.0002 | 0.74 |
| huim/08_all_plus_huim | baseline/01b_baseline_matched_training | 03_2020_train_late | XGBoost | 1.0 | 3 | -0.0006 | 0.0006 | 0.0001 | 0.91 |
