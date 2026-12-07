**BINARY CLASSIFICATION WITH A BANK DATASET (PLAYGROUND S5E8)**
Competition link: https://www.kaggle.com/competitions/playground-series-s5e8. 

**Target:** `y`

(1 = client subscribes to a term deposit)
(0 = client does not subscribe to a term deposit).
Evaluation Metric: ROC-AUC (Receiver Operating Characteristic - Area Under the Curve).

**Problem and Data**

The aim is to predict whether or not a client will sign up for a bank term deposit, given marketing campaign data (Kaggle, 2025).
Dataset size
There are 750,000 training rows and 250,000 test rows.
Features
16 features such as client demographics (age, job, marital status), account information (balance, housing loan), and campaign details (contact duration, month, previous outcome). Seven feaures are numeric and nine are categorical.

**Feature	Type	Meaning**

age	numeric	Client age in years
job, marital, education	categorical	Type of job, marital status, education level
default, housing, loan	categorical	Has credit in default / housing loan / personal loan
balance	numeric	Average yearly balance
contact	categorical	Contact communication type
day, month	numeric, categorical	Day of month and month of the last contact
duration	numeric	Duration of the last contact, in seconds
campaign	numeric	Number of contacts during this campaign
pdays	numeric	Days since the client was last contacted (-1 = never)
previous	numeric	Number of contacts before this campaign
poutcome	categorical	Outcome of the previous marketing campaign

**The Metric**

The ROC-AUC measures how well the model ranks the clients: it is the probability that a randomly selected subscriber gets a higher score than a randomly selected non-subscriber. A perfect ranking scores 1.0, and random guessing scores 0.5. This matters because only 12.1% of the clients subscribed. Always predicting “no” would give an accuracy of 87.9%but a ROC-AUC of only 0.5.(Moro et al., 2014) also used AUC to evaluate models on bank telemarketing data.

**Exploratory Data Analysis (EDA) Findings**

*Target Population*
The dataset is highly imbalanced. 87.9% of clients did not subscribe (0), while only 12.1% subscribed (1), as the target bar chart in the notebook shows. This is why we used ROC-AUC instead of accuracy, and why we used stratified folds, so that each fold keeps about 12.1% subscribers.

*Categorical Feature against the target.*

When comparing subscription rates (from our bar charts compared with the overall 12.1%) there are several patterns. 77% subscribe, the highest for the successful previous campaign (poutcome = success). March, September, October and December reach about 50-57%, but have few calls, while May, the busiest month (228,411 calls), is at about 7%. More students (about 34%) and retired clients (about 25%) subscribe than do blue-collar clients (about 7%). The percentage of clients that subscribe with contact type "unknown" is about 4%.

*Numeric Features.*
Some Numeric Distributions are highly skewed to the right, such as `balance`, `duration`, and `campaign`. 
Feature	Mean	Median	Maximum
balance	1,204	634	99,717
Duration(s)	256	133	4,918
campaign	2.58	2	63

The length of the subscribers' calls is clearly longer than non-subscribers’ calls (duration histogram by class). The split-count feature importance in LightGBM also shows that duration is the first feature among others, followed by balance, age, day and month. Duration only known after a call ends, so for this competition it is legitimate, but it would not be possible to be used to decide in advance on whom to call.

**Missing Values and Anomalies**

Null values. The training and test file have no missing values. 
The pdays anomaly. 672,434 rows (89.7%) have pdays= -1, which in the dataset documentation means “never contacted before”, not “minus one day”. We added a flag, pdays_flag, and changed -1 to NaN in pdays_clean. The flag keeps the information and NaN are not read as days by models; for Logistic Regression and Random Forest NaN are filled with median. 

*Hidden missing values*

There are several categorical features with the category of unknown (such as contact, job, education and poutcome). We did not drop or recode "unknown," as it has signal (subscription is much different for an unknown contact), and can be used by both models, tree models, and one-hot encoding as its own category. 
Outliers. balance reaches 99,717, campaign 63 and previous 200. We did not delete them; they appear to be true values and tree models are not sensitive to them.

**Preprocessing and Feature Engineering**
Based on the EDA we conducted the following:

New Feature	What it does	Reason
Pdays_flag
	1 if the client was never contacted (pdays=-1)	Makes the “never contacted” group explicit
Pdays_clean
	Pdays with -1 replaced by NaN	-1 is no longer read as a number of days
duration_log
	Log(1+duration)	Reduces the long right tail (Course lecturer, 2025)
month_num
	Month name converted to 
1-12	Gives the models the chronological order.


**Encoding and scaling**

However, LightGBM doesn't require one-hot encoding, as the 9 columns of text are converted to the panda’s category type and fed to LightGBM directly . pd.get_dummies(drop_first=True) was utilized for Logistic Regression and Random Forest, as these models require numbers. Note that the StandardScaler is only applied to Logistic Regression, which assumes that the features have similar scales for the model to converge, while tree models don't require any scaling. The median imputer and the scaler are fitted in each training fold using a scikit-learn Pipeline, no validation data is used for fitting them.

**Effect of the new features**

The four new features were added to this model, and we did a comparison of LightGBM trained with and without these four new features on the same 5 folds (500 trees, no early stopping) which yielded 0.96752 vs 0.96747. The new features bring no measurable gain for LightGBM. The following is the probable explanation (not tested), trees can naturally handle a monotonic log transform, LightGBM can naturally handle NaN, and the information in pdays_flag and month_num is repetitive with pdays and month. We then tried the same check for Logistic Regression - with new features: 0.94409 and without new features: 0.94201, giving a gain of +0.00208. In fact, the new features are helping the linear model, but not LightGBM, which fits the above explanation: a linear model cannot bend to fit a long-tailed feature, so duration_log and pdays_flag are more useful to it. The effect of any one of the four features on the gain was not tested.

**The validation scheme and models**

A 5-fold stratified cross-validation (shuffle = True, random_state = 42) is used for all the models (Course lecturer, 2025). About 12% of the subscribers are retained in each fold, every training row is validated once only and the score is the ROC-AUC of all out-of-fold (OOF) predictions combined.
Model	Main settings	OOF ROC-AUC
Baseline	Constant prediction: the share of subscribers (12.1%)	0.50000
Logistic Regression	One-hot encoding, median fill, StandardScaler, max_iter= 500	0.94409
Random Forest	One-hot encoding, median fill, 200 trees, max_depth=10	0.95688
LightGBM	Learning_rate 0.05, 31 leaves, up to 1,000 trees, early stopping after 50 rounds on a 10% inner split of each training part, native categories	0.96816

LightGBM fold scores: 0.96868, 0.96761, 0.96783, 0.96859 and 0.96812, a spread of 0.0011. For early stopping, it is an inner split of 10% each which means that the validation fold is not used to decide on the number of trees.

**Hyperparameter Tuning**

We tuned LightGBM with RandomizedSearchCV (ROC-AUC, 3-fold CV) over learning_rate {0.01, 0.03, 0.05, 0.1}, num_leaves {15, 31, 63, 127} and n_estimators {500, 1000, 2000}, which is 48 combinations, of which 5 random ones were tried. The best was num_leaves = 127, n_estimators = 500, learning_rate = 0.05, with a CV score of 0.96819. We kept the default parameters (0.96816), because the difference of +0.00003 is far smaller than the fold spread of 0.0011. This comparison is not like for like (3 folds vs 5, with no early stopping in the search), and the best num_leaves appears to be at the edge of the grid: a wider search may yield better results.

**Final Model and Leaderboard**

Finally, for the best lending model, LightGBM has the highest validation score among the 3 model types: 0.96816 vs 0.95688 for Random Forest vs 0.94409 for Logistic Regression. The submission consists of the average prediction of the test set of the fivefold LightGBM models, with no other model types being blended in.
Score	ROC-AUC	Difference to OOF
Local OOF validation	0.96816	-
Kaggle public leaderboard	0.96918	+0.0010
Kaggle private leaderboard	0.96895	+0.0008
The public and private scores are calculated on separate test sets, so there will be slight differences between them and the score from the validation set. The differences (+0.0010 and +0.0008) are both roughly equal to the difference between the fold-to-fold spread validation scores (0.0011). We don't see any evidence of the model overfitting the validation folds or the public leaderboard as both leader board scores are higher than the validation score.

**Limitations**

1.	The new features did not help LightGBM, but helped Logistic Regression by +0.00208; however, we did not test which feature drove the gain. 
2.	The tuning budget was limited (5/48 combinations) and the tuned and default scores are not strictly comparable (3-fold against 5-fold CV).
3.	The final submission was only LightGBM (averaged over 5 folds), it was not blended with other models.





**Team Members and Roles**

Joyce
 Data loading, Exploratory Data Analysis (EDA), visualizations and writing the data dictionary.

Trustina
Feature Engineering, categorical encoding, anomaly handling, and Preprocessing, reviewing the feature engineering code, and the feature ablation check for Logistic Regression.

Rhoda
Model training (LightGBM), validation scheme (5-Fold CV), hyperparameter tuning and final submission generation (averaging the predictions of the fivefold models).









**References**

Abdurahmonov, J. (2026). *Stack vs blend* [Kaggle notebook]. Kaggle. https://www.kaggle.com/code/jonibekabdurahmonov/stack-vs-blend

Asilburakcan. (2026). *Bank term deposit prediction classification* [Kaggle notebook]. Kaggle. https://www.kaggle.com/code/asilburakcan/bank-term-deposit-prediction-classification

Course lecturer. (2025). *Titanic: Exploring the data and making a first submission* [Colab notebook]. Unpublished course material.

Kaggle. (2025). *Binary classification with a bank dataset (Playground Series S5E8)* [Competition]. https://www.kaggle.com/competitions/playground-series-s5e8

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
























Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

