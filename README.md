# Predicting Business Ratings in Hawaii
Predicting business ratings in Hawaii using geographic information, business characteristics, statistical analysis, and machine learning.

## Introduction
This project is meant to explore the relationship between customer satisfaction of a business using google maps data. The goal is to identify features associated with successful businesses and use predictive modeling. The main question this project is centered around is **Can we predict a business's average rating based on its characteristics and customer engagement?**. Predicting a business' average rating based on it's characteristics allows for business owners to compare their expected ratings of their business with actual ratings of similar businesses and identify potential areas for improvement. Average business ratings serve as an indicator of customer satisfaction with a business. 
The datasets for this project come from the papers *UCTopic: Unsupervised Contrastive Learning for Phrase Representations and Topic Mining* and *Personalized Showcases: Generating Multi-Modal Explanations for Recommendations* These datasets contain information on google reviews of different businesses in Hawaii as well as business metadata. The first dataset contains business metadata, including name, address, google maps id, location, hours, average rating and reviews, etc. The second dataset contains the review information, including user id, name, rating, time, text, google maps id, etc. The business metadata dataset originally contains 21,507 rows, while the customer review dataset originally contains 1,504,347 rows. 

The relevant columns of this data are:

`gmap_id` - Unique identifier for each business
`avg_rating` - Average rating of a business
`num_of_reviews` - Number of reviews received by a business
`category` - Categories associated with a business
`latitude` - Latitude of the business
`longitude` - Longitude of the business
`price` - Price level of the business
`hours` - Business operating hours
`state` - Business operating status
`rating` - Rating given in an individual customer review
`resp` - Business response to a customer review

## EDA and Data Cleaning
### Data Cleaning
The business metadata DataFrame contained a lot of nested lists and NaN values. Features such as `MISC` and `category` contained dictionaries and lists of values. To handle `MISC`, I expanded the dictionary into separate columns, such as `Accessibility`. `hours` contained operating schedules, while `state` contained business operating status. To handle this data, I created columns for the total weekly hours and number of weekend days businesses are open. There were some Google Maps IDs that were repeated, but contained missing values, and to handle this, I grouped businesses by gmap_id and retained the first nonmissing value for each column. I created extra columns for the number of `relative_results`, the length of descriptions for businesses given, among other columns that check if values were missing or not for that particular business. I converted price into a numerical feature based on the number of dollar signs. The reviews dataframe contained missing values from `pics`, `text`, and `resp` columns. I created columns for whether the review text was present, the length of the review text and whether the review had a response from the business or not. I also converted the time into a datetime object. Missing categories were replaced with "Unknown". Missing prices were recorded using an indicator for whether they were missing or not. I removed 17,638 potential duplicate reviews based on reviewer ID, business ID, and timestamp. After cleaning both dataframes and adding new columns, I right merged them on `gmap_id` to make a dataset containing all of the information on the business and the reviews for it. After cleaning, the business metadata contained 21,421 rows, and the review dataset contained 1,486,709 rows. The merged dataset contained 1,486,709 rows.

| category              |   avg_rating |   num_of_reviews |   price_numeric |   days_open |   rating | responded   |
|:----------------------|-------------:|-----------------:|----------------:|------------:|---------:|:------------|
| ['Recreation center'] |          4.1 |               18 |             nan |           7 |        5 | False       |
| ['Recreation center'] |          4.1 |               18 |             nan |           7 |        5 | False       |
| ['Recreation center'] |          4.1 |               18 |             nan |           7 |        5 | False       |
| ['Recreation center'] |          4.1 |               18 |             nan |           7 |        5 | False       |
| ['Recreation ce[Uploading template.ipynb…]()
nter'] |          4.1 |               18 |             nan |           7 |        3 | False       |

### Univariate Analysis

<iframe src="average_ratings.html"
    width="100%"
    height="500"
    frameborder="0">
</iframe>

The distribution of average star rating is skewed left. The median for the average star rating of businesses is 4.5, while the mean is approximately 4.34. Approximately 82.76% of businesses have an average rating of at least 4 stars, while 11.78% have a perfect 5-star rating. Most businesses receive high ratings, which may make it difficult for a model to predict low ratings, since there are only a few examples of businesses with low ratings.

### Bivariate Analysis

#### Average Rating by Business Category

<iframe src="category_ratings.html"
    width="100%"
    height="500"
    frameborder="0">
</iframe>

Among the most 15 common business categories, tourist attractions have the highest median rating (4.6 stars), while fast food restaourants have the lowest median rating (3.9 stars). This difference of 0.7 stars suggests that business category may be useful for predicting average business ratings, although there is a considerable overlap in distributions of ratings for these categories, which suggests that other features may be needed.

#### Customer Engagement and Average Rating

<iframe src="response_ratings.html"
    width="100%"
    height="500"
    frameborder="0">
</iframe>

Businesses that have responded to at least one review have a slightly higher mean rating of approximately 4.38 stars in comparison to not responded with a mean rating of approximately 4.31 stars. However, both groups have the same median rating of 4.4 stars. The correlation of business ratings and review response rate is approximately 0.11, which indicates a positive weak linear relationship. This suggests that business review response status alone may not be a strong predictor of average business ratings.

### Interesting Aggregates

The following table compares average business ratings
across common business categories based on whether
businesses have recorded responses to customer reviews.

| category             |   No Recorded Response |   Responded |   Difference |
|:---------------------|-----------------------:|------------:|-------------:|
| Auto repair shop     |                  4.37  |       4.382 |        0.012 |
| Bar                  |                  4.242 |       4.268 |        0.025 |
| Breakfast restaurant |                  4.066 |       4.105 |        0.039 |
| Cafe                 |                  4.347 |       4.511 |        0.165 |
| Clothing store       |                  4.245 |       4.432 |        0.187 |
| Coffee shop          |                  4.178 |       4.542 |        0.365 |
| Condominium complex  |                  4.282 |       4.417 |        0.136 |
| Fast food restaurant |                  3.873 |       4.002 |        0.129 |
| Gift shop            |                  4.296 |       4.554 |        0.258 |
| Hawaiian restaurant  |                  4.278 |       4.333 |        0.054 |
| Hotel                |                  4.195 |       4.277 |        0.082 |
| Park                 |                  4.4   |       4.5   |        0.1   |
| Restaurant           |                  4.217 |       4.321 |        0.103 |
| Takeout Restaurant   |                  4.048 |       4.111 |        0.063 |
| Tourist attraction   |                  4.504 |       4.602 |        0.098 |

The businesses that have have responded to at least one review, have a higher mean in comparison to no recorded response in all of the top 15 most common business categories. The difference in mean varies, with the largest difference being 0.365 stars for the category of Coffee shop anad the smallest difference being 0.012 stars for the category of Auto repair shop. This suggests that review response status may be a more useful predictor of average business ratings for certain business categories than others.

## Assessment of Missingness

### NMAR Analysis

Approximately 81.22% of the values in `price` are missing.
Price may be NMAR because expensive businesses may choose
not to disclose their prices. Collecting actual pricing
information from business websites or menus could help
determine whether businesses with missing prices tend to
be more expensive. Price could also be missing by design
for businesses that provide free services.

### Missingness Dependency

#### Price Missingness and Business Category

**Null Hypothesis:** Price missingness is independent of
business category.

**Alternative Hypothesis:** Price missingness depends on
business category.

**Test Statistic:** Total Variation Distance (TVD)

**Significance Level:** 0.05

<iframe src="missingness_category.html" width="100%" height="500" frameborder="0"></iframe>

After conducting 1,000 permutations, the observed TVD
was approximately 0.7104, with an empirical p-value of 0.
Since the p-value is below the significance level of 0.05,
we reject the null hypothesis. There is evidence that
price missingness depends on business category.

#### Price Missingness and Average Rating

**Null Hypothesis:** Price missingness is independent of
average rating.

**Alternative Hypothesis:** Price missingness depends on
average rating.

**Test Statistic:** Absolute difference in means

**Significance Level:** 0.05

<iframe src="missingness_rating.html" width="100%" height="500" frameborder="0"></iframe>

After conducting 1,000 permutations, the observed absolute
difference in means was approximately 0.1723, with an
empirical p-value of 0. Since the p-value is below the
significance level of 0.05, we reject the null hypothesis.
There is evidence that price missingness depends on
average rating.

#### Hours Missingness and Average Rating

**Null Hypothesis:** Hours missingness is independent of average rating.

**Alternative Hypothesis:** Hours missingness depends on average rating.

**Test Statistic:** Absolute difference in means

**Significance Level:** 0.05

<iframe src="missingness_hours.html" width="100%" height="500" frameborder="0"></iframe>

After conducting 1,000 permutations, the observed absolute difference in means was approximately 0.0129, with an empirical p-value of 0.153. Since the p-value is above the significance level of 0.05, we fail to reject the null hypothesis. There is insufficient evidence that hours missingness depends on average rating.

### Conclusion

Both permutation tests provide evidence against price
being MCAR. Since price missingness is associated with
both average rating and business category, MAR is plausible,
although NMAR cannot be ruled out. Neither test produced
a simulated statistic at least as extreme as its observed
statistic. Replacing all missing values may overlook
important differences between businesses.I also explored missingness in other columns. 
While the permutation tests for price missingness showed evidence of dependency across the features tested, 
there was insufficient evidence that hours missingness depends on average rating.

## Hypothesis Testing

### Overview

There are two questions that I decided to explore. The first being "Do businesses with more reviews tend to have higher ratings?" and the second being "Do businesses that respond to customers tend to have higher ratings?" The purpose of these questions is to do some further exploration on what features have a relationship with ratings and customer satisfaction. If there is a relationship between business responses to customer reviews and ratings, it may suggest that active engagement and customer perception are related. If there is a relationship between the amount of reviews and average rating, it may suggest consistent customer satisfaction, active reputation management, and reduced influence from extreme individual ratings.

### Review Count vs. Average Rating

**Question:** Do businesses with more reviews tend to have higher ratings?

**Null Hypothesis:** Businesses with above median review counts have the same mean average rating as businesses with review counts at or below the median.

**Alternate Hypothesis:** Businesses with above median review counts have a higher mean average rating than businesses with review counts at or below the median.

**Test Statistic:** Difference in means (above median minus at or below median)

**Significance Level:** 0.05

I chose the difference in means because average rating is a quantitative variable, and I wanted to determine whether businesses with higher review counts tend to have higher average ratings. I chose a significance level of 0.05 to limit the probability of rejecting the null hypothesis when it is true.

I conducted a permutation test with 1,000 iterations, randomly shuffling the average ratings and calculating the difference in mean average ratings between the two groups.

<iframe src="hypothesis_review_count.html" width="100%" height="500" frameborder="0"></iframe>

The empirical p-value I got was 0.0, meaning that none of the 1,000 simulated test statistics were at least as large as the observed statistic. Since the p-value is below the significance level of 0.05, we reject the null hypothesis. There is statistically significant evidence that businesses with above median review counts have a higher mean average rating than businesses with review counts at or below the median.

This suggests that business popularity and customer satisfaction may be related. This suggests that the number of reviews may be a useful predictor of the average rating of a business. Even though these relationships are statistically significant, it is not necessarily true that these features will be strong predictors of average ratings.

### Review Response Status vs. Average Rating

**Question:** Do businesses that respond to customers tend to have higher ratings?

**Null Hypothesis:** Businesses with recorded responses to customer reviews have no difference in mean average rating in comparison to businesses with no recorded responses to customer reviews, among businesses with recorded reviews.

**Alternate Hypothesis:** Businesses with recorded responses to customer reviews have a higher mean average rating than businesses with no recorded responses, among businesses with recorded reviews.

**Test Statistic:** Difference in means (recorded responses minus no recorded responses)

**Significance Level:** 0.05

I chose the difference in means because average rating is a quantitative variable, and I wanted to compare the average ratings of businesses with and without recorded responses. I chose a significance level of 0.05 to limit the probability of rejecting the null hypothesis when it is true.

I conducted a permutation test with 1,000 iterations, randomly shuffling the response status labels and calculating the difference in mean average ratings between the two groups.

<iframe src="hypothesis_response.html" width="100%" height="500" frameborder="0"></iframe>

The empirical p-value I got was 0.0, meaning that none of the 1,000 simulated test statistics were at least as large as the observed statistic. Since the p-value is below the significance level of 0.05, we reject the null hypothesis. There is statistically significant evidence that businesses with recorded responses to customer reviews have a higher mean average rating in comparison to businesses with no recorded responses.

This suggests that business engagement and customer satisfaction may be related. This suggests that customer engagement may be a useful predictor of the average rating of a business. Even though these relationships are statistically significant, it is not necessarily true that these features will be strong predictors of average ratings. These results also do not establish causation.

## Framing a Prediction Problem

The problem I plan on exploring is predicting a business's average rating based on its characteristics and customer engagement. Predicting a business's average rating allows business owners to compare their actual ratings with expected ratings for similar businesses and identify potential areas for improvement.

My response variable will be `avg_rating` because it serves as an indicator of customer satisfaction. This is a regression problem, and so I plan to use R-squared and RMSE as my evaluation metrics.

I chose RMSE as my primary evaluation metric because, this data is heavily skewed, and I want to penalize large prediction errors.. Since most businesses receive high ratings, the model may struggle to predict lower ratings accurately. In comparison to another metric such as MAE, RMSE penalizes larger prediction errors more heavily. I will R-squared as a secondary metric to measure the proportion of variation explained by the model.

At the time of prediction, information about existing businesses, such as their category, geographic location, number of reviews, business hours, and customer engagement, would be available. Individual review ratings will not be used as predictors to avoid target leakage.

## Baseline Model

The baseline model I chose is linear regression, since it provides a simple starting point for predicting a continuous response variable. The 3 quantitative features I will were `num_of_reviews` (discrete), `latitude` (continuous), and `longitude` (continuous). No categorical encoding was required since all of the features were numerical.

I will an 80/20 train-test split and implemented the model using sklearn's Pipeline. I evaluated the model on the test set, and the RMSE score I got was approximately 0.575 and the R-squared score I got was approximately 0.0024.

This model seems to perform poorly and explains very little variation in average business ratings. This may be due to all these features having a weak linear relationship with average business rating. Potential improvements include utilize business category, customer engagement, engineered features, and potentially nonlinear models.

## Final Model

I started out with a multiple linear regression model as my baseline, but my final model is a decision tree regressor model. I chose this model because the relationship between certain features, such as `num_of_reviews`, and `avg_rating` may be nonlinear. A decision tree regressor model is also able to capture interactions between features. For example, the relationship between average rating and response rate may depend on the number of reviews a business received.

### Feature Engineering

In terms of feature engineering, I log scaled `num_of_reviews` to become `log_num_reviews`, because it was heavily skewed to the right.

I took the `category` feature and made `num_categories`, because the number of categories may reflect a diversity of services offered by a business that may impact its average rating.

I created `response_rate` which is the number of responses divided by the recorded number of reviews. For businesses without recorded reviews in the dataset, I assigned a response rate of -1 to distinguish missing response rates from actual response rates of 0. Businesses who respond more to customer reviews may show a greater level of customer engagement, which may have an impact on average ratings.

`has_recorded_reviews` distinguishes businesses with recorded reviews in the dataset from businesses without recorded reviews. I kept `latitude` and `longitude` the same from my baseline model. All feature engineering and model training were performed within a single sklearn Pipeline.

### Hyperparameter Tuning

I used `GridSearchCV` to optimize the hyperparameters with 5 fold cross validation. This process was repeated for every combination of hyperparameters, with each fold serving as the validation set once. For each iteration, 4 folds were used for training and the remaining one was used for validation. The combination with the lowest average validation RMSE was chosen. The best model was automatically refitted on the entire training dataset, and I calculated its R-squared value and RMSE, evaluating it on the test dataset. I used the same train-test split as the baseline model

The two hyperparameters I decided to tune were `regressor__max_depth` and `regressor__min_samples_split`. `regressor__max_depth` controls how far the tree can grow and `regressor__min_samples_split` sets the smallest number of data points a node must hold before the model is allowed to divide it further.

The values I tested for `regressor__max_depth` were 2, 3, 4, 5, 10, 15, but the best value among those tested was 3. The values I tested for `regressor__min_samples_split` were 2, 3, 5, 10, 20, 50, 100, but the best value among those tested was 2. I chose these hyperparameters because they control the complexity of the decision tree to help reduce the risk of overfitting.

### Model Performance

| Model | RMSE | R-squared |
| --- | ---: | ---: |
| Baseline (Linear Regression) | 0.575 | 0.0024 |
| Final (Decision Tree Regressor) | 0.567 | 0.026 |

The final RMSE value I got was approximately 0.567 and the r-squared value I got was approximately 0.026. This was slightly better than my baseline model of an RMSE score of approximately 0.574 and an r-squared value of approximately 0.0024.

Although both evaluation metrics improved, the improvement was modest. The final model explains only approximately 2.6% of the variation in average business ratings, which may suggest that other factors that were not captured by the selected features may be important for predicting average rating.

## Fairness Analysis

**Groups:** Businesses with review counts above the training set's median and businesses with review counts at or below the training set's median. These groups were chosen to see if the model performed differently on businesses with fewer reviews.

**Evaluation metric:** RMSE (since it was the primary evaluation metric used)

**Null hypothesis:** The final model does achieve RMSE parity between businesses with high and low review counts

**Alternative hypothesis:** The final model does not achieve RMSE parity between businesses with high and low review counts

**Test statistic:** Absolute difference in RMSE between businesses with high and low review counts

**Significance Level:** 0.05

I conducted a permutation test by randomly shuffling the group labels of businesses in the test set while keeping their actual and predicted ratings unchanged. For each permutation, I calculated the absolute difference in RMSE between the two groups.

<iframe src="fairness_analysis.html" width="100%" height="500" frameborder="0"></iframe>

The observed RMSE for the high reviews group was approximately 0.42 and for the low reviews group was approximately 0.67. The observed statistic was approximately 0.25. After conducting a permutation test with 1000 permutations, the p-value obtained was approximately 0.0, which is less than the significance level of 0.05, so we reject the null hypothesis. There is statistically significant evidence that the final model does not achieve RMSE parity between businesses with high and low review counts.

None of the 1000 simulated test statistics were at least as large as the observed test statistic.

The model performs better on businesses with high review counts than on businesses with low review counts. One explanation is that businesses with lower review counts may be more variable in terms of their average rating, so they are more difficult to predict compared to businesses with higher review counts. However, our test does not establish the cause of this performance disparity.
