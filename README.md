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
#### Price Missingness and Business Category
Overview

Approximately 81.22% of the values in price are missing. Price may be NMAR because expensive businesses may choose not to disclose their prices. Collecting actual pricing information from business websites or menus could help determine whether businesses with missing prices tend to be more expensive. Price could also be missing by design for businesses that provide free services.

Price Missingness vs. Business Category

Null Hypothesis: Price missingness is independent of business category.

Alternative Hypothesis: Price missingness depends on business category.

Test Statistic: Total Variation Distance (TVD)

Significance Level: 0.05

<iframe src="missingness_category.html" width="100%" height="500" frameborder="0"></iframe>



<iframe src="missingness_category.html"
    width="100%"
    height="500"
    frameborder="0">
</iframe>

#### Price Missingness and Average Rating

<iframe src="missingness_rating.html"
    width="100%"
    height="500"
    frameborder="0">
</iframe>

### NMAR Analysis

### Missingness Dependency
