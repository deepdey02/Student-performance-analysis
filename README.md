# Student-performance-analysis
Student Performance Analysis
 Project Overview

This project analyzes student performance data using Python and Machine Learning techniques. The goal is to understand how different factors (such as study time, previous scores, sleep hours, extracurricular activities, and practice with sample papers) influence the Performance Index of students.
The project also builds a Linear Regression model to predict student performance based on these features.

 Key Steps in the Analysis
 
Data Exploration & Cleaning
Loaded dataset Student_Performance.csv
Checked for missing values
Generated summary statistics for all features
Exploratory Data Analysis (EDA)
Used Seaborn and Matplotlib for visualizations
Studied relationships between study-related factors and performance

Model Development

Split dataset into training and testing sets (80:20)
Trained a Linear Regression model on the training set
Evaluated model performance using error metrics:
Sum of Squared Error (SSE)
Mean Squared Error (MSE)
Root Mean Squared Error (RMSE)

Predictions

The model predicts a student’s Performance Index given inputs like:
Study time
Previous scores
Sleep hours
Number of sample papers practiced
Extracurricular activity involvement

 Tech Stack

Python
NumPy, Pandas (Data Processing)
Matplotlib, Seaborn (Visualization)
Scikit-Learn (Machine Learning)
