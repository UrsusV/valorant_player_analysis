# Valorant Player Analysis

A comprehensive machine learning project for analyzing and classifying Valorant players based on their in-game performance statistics. This project implements a complete data science pipeline from data cleaning and feature engineering to model training and evaluation.

## Overview

This project analyzes Valorant player performance data to classify players into four performance categories:
- **Great** (Top performers)
- **Good** (Above average players)
- **Average** (Moderate performers)
- **Below Average** (Needs improvement)

The analysis uses statistical methods and machine learning algorithms to create a robust classification system that evaluates player impact through multiple performance metrics.

## Technologies Used

### Core Libraries
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computations and array operations
- **matplotlib** - Data visualization and plotting
- **seaborn** - Statistical data visualization
- **joblib** - Model persistence and serialization

### Machine Learning
- **scikit-learn** - Machine learning framework including:
  - `RandomForestClassifier` - Ensemble learning model
  - `DecisionTreeClassifier` - Tree-based classifier
  - `StandardScaler` - Feature standardization
  - `GridSearchCV` - Hyperparameter tuning
  - `StratifiedKFold` - Cross-validation
  - `VarianceThreshold` - Feature selection
  - `SelectKBest` - Feature selection with chi-squared test
  - Classification metrics (accuracy, F1-score, balanced accuracy, confusion matrix, ROC curves)

### Data Balancing
- **imbalanced-learn** - Handling class imbalance:
  - `SMOTE` (Synthetic Minority Oversampling Technique)
  - `BorderlineSMOTE` - Advanced oversampling technique

## Technical Aspects

### 1. Data Processing Pipeline

#### Data Loading & Cleaning
- Handles CSV files with mixed data types
- Removes formatting artifacts (commas in numeric strings)
- Converts string-based numeric columns to proper numeric types
- Handles missing values with median imputation for numeric columns and mode imputation for categorical columns
- Removes duplicate player entries

#### Feature Engineering
- **Game Statistics Calculation:**
  - Total games played (derived from wins and win percentage)
  - Losses calculation
  - Per-game metrics (kills, assists, clutches, first bloods per game)

- **Enhanced Features:**
  - Weapon accuracy metrics (headshot ratios for primary and secondary weapons)
  - Agent versatility (number of different agents played)
  - Gun type categorization (Rifle, SMG, Shotgun, Sniper, Sidearm, Other)
  - Agent role classification (Duelist, Initiator, Controller, Sentinel)
  - Combat statistics (headshot percentage, K/D ratio)
  - Round impact features (first bloods, clutches, aces per game)

### 2. Player Classification System

#### Impact Score Calculation
Players are classified using a weighted impact score based on five key metrics:
- **Score per Round** (20% weight) - Primary impact metric
- **Clutches per Game** (20% weight) - Primary impact metric
- **First Bloods per Game** (20% weight) - Primary impact metric
- **Kills per Game** (25% weight) - Secondary metric
- **Assists per Game** (15% weight) - Secondary metric

Each metric is scored on a 0-3 scale based on quartile thresholds (Q1, Median, Q3).

#### Classification Thresholds
- **Great**: Impact score ≥ 2.26
- **Good**: Impact score ≥ 1.51
- **Average**: Impact score ≥ 0.76
- **Below Average**: Impact score < 0.76

### 3. Machine Learning Pipeline

#### Data Preprocessing
- Feature standardization using `StandardScaler`
- One-hot encoding for categorical variables (gun types, agent roles)
- Feature selection:
  - Variance threshold filtering (removes low-variance features)
  - Chi-squared test for selecting top K features
  - Correlation analysis (removes highly correlated features > 0.9)

#### Data Leakage Prevention
- Comprehensive leakage detection through correlation analysis
- Removal of features with suspicious patterns
- Exclusion of target-derived features
- Keyword-based filtering (class, score, rating, rank, tier, level)

#### Class Imbalance Handling
- **SMOTE/BorderlineSMOTE** - Synthetic oversampling of minority classes
- Class weights in models (`class_weight='balanced'`)
- Stratified sampling to maintain class distribution

#### Model Training
- **Random Forest Classifier** with regularization:
  - Limited max depth (5-10)
  - Minimum samples per leaf (4-8)
  - Feature subsampling (`max_features='sqrt'`)
  - Out-of-bag scoring for generalization estimation

- **Decision Tree Classifier** (fallback/alternative):
  - Shallow trees to prevent overfitting
  - Balanced class weights

#### Hyperparameter Tuning
- Grid search with cross-validation
- Parameter ranges:
  - `n_estimators`: [100, 150]
  - `max_depth`: [5, 8, 10]
  - `min_samples_split`: [5, 10]
  - `min_samples_leaf`: [4, 8]

#### Model Evaluation
- **Nested Cross-Validation:**
  - Outer CV: 5-fold stratified cross-validation
  - Inner CV: 3-fold for hyperparameter tuning
  - Prevents overfitting and provides realistic performance estimates

- **Evaluation Metrics:**
  - Accuracy
  - Balanced Accuracy (handles class imbalance)
  - F1 Score (weighted)
  - Classification Reports (per-class metrics)
  - Confusion Matrix
  - ROC Curves (multi-class)
  - Learning Curves (detects overfitting)

### 4. Visualization & Analysis

The project generates comprehensive visualizations:
- Player class distribution charts
- Impact score histograms with threshold lines
- Normalized metrics comparison by player class
- Correlation heatmaps between metrics
- Confusion matrices
- Feature importance rankings
- ROC curves for each class
- Learning curves

### 5. Model Deployment Features

- Model persistence using `joblib`
- Feature list saving for consistent predictions
- Prediction function for new players
- Confidence and uncertainty metrics
- Batch prediction capabilities

## Project Structure

The project is organized as a Jupyter notebook with modular functions:

- **Data Loading & Cleaning Functions**
- **Feature Engineering Functions**
- **Classification Functions**
- **Data Merging & Integration Functions**
- **Model Training Functions**
- **Evaluation & Visualization Functions**
- **Prediction Functions**

## Key Features

1. **Robust Data Handling**: Handles real-world data issues like mixed types, missing values, and formatting inconsistencies
2. **Comprehensive Feature Engineering**: Creates meaningful derived features from raw statistics
3. **Anti-Overfitting Measures**: Multiple techniques to ensure model generalization
4. **Class Imbalance Solutions**: SMOTE and class weights for balanced learning
5. **Extensive Evaluation**: Multiple metrics and visualization for thorough model assessment
6. **Data Leakage Prevention**: Systematic detection and removal of problematic features
7. **Scalable Pipeline**: Modular design allows easy modification and extension

## Usage

The notebook can be run end-to-end to:
1. Load and clean Valorant player statistics
2. Calculate performance metrics and classify players
3. Merge datasets and create enhanced features
4. Train and evaluate machine learning models
5. Generate predictions for new players
6. Produce comprehensive visualizations and reports

## Performance Considerations

- Handles large datasets (55,000+ samples)
- Stratified sampling for manageable dataset sizes
- Efficient feature selection to reduce dimensionality
- Cross-validation for realistic performance estimation
- Regularization techniques to prevent overfitting

## Output Files

The pipeline generates:
- Cleaned and classified player data (CSV)
- Merged datasets with enhanced features
- Trained model files (`.pkl`)
- Feature importance rankings
- Evaluation metrics and visualizations
- Classification reports and confusion matrices

