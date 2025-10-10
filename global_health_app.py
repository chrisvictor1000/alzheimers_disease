import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
#Feature Engineering and Machine learning 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
import time
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, precision_score, f1_score
from sklearn.metrics import confusion_matrix


st.set_page_config(
    page_title = "Alzheimer's Disease",
    layout="wide"
)

#create title and description
st.title("Alzheimers Review  from a restrospective analysis")
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Select",
    [
        "1. Data Description",
        "2. Exploratory Data Analysis",
        "3. Model Training and Evaluation"
    ]
)
#lets retrieve the data 
url = "https://raw.githubusercontent.com/chrisvictor1000/alzheimers_disease/refs/heads/main/alzheimers_disease_data.csv"

#instantiate the cache object 
@st.cache_data
def data_clean(url):
    df = pd.read_csv(url)
    #drop unnecessary features such as patient id and doctor in charge 
    df.drop(columns=["PatientID", "DoctorInCharge"], inplace=True)

    return df

#lets create the data description page 

if section == "1. Data Description":
    st.subheader("About Dataset")
    #data introduction
    st.text(
        """
        This dataset contains extensive health information for 2,149 patients, each uniquely identified with IDs ranging from 4751 to 6900.
        The dataset includes demographic details, lifestyle factors, medical history, clinical measurements, cognitive and functional assessments, symptoms, and a diagnosis of Alzheimer's Disease.
        """
    )
    # features and disclaimer on data
    st.subheader("Features Information")

    text = """
    ### Alzheimer’s Disease Dataset Description

    ---

    ### Patient ID
    - **PatientID:** A unique identifier assigned to each patient (**4751–6900**).

    ---

    ### Demographic Details
    - **Age:** Ranges from **60 to 90 years**.  
    - **Gender:** `0 = Male`, `1 = Female`  
    - **Ethnicity:**
    - `0` → Caucasian  
    - `1` → African American  
    - `2` → Asian  
    - `3` → Other  
    - **EducationLevel:**
    - `0` → None  
    - `1` → High School  
    - `2` → Bachelor's  
    - `3` → Higher  

    ---

    ### Lifestyle Factors
    - **BMI:** Body Mass Index (**15–40**).  
    - **Smoking:** `0 = No`, `1 = Yes`  
    - **AlcoholConsumption:** Weekly alcohol consumption (**0–20 units**).  
    - **PhysicalActivity:** Weekly physical activity (**0–10 hours**).  
    - **DietQuality:** Diet quality score (**0–10**).  
    - **SleepQuality:** Sleep quality score (**4–10**).  

    ---

    ### Medical History
    - **FamilyHistoryAlzheimers:** `0 = No`, `1 = Yes`  
    - **CardiovascularDisease:** `0 = No`, `1 = Yes`  
    - **Diabetes:** `0 = No`, `1 = Yes`  
    - **Depression:** `0 = No`, `1 = Yes`  
    - **HeadInjury:** `0 = No`, `1 = Yes`  
    - **Hypertension:** `0 = No`, `1 = Yes`  

    ---

    ### Clinical Measurements
    - **SystolicBP:** **90–180 mmHg**  
    - **DiastolicBP:** **60–120 mmHg**  
    - **CholesterolTotal:** **150–300 mg/dL**  
    - **CholesterolLDL:** **50–200 mg/dL**  
    - **CholesterolHDL:** **20–100 mg/dL**  
    - **CholesterolTriglycerides:** **50–400 mg/dL**  

    ---

    ### Cognitive and Functional Assessments
    - **MMSE:** Mini-Mental State Examination (**0–30**) → Lower scores indicate cognitive impairment.  
    - **FunctionalAssessment:** Functional score (**0–10**) → Lower scores indicate greater impairment.  
    - **MemoryComplaints:** `0 = No`, `1 = Yes`  
    - **BehavioralProblems:** `0 = No`, `1 = Yes`  
    - **ADL:** Activities of Daily Living score (**0–10**) → Lower scores indicate greater impairment.  

    ---

    ### Symptoms
    - **Confusion:** `0 = No`, `1 = Yes`  
    - **Disorientation:** `0 = No`, `1 = Yes`  
    - **PersonalityChanges:** `0 = No`, `1 = Yes`  
    - **DifficultyCompletingTasks:** `0 = No`, `1 = Yes`  
    - **Forgetfulness:** `0 = No`, `1 = Yes`  

    ---

    ### Diagnosis Information
    - **Diagnosis:** Alzheimer’s Disease status → `0 = No`, `1 = Yes`  

    ---

    ### Confidential Information
    - **DoctorInCharge:** Contains confidential data labeled as `"XXXConfid"` for all patients.  

    ---

    ### Conclusion
    This dataset provides **comprehensive insights** into factors associated with Alzheimer’s Disease — including demographic, lifestyle, medical, cognitive, and functional variables.  
    It is ideal for:
    - Developing **predictive models**  
    - Conducting **statistical analyses**  
    - Exploring the **complex interplay of risk factors** contributing to Alzheimer’s Disease.

    ### Exclusive Synthetic dataset

    This dataset is synthetic and was generated for educational purposes, making it ideal for data science and machine learning projects.
    It is an original dataset, owned by Mr. Rabie El Kharoua, and has not been previously shared. You are free to use it under the license outlined on the data card.
    The dataset is offered without any guarantees.

    """
    st.markdown(text)
    st.write("Data source: https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset")


elif section ==   "2. Exploratory Data Analysis":
    st.subheader("Data Information")
    df = data_clean(url)
    #data summary 
    
    st.subheader("Summary")
    st.dataframe(df.head())

    #provide basic metrics such as features, shape and number of features, and if there are any missing values 
    st.metric("Total Patients: ", df.shape[0])
    st.metric("Variables of interest: ", df.shape[1])
    st.metric("Missing values: ", df.isna().sum().sum())

    # displaying each variable and distribution with categorical variables having barchart and numerical variables having histograms

    def cat_var_change(variable):
        #this function takes in a variable and converts it to categorical variable and 
        df_subset = df[variable].astype("category")
        if variable == "Ethnicity":
            df_subset = df_subset.map({0:"Caucasian", 1:"African American", 2:"Asian", 3:"Other"})
            return df_subset
        elif variable == "EducationLevel":
            df_subset = df_subset.map({
                0: "None",
                1:"High School",
                2:"Bachelor's",
                3:"Higher"
            })
            return df_subset
        elif variable == "Gender":
            df_subset = df_subset.map({
                0: "Male",
                1:"Female"
            })
            return df_subset
        else:
            df_subset = df_subset.map({
                0: "No",
                1:"Yes"
            })
            return df_subset

    variables = ["Age", "BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality", "SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides", "MMSE","FunctionalAssessment", "ADL"]

    
    # Lets do a univariate data analysis for understanding the content of each feature
    st.subheader("Univariate Analysis")

    st.write("Feature exploration by understanding their shapes and various key metrics")
    #create a selectbox that selects through features
    feature_explore = st.selectbox(
        "Select a feature: ",
        df.columns
    )

    #the algo below checks if the feature is either categorical or continous 
    # if the feature is categorical it will pass through the function that changes it to categorical and visualise through barchart 
    # if the feature is continuous then a histogram is created 

    if feature_explore not in variables:
        col1, col2 = st.columns(2)
        with col1:
            df1= cat_var_change(feature_explore)
            
            print(df1.dtype)
            fig = px.bar(x= df1.value_counts().index,
                        y=df1.value_counts(), title=f"{feature_explore} distribution")
            fig.update_layout(xaxis_title=f"{feature_explore}", yaxis_title="Frequency")
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.write("Percentage distribution")
            st.dataframe(df1.value_counts(normalize=True))
    elif feature_explore in variables:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                df[feature_explore],
                nbins=10
            )
            fig.update_layout(xaxis_title=f"{feature_explore}", yaxis_title="Frequency")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.metric("mean:", round(df[feature_explore].mean(), 2))
            st.metric("standard deviation:", round(df[feature_explore].std(), 2))
            st.metric("variance:", round(df[feature_explore].var(), 2))

    else:
        pass

    
    #we are going to create a multivariate analysis so that we are able to understand

    #i am going to create section where you can visualise various relationships 

    #the first tab will have continuous variable to categorical variable and the second tab will have a continuous to continous relationship
    tab1, tab2 = st.tabs(["Bivariate Analysis", "Multivariate numerical analysis"])

    with tab1:

        var1 = st.selectbox(
            "choose 1st Variable:",
            df.columns
        )

        var2 = st.selectbox(
            "choose 2nd Variable",
            df.columns
        )
        
        #this function create a histogram between continuous and categorical variable 

    


        def plot_cat_con(var1, var2):
            df_subset1 = cat_var_change(var2)
            df_subset2 = df[var1]
            df1 = pd.concat([df_subset1, df_subset2], axis=1)
            fig = px.histogram(
                df1,
                x=var1,
                color=var2,
                title=f"{var1} distribution by {var2}"
            )
            fig.update_layout(yaxis_title="Frequency")
            return fig 
        
        if var1 not in variables and var2 in variables:
            col1, col2 = st.columns(2)
            with col1:
                fig = plot_cat_con(var2, var1)
                st.plotly_chart(fig)
            with col2:
                #lets create function that returns a dataframe for fractional count
                def df_cat_by(var1, var2):
                    df_subset1 = cat_var_change(var1)
                    df_subset2 = df[var2]
                    df_cat = pd.DataFrame({var1: df_subset1, var2: df_subset2})

                    frequency = df_cat.groupby(var1)[var2].mean()
                    return frequency

                Frequency_table = df_cat_by(var1, var2)
                st.write(f"{var1} distribution by {var2} mean")
                st.dataframe(Frequency_table)

        elif var1 in variables and var2 not in variables:
            col1, col2 = st.columns(2)
            with col1:
                fig = plot_cat_con(var1, var2)
                st.plotly_chart(fig)
            with col2:
                #lets create function that returns a dataframe for fractional count
                def df_cat_by(var2, var1):
                    df_subset1 = cat_var_change(var2)
                    df_subset2 = df[var1]
                    df_cat = pd.DataFrame({var2: df_subset1, var1: df_subset2})

                    frequency = df_cat.groupby(var2)[var1].mean()
                    return frequency

                Frequency_table = df_cat_by(var2, var1)
                st.write(f"{var2} distribution by {var1} mean")
                st.dataframe(Frequency_table)

        elif (var1 and var2) in variables:
            
            st.metric("Correlation: ",df[var1].corr(df[var2]))
        else:
            pass

    with tab2:
        st.write("The correlation matrix for all numerical variables:")
        corr_matrix = df[variables].corr()

        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Correlation Matrix"
        )
        fig.update_layout(
            xaxis_title="Variables",
            yaxis_title="Variables"
        )

        st.plotly_chart(fig, use_container_width=True)


elif section == "3. Model Training and Evaluation":
    st.subheader("Model Training and Evaluation")
    st.write("This section explores various classication models and output evaluation metrics for each one.")

    #create a info box that tells the user to select the model
    df = data_clean(url)

    def feature_eng(df):
        """
        this function works by:
            1. takes in a dataframe 
            2. separate the features and target variable 
            3. standardize the data 
            4. return the standardized data 
        
        """

        X = df.drop(columns='Diagnosis')
        y = df["Diagnosis"]

        #scale the features 
        #instantiate the scaler 
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        #split into the features and target variables
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        return X_train, X_test, y_train, y_test, X

    #list of model used 
    models = [
        "None",
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "AdaBoost",
        "Gradient Boost",
        "K-Nearest Neighbors"
    ]

    #select box for the model
    model_select = st.selectbox(
        "choose a model:",
        models
    )
    if model_select == "None":
        st.warning("Please select a model", width=500)

    elif model_select == "Logistic Regression":
        st.write("select hyperparameters")
        max_iter = st.select_slider(
            "select maximum iteration",
            range(0,1001, 100),
            value=500
        )
        
        #get features and target variables 
        X_train , X_test, y_train, y_test, X = feature_eng(df)

        #Instantiate the model 
        model = LogisticRegression(max_iter=max_iter)
        model.fit(X_train, y_train)

        #making prediction 
        y_pred = model.predict(X_test)

        col1, col2 = st.columns(2)
        with col1:
            class_report = classification_report(y_test, y_pred)
            st.write("Classification Report")
            st.code(class_report)

            #demonstration of feature importance
            st.write("Features of Importance in Prediction of Patients with ALzheimer's")
            coef_table = pd.DataFrame({
                "Features": X.columns,
                "Coefficients":model.coef_[0]
            }).sort_values(by="Coefficients")

            fig = px.bar(
                coef_table,
                x="Coefficients",
                y="Features",
                title="Feature Importance and their coefficients"
            )
            fig.update_layout(xaxis_title="Coefficients", yaxis_title="Features")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            #create selection that shows the confusion Matrix 
            conf_matrix = confusion_matrix(y_test, y_pred)
            TN,FP, FN, TP = conf_matrix.ravel()
            st.metric("True positives:", TP)
            st.metric("True Negatives:", TN)
            st.metric("False Positive: ", FP)
            st.metric("False Negative: ", FN)

            st.write("the Normal range for coefficients is between -1 to 1, from our coefficients table you could see that some variables exceed that." \
            " this error is likely due to data beig synthetically generated.")

#Decision Tree 

    elif model_select == "Decision Tree":
        st.write("select hyperparameters")
        fet1 = [None, 2,4,6,8,10,12,16,18,20]
        max_depth = st.selectbox(
            "select Max depth",
            fet1
            
        )
        fet = [None, "sqrt", "log2"]
        max_features = st.selectbox(
            "choose maximum features:",
            fet
            
        )
        
        #get features and target variables 
        X_train , X_test, y_train, y_test, X = feature_eng(df)

        #Instantiate the model 
        model = DecisionTreeClassifier(max_depth=max_depth, max_features=max_features)
        model.fit(X_train, y_train)

        #making prediction 
        y_pred = model.predict(X_test)

        col1, col2 = st.columns(2)
        with col1:
            class_report = classification_report(y_test, y_pred)
            st.write("Classification Report")
            st.code(class_report)

            #demonstration of feature importance
            st.write("Features of Importance in Prediction of Patients with ALzheimer's")
            coef_table = pd.DataFrame({
                "Features": X.columns,
                "Importances":model.feature_importances_
            }).sort_values(by="Importances").tail(5)

            fig = px.bar(
                coef_table,
                x="Importances",
                y="Features",
                title="Feature Importance and their coefficients"
            )
            fig.update_layout(xaxis_title="Coefficients", yaxis_title="Features")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            #create selection that shows the confusion Matrix 
            conf_matrix = confusion_matrix(y_test, y_pred)
            TN,FP, FN, TP = conf_matrix.ravel()
            st.metric("True positives:", TP)
            st.metric("True Negatives:", TN)
            st.metric("False Positive: ", FP)
            st.metric("False Negative: ", FN)

            st.write("The feature was generated based on Gini Importance, therefore the higher the score the greater the Important the feature is.")    

     #Random forest   
    elif model_select == "Random Forest":
        st.write("select hyperparameters")
        n_estimator = range(100,1000,100)
        estimator = st.select_slider(
            "Choose number of estimators",
            n_estimator,
            value=100
        )
        
        #get features and target variables 
        X_train , X_test, y_train, y_test, X = feature_eng(df)

        #Instantiate the model 
        model = RandomForestClassifier(n_estimators=estimator)
        model.fit(X_train, y_train)

        #making prediction 
        y_pred = model.predict(X_test)

        col1, col2 = st.columns(2)
        with col1:
            class_report = classification_report(y_test, y_pred)
            st.write("Classification Report")
            st.code(class_report)

            #demonstration of feature importance
            st.write("Features of Importance in Prediction of Patients with ALzheimer's")
            coef_table = pd.DataFrame({
                "Features": X.columns,
                "Importances":model.feature_importances_
            }).sort_values(by="Importances").tail(5)

            fig = px.bar(
                coef_table,
                x="Importances",
                y="Features",
                title="Feature Importance and their coefficients"
            )
            fig.update_layout(xaxis_title="Coefficients", yaxis_title="Features")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            #create selection that shows the confusion Matrix 
            conf_matrix = confusion_matrix(y_test, y_pred)
            TN,FP, FN, TP = conf_matrix.ravel()
            st.metric("True positives:", TP)
            st.metric("True Negatives:", TN)
            st.metric("False Positive: ", FP)
            st.metric("False Negative: ", FN)

            st.write("The feature was generated based on Gini Importance, therefore the higher the score the greater the Important the feature is.")    
        

    # ADABOOST
    elif model_select == "AdaBoost":
        st.write("select hyperparameters")
        
        estimators = st.select_slider(
            "select number of estimators",
            range(50,400, 50),
            value=50
            
        )
        lr = [0.01,0.1,0.5,1.0]
        learning_rate = st.select_slider(
            "choose Learning rate:",
            lr,
            value=1.0
            
        )
       
        
        #get features and target variables 
        X_train , X_test, y_train, y_test, X = feature_eng(df)

        #Instantiate the model 
        model = AdaBoostClassifier(n_estimators=estimators, learning_rate=learning_rate)
        model.fit(X_train, y_train)

        #making prediction 
        y_pred = model.predict(X_test)

        col1, col2 = st.columns(2)
        with col1:
            class_report = classification_report(y_test, y_pred)
            st.write("Classification Report")
            st.code(class_report)

            #demonstration of feature importance
            st.write("Features of Importance in Prediction of Patients with ALzheimer's")
            coef_table = pd.DataFrame({
                "Features": X.columns,
                "Importances":model.feature_importances_
            }).sort_values(by="Importances").tail(5)

            fig = px.bar(
                coef_table,
                x="Importances",
                y="Features",
                title="Feature Importance and their coefficients"
            )
            fig.update_layout(xaxis_title="Coefficients", yaxis_title="Features")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            #create selection that shows the confusion Matrix 
            conf_matrix = confusion_matrix(y_test, y_pred)
            TN,FP, FN, TP = conf_matrix.ravel()
            st.metric("True positives:", TP)
            st.metric("True Negatives:", TN)
            st.metric("False Positive: ", FP)
            st.metric("False Negative: ", FN)

            st.write("The feature was generated based on Gini Importance, therefore the higher the score the greater the Important the feature is.")    
        
        #GRADIENT BOOST 
    elif model_select == "Gradient Boost":
        st.write("select hyperparameters")
        
        estimators = st.select_slider(
            "select number of estimators",
            range(50,400, 50),
            value=50
            
        )
        lr = [0.01,0.1,0.5,1.0]
        learning_rate = st.select_slider(
            "choose Learning rate:",
            lr,
            value=1.0
            
        )
       
        
        #get features and target variables 
        X_train , X_test, y_train, y_test, X = feature_eng(df)

        #Instantiate the model 
        model = GradientBoostingClassifier(n_estimators=estimators, learning_rate=learning_rate)
        model.fit(X_train, y_train)

        #making prediction 
        y_pred = model.predict(X_test)

        col1, col2 = st.columns(2)
        with col1:
            class_report = classification_report(y_test, y_pred)
            st.write("Classification Report")
            st.code(class_report)

            #demonstration of feature importance
            st.write("Features of Importance in Prediction of Patients with ALzheimer's")
            coef_table = pd.DataFrame({
                "Features": X.columns,
                "Importances":model.feature_importances_
            }).sort_values(by="Importances").tail(5)

            fig = px.bar(
                coef_table,
                x="Importances",
                y="Features",
                title="Feature Importance and their coefficients"
            )
            fig.update_layout(xaxis_title="Coefficients", yaxis_title="Features")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            #create selection that shows the confusion Matrix 
            conf_matrix = confusion_matrix(y_test, y_pred)
            TN,FP, FN, TP = conf_matrix.ravel()
            st.metric("True positives:", TP)
            st.metric("True Negatives:", TN)
            st.metric("False Positive: ", FP)
            st.metric("False Negative: ", FN)

            st.write("The feature was generated based on Gini Importance, therefore the higher the score the greater the Important the feature is.")    
        

    elif model_select == "K-Nearest Neighbors":
        st.write("select hyperparameters")
        
        neighbors = st.select_slider(
            "select neighbors",
            range(1,12, 2),
            value=3
            
        )
        weight = ["uniform", "distance"]
        weights = st.selectbox(
            "choose weight:",
            weight
            
        )
        
        metric = ["euclidean", "manhattan", "minkowski"]
        metrics = st.selectbox(
            "choose weight",
            metric
        )
       
        
        #get features and target variables 
        X_train , X_test, y_train, y_test, X = feature_eng(df)

        #Instantiate the model 
        model = KNeighborsClassifier(n_neighbors=neighbors, weights=weights, metric=metrics)
        model.fit(X_train, y_train)

        #making prediction 
        y_pred = model.predict(X_test)

        col1, col2 = st.columns(2)
        with col1:
            class_report = classification_report(y_test, y_pred)
            st.write("Classification Report")
            st.code(class_report)

            #demonstration of feature importance
            st.write("Features of Importance in Prediction of Patients with ALzheimer's")
            results = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
            coef_table = pd.DataFrame({
                "Feature": X.columns,
                "Importance_mean": results.importances_mean,
                "Importance_std":results.importances_std
            }).sort_values(by="Importance_mean")
            fig = px.bar(
                coef_table,
                x="Importance_mean",
                y="Feature",
                title="Feature Importance and their coefficients"
            )
            fig.update_layout(xaxis_title="Coefficients", yaxis_title="Features")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            #create selection that shows the confusion Matrix 
            conf_matrix = confusion_matrix(y_test, y_pred)
            TN,FP, FN, TP = conf_matrix.ravel()
            st.metric("True positives:", TP)
            st.metric("True Negatives:", TN)
            st.metric("False Positive: ", FP)
            st.metric("False Negative: ", FN)

            st.write("The feature was generated based on Gini Importance, therefore the higher the score the greater the Important the feature is.")    
        

    
    




    
    

    